"""Cached and fused Triton half-split RoPE (with optional fused QK RMSNorm).

Eliminates per-step CPU->GPU cos/sin copies, per-layer `torch.cat([cos, cos])`
and `rotate_half` allocations, and separate Q/K launches by applying optional
per-head RMSNorm + half-split RoPE to both Q and K in one Triton launch directly
from strided [B, heads, S, head_dim] views.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_ROPE_CACHE: dict[tuple[torch.device, int, float], tuple[torch.Tensor, torch.Tensor]] = {}
_MAX_CACHE_ENTRIES = 32
_BLOCK_T = 8


def get_cached_cos_sin(
    t_needed: int, d: int, base: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return device-cached contiguous fp32 (cos, sin) tables of shape [>=t_needed, d // 2]."""
    key = (device, d, float(base))
    cached = _ROPE_CACHE.get(key)
    if cached is not None and cached[0].shape[0] >= t_needed:
        return cached
    t_alloc = max(t_needed, cached[0].shape[0] * 2 if cached is not None else t_needed)
    inv = 1.0 / (float(base) ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    ang = torch.arange(t_alloc, dtype=torch.float32)[:, None] * inv
    pair = (
        ang.cos().to(device=device, dtype=torch.float32).contiguous(),
        ang.sin().to(device=device, dtype=torch.float32).contiguous(),
    )
    if len(_ROPE_CACHE) >= _MAX_CACHE_ENTRIES and key not in _ROPE_CACHE:
        _ROPE_CACHE.clear()
    _ROPE_CACHE[key] = pair
    return pair


def rotary_ref(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Eager half-split RoPE reference on [B, heads, T, d] given cos/sin [>=T, d//2]."""
    t = x.shape[-2]
    if t == 0:
        return x.clone()
    c = cos[:t].to(device=x.device, dtype=torch.float32)[None, None, :, :]
    s = sin[:t].to(device=x.device, dtype=torch.float32)[None, None, :, :]
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).to(x.dtype)


def qk_rotary_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    qk_norm: bool = False,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eager reference for optional per-head QK RMSNorm + half-split RoPE."""
    if qk_norm:
        hd = q.shape[-1]
        q = F.rms_norm(q, (hd,), eps=norm_eps)
        k = F.rms_norm(k, (hd,), eps=norm_eps)
    return rotary_ref(q, cos, sin), rotary_ref(k, cos, sin)


@triton.jit
def _rotary_kernel(
    X, COS, SIN, OUT,
    H_HEADS, T, HALF,
    sb, sh, st,
    osb, osh, ost,
    SIGN: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    tb = tl.program_id(1).to(tl.int64)
    b = bh // H_HEADS
    h = bh % H_HEADS
    ts = tb * BLOCK_T + tl.arange(0, BLOCK_T)
    mt = ts < T
    cols = tl.arange(0, BLOCK_D)
    md = cols < HALF
    mask = mt[:, None] & md[None, :]

    cs_off = ts[:, None] * HALF + cols[None, :]
    c = tl.load(COS + cs_off, mask=mask, other=1.0).to(tl.float32)
    s = tl.load(SIN + cs_off, mask=mask, other=0.0).to(tl.float32) * SIGN

    x_base = b * sb + h * sh + ts[:, None] * st
    x1 = tl.load(X + x_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(X + x_base + HALF + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c

    o_base = b * osb + h * osh + ts[:, None] * ost
    tl.store(OUT + o_base + cols[None, :], y1.to(OUT.dtype.element_ty), mask=mask)
    tl.store(OUT + o_base + HALF + cols[None, :], y2.to(OUT.dtype.element_ty), mask=mask)


@triton.jit
def _qk_rotary_fwd_body(
    X, COS, SIN, OUT, INV,
    b, h, bh, T, HALF, eps,
    sb, sh, st, osb, osh, ost, tb,
    USE_NORM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    ts = tb * BLOCK_T + tl.arange(0, BLOCK_T)
    mt = ts < T
    cols = tl.arange(0, BLOCK_D)
    md = cols < HALF
    mask = mt[:, None] & md[None, :]

    cs_off = ts[:, None] * HALF + cols[None, :]
    c = tl.load(COS + cs_off, mask=mask, other=1.0).to(tl.float32)
    s = tl.load(SIN + cs_off, mask=mask, other=0.0).to(tl.float32)

    x_base = b * sb + h * sh + ts[:, None] * st
    x1 = tl.load(X + x_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(X + x_base + HALF + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    if USE_NORM:
        ss = tl.sum(x1 * x1 + x2 * x2, axis=1) / (2 * HALF)
        inv = tl.rsqrt(ss + eps)
        x1 = x1 * inv[:, None]
        x2 = x2 * inv[:, None]
        tl.store(INV + bh * T + ts, inv, mask=mt)

    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c

    o_base = b * osb + h * osh + ts[:, None] * ost
    tl.store(OUT + o_base + cols[None, :], y1.to(OUT.dtype.element_ty), mask=mask)
    tl.store(OUT + o_base + HALF + cols[None, :], y2.to(OUT.dtype.element_ty), mask=mask)


@triton.jit
def _qk_rotary_fwd(
    Q, K, COS, SIN, OUT_Q, OUT_K, INV_Q, INV_K,
    BH_Q, HQ, HK, T, HALF, eps,
    qsb, qsh, qst, ksb, ksh, kst,
    oqsb, oqsh, oqst, oksb, oksh, okst,
    USE_NORM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid0 = tl.program_id(0).to(tl.int64)
    tb = tl.program_id(1).to(tl.int64)
    if pid0 < BH_Q:
        b = pid0 // HQ
        h = pid0 % HQ
        _qk_rotary_fwd_body(
            Q, COS, SIN, OUT_Q, INV_Q,
            b, h, pid0, T, HALF, eps,
            qsb, qsh, qst, oqsb, oqsh, oqst, tb,
            USE_NORM, BLOCK_T, BLOCK_D,
        )
    else:
        bh = pid0 - BH_Q
        b = bh // HK
        h = bh % HK
        _qk_rotary_fwd_body(
            K, COS, SIN, OUT_K, INV_K,
            b, h, bh, T, HALF, eps,
            ksb, ksh, kst, oksb, oksh, okst, tb,
            USE_NORM, BLOCK_T, BLOCK_D,
        )


@triton.jit
def _qk_rotary_bwd_body(
    DY, X, COS, SIN, INV, DX,
    b, h, bh, T, HALF,
    dsb, dsh, dst, xsb, xsh, xst, osb, osh, ost, tb,
    USE_NORM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    ts = tb * BLOCK_T + tl.arange(0, BLOCK_T)
    mt = ts < T
    cols = tl.arange(0, BLOCK_D)
    md = cols < HALF
    mask = mt[:, None] & md[None, :]

    cs_off = ts[:, None] * HALF + cols[None, :]
    c = tl.load(COS + cs_off, mask=mask, other=1.0).to(tl.float32)
    s = tl.load(SIN + cs_off, mask=mask, other=0.0).to(tl.float32)

    dy_base = b * dsb + h * dsh + ts[:, None] * dst
    dy1 = tl.load(DY + dy_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    dy2 = tl.load(DY + dy_base + HALF + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    u1 = dy1 * c + dy2 * s
    u2 = -dy1 * s + dy2 * c

    if USE_NORM:
        inv = tl.load(INV + bh * T + ts, mask=mt, other=0.0)
        x_base = b * xsb + h * xsh + ts[:, None] * xst
        x1 = tl.load(X + x_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(X + x_base + HALF + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        k1 = x1 * inv[:, None]
        k2 = x2 * inv[:, None]
        dot = tl.sum(u1 * k1 + u2 * k2, axis=1) / (2 * HALF)
        u1 = inv[:, None] * (u1 - dot[:, None] * k1)
        u2 = inv[:, None] * (u2 - dot[:, None] * k2)

    o_base = b * osb + h * osh + ts[:, None] * ost
    tl.store(DX + o_base + cols[None, :], u1.to(DX.dtype.element_ty), mask=mask)
    tl.store(DX + o_base + HALF + cols[None, :], u2.to(DX.dtype.element_ty), mask=mask)


@triton.jit
def _qk_rotary_bwd(
    DY_Q, DY_K, Q, K, COS, SIN, INV_Q, INV_K, DX_Q, DX_K,
    BH_Q, HQ, HK, T, HALF,
    dqsb, dqsh, dqst, dksb, dksh, dkst,
    qsb, qsh, qst, ksb, ksh, kst,
    oxqsb, oxqsh, oxqst, oxksb, oxksh, oxkst,
    USE_NORM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid0 = tl.program_id(0).to(tl.int64)
    tb = tl.program_id(1).to(tl.int64)
    if pid0 < BH_Q:
        b = pid0 // HQ
        h = pid0 % HQ
        _qk_rotary_bwd_body(
            DY_Q, Q, COS, SIN, INV_Q, DX_Q,
            b, h, pid0, T, HALF,
            dqsb, dqsh, dqst, qsb, qsh, qst, oxqsb, oxqsh, oxqst, tb,
            USE_NORM, BLOCK_T, BLOCK_D,
        )
    else:
        bh = pid0 - BH_Q
        b = bh // HK
        h = bh % HK
        _qk_rotary_bwd_body(
            DY_K, K, COS, SIN, INV_K, DX_K,
            b, h, bh, T, HALF,
            dksb, dksh, dkst, ksb, ksh, kst, oxksb, oxksh, oxkst, tb,
            USE_NORM, BLOCK_T, BLOCK_D,
        )


def _launch_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, sign: float) -> torch.Tensor:
    if x.stride(-1) != 1:
        x = x.contiguous()
    b, h_heads, t, d = x.shape
    half = d // 2
    out = torch.empty((b, h_heads, t, d), device=x.device, dtype=x.dtype)
    block_d = triton.next_power_of_2(half)
    warps = 2 if block_d <= 64 else 4
    grid = (b * h_heads, triton.cdiv(t, _BLOCK_T))
    _rotary_kernel[grid](
        x, cos, sin, out,
        h_heads, t, half,
        x.stride(0), x.stride(1), x.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        SIGN=sign,
        BLOCK_T=_BLOCK_T,
        BLOCK_D=block_d,
        num_warps=warps,
    )
    return out


class _RotaryFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        out = _launch_rotary(x, cos, sin, 1.0)
        ctx.save_for_backward(cos, sin)
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        cos, sin = ctx.saved_tensors
        return _launch_rotary(dy, cos, sin, -1.0), None, None


class _QKRotaryFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        use_norm: bool,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if q.stride(-1) != 1:
            q = q.contiguous()
        if k.stride(-1) != 1:
            k = k.contiguous()
        b, hq, t, d = q.shape
        hk = k.shape[1]
        half = d // 2
        out_q = torch.empty((b, hq, t, d), device=q.device, dtype=q.dtype)
        out_k = torch.empty((b, hk, t, d), device=k.device, dtype=k.dtype)
        inv_q = torch.empty((b * hq, t), device=q.device, dtype=torch.float32) if use_norm else q
        inv_k = torch.empty((b * hk, t), device=k.device, dtype=torch.float32) if use_norm else k
        block_d = triton.next_power_of_2(half)
        warps = 2 if block_d <= 64 else 4
        bh_q = b * hq
        grid = (bh_q + b * hk, triton.cdiv(t, _BLOCK_T))
        _qk_rotary_fwd[grid](
            q, k, cos, sin, out_q, out_k, inv_q, inv_k,
            bh_q, hq, hk, t, half, float(eps),
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            out_q.stride(0), out_q.stride(1), out_q.stride(2),
            out_k.stride(0), out_k.stride(1), out_k.stride(2),
            USE_NORM=use_norm,
            BLOCK_T=_BLOCK_T,
            BLOCK_D=block_d,
            num_warps=warps,
        )
        if use_norm:
            ctx.save_for_backward(cos, sin, q, k, inv_q, inv_k)
        else:
            ctx.save_for_backward(cos, sin)
        ctx.use_norm = use_norm
        return out_q, out_k

    @staticmethod
    def backward(
        ctx, dy_q: torch.Tensor, dy_k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None, None, None, None]:
        if ctx.use_norm:
            cos, sin, q, k, inv_q, inv_k = ctx.saved_tensors
        else:
            cos, sin = ctx.saved_tensors
            q = k = inv_q = inv_k = dy_q
        if dy_q.stride(-1) != 1:
            dy_q = dy_q.contiguous()
        if dy_k.stride(-1) != 1:
            dy_k = dy_k.contiguous()
        b, hq, t, d = dy_q.shape
        hk = dy_k.shape[1]
        half = d // 2
        dx_q = torch.empty((b, hq, t, d), device=dy_q.device, dtype=dy_q.dtype)
        dx_k = torch.empty((b, hk, t, d), device=dy_k.device, dtype=dy_k.dtype)
        block_d = triton.next_power_of_2(half)
        warps = 2 if block_d <= 64 else 4
        bh_q = b * hq
        grid = (bh_q + b * hk, triton.cdiv(t, _BLOCK_T))
        _qk_rotary_bwd[grid](
            dy_q, dy_k, q, k, cos, sin, inv_q, inv_k, dx_q, dx_k,
            bh_q, hq, hk, t, half,
            dy_q.stride(0), dy_q.stride(1), dy_q.stride(2),
            dy_k.stride(0), dy_k.stride(1), dy_k.stride(2),
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            dx_q.stride(0), dx_q.stride(1), dx_q.stride(2),
            dx_k.stride(0), dx_k.stride(1), dx_k.stride(2),
            USE_NORM=ctx.use_norm,
            BLOCK_T=_BLOCK_T,
            BLOCK_D=block_d,
            num_warps=warps,
        )
        return dx_q, dx_k, None, None, None, None


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply half-split RoPE to [B, heads, T, d] via Triton on CUDA or eager on CPU."""
    t, d = x.shape[-2], x.shape[-1]
    if x.is_cuda and t > 0 and d // 2 <= 512:
        return _RotaryFn.apply(x, cos.contiguous(), sin.contiguous())
    return rotary_ref(x, cos, sin)


def apply_qk_rotary(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    qk_norm: bool = False,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply optional per-head QK RMSNorm + half-split RoPE to Q and K in one launch."""
    t, d = q.shape[-2], q.shape[-1]
    if q.is_cuda and t > 0 and d // 2 <= 512:
        return _QKRotaryFn.apply(q, k, cos.contiguous(), sin.contiguous(), bool(qk_norm), float(norm_eps))
    return qk_rotary_ref(q, k, cos, sin, qk_norm=qk_norm, norm_eps=norm_eps)
