"""High-efficiency dynamic FP8 linear kernel for Looped Language Models.

Optimizations over naive per-call FP8:
  1. Loop-shared weight cache: quantizes & transposes each layer weight ONCE per
     optimizer step (reused across all T recurrent passes and grad-accum micro-batches).
  2. Tiled 2-D Triton quantize+transpose kernel: reads activation/grad ONCE from HBM
     and writes both row-major and transposed FP8 tensors in L2/SRAM tiles — zero
     `.t().contiguous()` copies in forward or backward.
  3. Native Hopper SM90 / Ada SM89 `torch._scaled_mm` with col-major B layouts.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import nn

_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)
_E5M2_MAX = float(torch.finfo(torch.float8_e5m2).max)
_SCALE_EPS = 1e-12
_TILE = 32

# Global epoch bumped on optimizer.step() to invalidate cached FP8 weights safely
# (Triton optimizers update bf16 weights in-place without bumping tensor._version).
_FP8_CACHE_EPOCH = 0


def invalidate_fp8_cache() -> None:
    """Call after optimizer.step() or load_state_dict() to refresh cached FP8 weights."""
    global _FP8_CACHE_EPOCH
    _FP8_CACHE_EPOCH += 1


@triton.jit
def _fp8_quant_and_t_kernel(
    X, OUT_ROW, OUT_T, SCALE, M, K, max_val, BLOCK: tl.constexpr
):
    pm = tl.program_id(0).to(tl.int64)
    pk = tl.program_id(1).to(tl.int64)
    rows = pm * BLOCK + tl.arange(0, BLOCK)
    cols = pk * BLOCK + tl.arange(0, BLOCK)
    mask = (rows[:, None] < M) & (cols[None, :] < K)

    inv_s = 1.0 / tl.load(SCALE)
    x = tl.load(X + rows[:, None] * K + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    q = tl.clamp(x * inv_s, -max_val, max_val).to(OUT_ROW.dtype.element_ty)

    tl.store(OUT_ROW + rows[:, None] * K + cols[None, :], q, mask=mask)
    tl.store(OUT_T + cols[None, :] * M + rows[:, None], q, mask=mask)


def _quantize_fp8_row_and_t(
    x: torch.Tensor, fp8_dtype: torch.dtype, max_val: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (qx_row [M, K], qx_t [K, M], dequant_scale [1])."""
    m, k = x.shape
    if m == 0 or k == 0:
        empty_r = x.new_empty((m, k), dtype=fp8_dtype)
        empty_t = x.new_empty((k, m), dtype=fp8_dtype)
        return empty_r, empty_t, x.new_ones(1, dtype=torch.float32)
    x_c = x.contiguous()
    amax = x_c.detach().abs().max().float().clamp_min(_SCALE_EPS)
    scale = (amax / max_val).reshape(1)
    if x_c.is_cuda:
        out_row = torch.empty((m, k), device=x_c.device, dtype=fp8_dtype)
        out_t = torch.empty((k, m), device=x_c.device, dtype=fp8_dtype)
        grid = (triton.cdiv(m, _TILE), triton.cdiv(k, _TILE))
        _fp8_quant_and_t_kernel[grid](
            x_c, out_row, out_t, scale, m, k, float(max_val), BLOCK=_TILE, num_warps=4
        )
        return out_row, out_t, scale
    qx_row = (x_c.float() / scale).clamp(-max_val, max_val).contiguous().to(fp8_dtype)
    qx_t = qx_row.t().contiguous()
    return qx_row, qx_t, scale


def _scaled_matmul(
    a_fp8: torch.Tensor,
    sa: torch.Tensor,
    b_fp8_col: torch.Tensor,
    sb: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    fast_accum: bool = True,
) -> torch.Tensor:
    m, k = a_fp8.shape
    n = b_fp8_col.shape[1]
    if m == 0 or k == 0 or n == 0:
        return a_fp8.new_zeros((m, n), dtype=out_dtype)
    if (
        a_fp8.is_cuda
        and m % 16 == 0
        and k % 16 == 0
        and n % 16 == 0
        and a_fp8.is_contiguous()
        and b_fp8_col.stride(0) == 1
    ):
        return torch._scaled_mm(
            a_fp8,
            b_fp8_col,
            scale_a=sa,
            scale_b=sb,
            out_dtype=out_dtype,
            use_fast_accum=fast_accum,
        )
    return (torch.mm(a_fp8.float(), b_fp8_col.float()) * (sa * sb)).to(out_dtype)


class _FP8LinearCachedFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        qw_row: torch.Tensor,
        qw_t: torch.Tensor,
        sw: torch.Tensor,
    ) -> torch.Tensor:
        x2d = x.reshape(-1, x.shape[-1])
        qx_row, qx_t, sx = _quantize_fp8_row_and_t(x2d, torch.float8_e4m3fn, _E4M3_MAX)
        # qw_row is [N, K] contiguous -> qw_row.t() is [K, N] col-major (stride 0 == 1)
        out2d = _scaled_matmul(qx_row, sx, qw_row.t(), sw, x.dtype, fast_accum=True)
        if bias is not None:
            out2d = out2d + bias.to(x.dtype)
        # Save ONLY qx_t (1 byte/elem) + cached qw_t — zero redundant transpose in backward!
        ctx.save_for_backward(qx_t, sx, qw_t, sw)
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.has_bias = bias is not None
        return out2d.reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(
        ctx, dy: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None, None]:
        qx_t, sx, qw_t, sw = ctx.saved_tensors
        dy2d = dy.reshape(-1, dy.shape[-1])
        # Single tiled kernel produces both qdy_row [M, N] and qdy_t [N, M]
        qdy_row, qdy_t, sdy = _quantize_fp8_row_and_t(dy2d, torch.float8_e5m2, _E5M2_MAX)

        dx = None
        if ctx.needs_input_grad[0]:
            # qw_t is [K, N] contiguous -> qw_t.t() is [N, K] col-major
            dx = _scaled_matmul(qdy_row, sdy, qw_t.t(), sw, ctx.x_dtype, fast_accum=False).reshape(ctx.x_shape)

        dw = None
        if ctx.needs_input_grad[1]:
            # qdy_t is [N, M] contiguous; qx_t is [K, M] contiguous -> qx_t.t() is [M, K] col-major
            dw = _scaled_matmul(qdy_t, sdy, qx_t.t(), sx, ctx.w_dtype, fast_accum=False)

        dbias = dy2d.sum(0).to(ctx.w_dtype) if ctx.has_bias and ctx.needs_input_grad[2] else None
        return dx, dw, dbias, None, None, None


@torch.compiler.disable
def fp8_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Functional FP8 linear projection matching `F.linear` signature."""
    qw_row, qw_t, sw = _quantize_fp8_row_and_t(weight, torch.float8_e4m3fn, _E4M3_MAX)
    return _FP8LinearCachedFn.apply(x, weight, bias, qw_row, qw_t, sw)


class FP8Linear(nn.Linear):
    """Drop-in `nn.Linear` subclass with per-step cached FP8 weights for looped execution."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True, device=None, dtype=None):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self._fp8_cache: tuple[int, int, int, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    @classmethod
    def from_linear(cls, mod: nn.Linear) -> FP8Linear:
        out = cls.__new__(cls)
        nn.Module.__init__(out)
        out.in_features = mod.in_features
        out.out_features = mod.out_features
        out.weight = mod.weight
        out.bias = mod.bias
        out._fp8_cache = None
        return out

    def _get_cached_qw(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cache = self._fp8_cache
        w = self.weight
        w_ver = w._version
        w_ptr = w.data_ptr()
        if (
            cache is not None
            and cache[0] == _FP8_CACHE_EPOCH
            and cache[1] == w_ver
            and cache[2] == w_ptr
        ):
            return cache[3], cache[4], cache[5]
        qw_row, qw_t, sw = _quantize_fp8_row_and_t(w, torch.float8_e4m3fn, _E4M3_MAX)
        self._fp8_cache = (_FP8_CACHE_EPOCH, w_ver, w_ptr, qw_row, qw_t, sw)
        return qw_row, qw_t, sw

    @torch.compiler.disable
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        qw_row, qw_t, sw = self._get_cached_qw()
        return _FP8LinearCachedFn.apply(input, self.weight, self.bias, qw_row, qw_t, sw)


def enable_fp8(
    model: nn.Module,
    *,
    min_dim: int = 16,
    skip_names: tuple[str, ...] = ("lm_head", "exit_gate", "q_head", "router"),
) -> int:
    """Replace eligible hidden `nn.Linear` modules in-place with `FP8Linear`."""
    count = 0
    for name, child in list(model.named_children()):
        if name in skip_names:
            continue
        if type(child) is nn.Linear:
            if min(child.in_features, child.out_features) >= min_dim:
                setattr(model, name, FP8Linear.from_linear(child))
                count += 1
        else:
            count += enable_fp8(child, min_dim=min_dim, skip_names=skip_names)
    return count
