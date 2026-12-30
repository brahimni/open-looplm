"""Fused Triton SwiGLU activation operating directly on packed [..., 2*I] gate_up output.

Avoids splitting `[gate, up]` copies and replaces separate `F.silu` + elementwise
multiply + backward recomputation kernels with a single HBM pass forward and backward.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_BLOCK = 1024


def swiglu_ref(gate_up: torch.Tensor) -> torch.Tensor:
    """Eager reference: silu(gate) * up where gate_up has shape [..., 2 * I]."""
    gate, up = gate_up.chunk(2, dim=-1)
    return (F.silu(gate.float()) * up.float()).to(gate_up.dtype)


@triton.jit
def _swiglu_fwd_kernel(X, OUT, N_ROWS, I_DIM, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = col < I_DIM
    base = row * (2 * I_DIM)
    g = tl.load(X + base + col, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(X + base + I_DIM + col, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    y = (g * sig) * u
    tl.store(OUT + row * I_DIM + col, y.to(OUT.dtype.element_ty), mask=mask)


@triton.jit
def _swiglu_bwd_kernel(DY, X, DX, N_ROWS, I_DIM, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = col < I_DIM
    base = row * (2 * I_DIM)
    dy = tl.load(DY + row * I_DIM + col, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(X + base + col, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(X + base + I_DIM + col, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    silu_g = g * sig
    du = dy * silu_g
    dg = dy * u * sig * (1.0 + g * (1.0 - sig))
    tl.store(DX + base + col, dg.to(DX.dtype.element_ty), mask=mask)
    tl.store(DX + base + I_DIM + col, du.to(DX.dtype.element_ty), mask=mask)


class _FusedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor) -> torch.Tensor:
        orig_shape = gate_up.shape
        i_dim = orig_shape[-1] // 2
        x2d = gate_up.reshape(-1, 2 * i_dim).contiguous()
        n_rows = x2d.shape[0]
        out = torch.empty((n_rows, i_dim), device=x2d.device, dtype=x2d.dtype)
        grid = (n_rows, triton.cdiv(i_dim, _BLOCK))
        _swiglu_fwd_kernel[grid](x2d, out, n_rows, i_dim, BLOCK=_BLOCK, num_warps=4)
        ctx.save_for_backward(x2d)
        ctx.orig_shape = orig_shape
        return out.reshape(*orig_shape[:-1], i_dim)

    @staticmethod
    def backward(ctx, dy: torch.Tensor) -> torch.Tensor:
        (x2d,) = ctx.saved_tensors
        i_dim = x2d.shape[-1] // 2
        dy2d = dy.reshape(-1, i_dim).contiguous()
        n_rows = x2d.shape[0]
        dx = torch.empty_like(x2d)
        grid = (n_rows, triton.cdiv(i_dim, _BLOCK))
        _swiglu_bwd_kernel[grid](dy2d, x2d, dx, n_rows, i_dim, BLOCK=_BLOCK, num_warps=4)
        return dx.reshape(ctx.orig_shape)


def fused_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """Compute SwiGLU on [..., 2*I] via fused Triton kernel on CUDA or eager on CPU."""
    if gate_up.is_cuda and gate_up.numel() > 0:
        return _FusedSwiGLU.apply(gate_up)
    return swiglu_ref(gate_up)
