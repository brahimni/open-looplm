"""Fused Triton AdamW kernel for bf16 gradients + fp32 master weights.

Single HBM pass per parameter: reads bf16 grad + fp32 master/moments, writes
updated fp32 master/moments + cast bf16 model weight without temporary fp32
gradient allocations.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

_BLOCK = 1024


@triton.jit
def _fused_master_adamw_kernel(
    P, G, M, EXP_AVG, EXP_AVG_SQ, N,
    lr, beta1, beta2, eps, wd, step_size, inv_sqrt_bc2,
    HAS_CAST_PARAM: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < N

    g = tl.load(G + off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(M + off, mask=mask, other=0.0)
    m1 = tl.load(EXP_AVG + off, mask=mask, other=0.0)
    m2 = tl.load(EXP_AVG_SQ + off, mask=mask, other=0.0)

    w = w * (1.0 - lr * wd)
    m1 = beta1 * m1 + (1.0 - beta1) * g
    m2 = beta2 * m2 + (1.0 - beta2) * g * g
    denom = tl.sqrt(m2) * inv_sqrt_bc2 + eps
    w = w - step_size * (m1 / denom)

    tl.store(M + off, w, mask=mask)
    tl.store(EXP_AVG + off, m1, mask=mask)
    tl.store(EXP_AVG_SQ + off, m2, mask=mask)
    if HAS_CAST_PARAM:
        tl.store(P + off, w.to(P.dtype.element_ty), mask=mask)


def fused_master_adamw_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    master: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    step: int,
) -> None:
    """Update `master`, `exp_avg`, `exp_avg_sq` (fp32) and `param` (bf16) in one pass."""
    n = master.numel()
    if n == 0:
        return
    bc1 = 1.0 - beta1 ** step
    bc2 = 1.0 - beta2 ** step
    step_size = lr / bc1
    inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
    has_cast = param.data_ptr() != master.data_ptr()
    grid = (triton.cdiv(n, _BLOCK),)
    _fused_master_adamw_kernel[grid](
        param, grad.contiguous(), master, exp_avg, exp_avg_sq, n,
        float(lr), float(beta1), float(beta2), float(eps), float(weight_decay),
        float(step_size), float(inv_sqrt_bc2),
        HAS_CAST_PARAM=has_cast, BLOCK=_BLOCK, num_warps=4,
    )
