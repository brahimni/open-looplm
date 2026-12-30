"""Fused chunked linear cross-entropy kernels for Looped Language Models.

Eliminates materializing `[T, B, S, V]` logits by streaming vocab projections
in token chunks, computing online FP32 log-sum-exp in Triton, overwriting the
chunk logits buffer in-place with weighted softmax gradients, and accumulating
`d_hidden` and `d_weight` directly with zero host-device syncs.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

_LSE_TILE = 2048
_GRAD_TILE = 2048


def exit_pmf_from_hazards(hazards: Tensor) -> Tensor:
    """Vectorized Ouro Eq. (3) conversion from stacked hazards `[T, B, S]` to exit pmf `[T, B, S]`."""
    if hazards.shape[0] == 1:
        return torch.ones_like(hazards, dtype=torch.float32)
    lam = hazards.float()
    ones = torch.ones_like(lam[:1])
    surv = torch.cat((ones, torch.cumprod(1.0 - lam[:-1], dim=0)), dim=0)
    pmf = torch.empty_like(lam)
    pmf[:-1] = lam[:-1] * surv[:-1]
    pmf[-1] = surv[-1]
    return pmf


@triton.jit
def _lse_ce_kernel(
    OUT_LSE,
    OUT_CE,
    LOGITS,
    TARGETS,
    ignore_index,
    V: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    target = tl.load(TARGETS + row).to(tl.int64)
    if target == ignore_index:
        tl.store(OUT_LSE + row, 0.0)
        tl.store(OUT_CE + row, 0.0)
        return
    target_logit = tl.load(LOGITS + row * V + target).to(tl.float32)
    m_acc = -float("inf")
    l_acc = 0.0
    for i in range(0, V, TILE):
        j = i + tl.arange(0, TILE)
        logit = tl.load(LOGITS + row * V + j, mask=j < V, other=-float("inf")).to(tl.float32)
        m_new = tl.maximum(m_acc, tl.max(logit, axis=0))
        l_acc = l_acc * tl.exp(m_acc - m_new) + tl.sum(tl.exp(logit - m_new), axis=0)
        m_acc = m_new
    lse = m_acc + tl.log(l_acc)
    tl.store(OUT_LSE + row, lse)
    tl.store(OUT_CE + row, lse - target_logit)


@triton.jit
def _weighted_g_kernel(
    LOGITS,
    LSE,
    TARGETS,
    WEIGHTS,
    DENOM,
    ignore_index,
    V: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * TILE + tl.arange(0, TILE)
    m = col < V
    t = tl.load(TARGETS + row).to(tl.int64)
    idx = row * V + col
    if t == ignore_index:
        tl.store(LOGITS + idx, tl.zeros([TILE], dtype=LOGITS.dtype.element_ty), mask=m)
        return
    scale = tl.load(WEIGHTS + row).to(tl.float32) / tl.load(DENOM)
    lse = tl.load(LSE + row)
    logit = tl.load(LOGITS + idx, mask=m, other=0.0).to(tl.float32)
    g = tl.exp(logit - lse)
    g = tl.where(col == t, g - 1.0, g) * scale
    tl.store(LOGITS + idx, g.to(LOGITS.dtype.element_ty), mask=m)


def _chunk_lse_ce_cuda(
    hc: Tensor,
    w: Tensor,
    yc: Tensor,
    ignore_index: int,
) -> tuple[Tensor, Tensor, Tensor]:
    v_dim = w.shape[0]
    m_rows = hc.shape[0]
    logits = torch.mm(hc, w.t()).contiguous()
    lse = torch.empty(m_rows, device=hc.device, dtype=torch.float32)
    ce = torch.empty(m_rows, device=hc.device, dtype=torch.float32)
    _lse_ce_kernel[(m_rows,)](
        lse, ce, logits, yc, ignore_index, V=v_dim, TILE=_LSE_TILE, num_warps=8
    )
    return logits, lse, ce


class WeightedChunkedLoopCE(torch.autograd.Function):
    """Chunked expected cross-entropy `(1/N_valid) * sum_{t,i} pmf[t,i] * CE(h[t,i]@W^T, y[i])`."""

    @staticmethod
    def forward(
        ctx,
        h_stack: Tensor,
        w: Tensor,
        y: Tensor,
        pmf_flat: Tensor,
        chunk_size: int = 4096,
        ignore_index: int = -100,
    ) -> tuple[Tensor, Tensor]:
        t_steps, n_toks, h_dim = h_stack.shape
        device = h_stack.device
        compute_dtype = h_stack.dtype
        w_cast = w if w.dtype == compute_dtype else w.to(compute_dtype)

        y_flat = y.contiguous()
        p_flat = pmf_flat.contiguous()
        valid = y_flat != ignore_index
        denom = valid.sum().clamp(min=1).to(torch.float32)

        dh = torch.empty_like(h_stack)
        ce_per_tok = torch.empty((t_steps, n_toks), device=device, dtype=torch.float32)
        dw_acc = torch.zeros_like(w, dtype=torch.float32)

        if h_stack.is_cuda:
            dw_buf = torch.empty_like(w_cast)
            v_dim = w_cast.shape[0]
            g_grid_y = triton.cdiv(v_dim, _GRAD_TILE)
            for t in range(t_steps):
                ht = h_stack[t]
                pt = p_flat[t]
                for i in range(0, n_toks, chunk_size):
                    j = min(i + chunk_size, n_toks)
                    hc = ht[i:j].contiguous()
                    yc = y_flat[i:j]
                    pc = pt[i:j]
                    logits, lse, ce_c = _chunk_lse_ce_cuda(hc, w_cast, yc, ignore_index)
                    ce_per_tok[t, i:j] = ce_c
                    _weighted_g_kernel[(j - i, g_grid_y)](
                        logits,
                        lse,
                        yc,
                        pc,
                        denom,
                        ignore_index,
                        V=v_dim,
                        TILE=_GRAD_TILE,
                        num_warps=4,
                    )
                    torch.mm(logits, w_cast, out=dh[t, i:j])
                    torch.mm(logits.t(), hc, out=dw_buf)
                    dw_acc.add_(dw_buf)
        else:
            for t in range(t_steps):
                ht = h_stack[t]
                pt = p_flat[t].float()
                for i in range(0, n_toks, chunk_size):
                    j = min(i + chunk_size, n_toks)
                    hc = ht[i:j]
                    yc = y_flat[i:j]
                    vc = valid[i:j]
                    pc = pt[i:j]
                    logits = hc.float() @ w.float().t()
                    lse = logits.logsumexp(dim=-1)
                    safe_y = yc.where(vc, torch.zeros_like(yc))
                    target_logit = logits.gather(1, safe_y[:, None]).squeeze(1)
                    ce_c = (lse - target_logit).where(vc, torch.zeros_like(lse))
                    ce_per_tok[t, i:j] = ce_c
                    g = (logits - lse[:, None]).exp_()
                    g.scatter_add_(1, safe_y[:, None], (-vc.to(g.dtype))[:, None])
                    g.mul_((pc * vc.to(g.dtype) / denom)[:, None])
                    dh[t, i:j] = g.to(compute_dtype) @ w_cast
                    dw_acc.add_(g.t() @ hc.float())

        expected_nll = (p_flat.float() * ce_per_tok).sum() / denom
        step_nlls = (ce_per_tok.sum(dim=1) / denom).detach()

        ctx.save_for_backward(dh, dw_acc.to(w.dtype), ce_per_tok, denom)
        ctx.p_dtype = pmf_flat.dtype
        return expected_nll, step_nlls

    @staticmethod
    def backward(
        ctx, grad_nll: Tensor, _grad_step_nlls: Tensor | None
    ) -> tuple[Tensor, Tensor, None, Tensor, None, None]:
        dh, dw, ce_per_tok, denom = ctx.saved_tensors
        g_scalar = grad_nll.to(dh.dtype)
        d_h = dh * g_scalar
        d_w = dw * grad_nll.to(dw.dtype)
        d_p = (ce_per_tok * (grad_nll.float() / denom)).to(ctx.p_dtype)
        return d_h, d_w, None, d_p, None, None


def chunked_token_nll(
    hidden_states: list[Tensor],
    unembed_weight: Tensor,
    targets: Tensor,
    *,
    ignore_index: int = -100,
    chunk_size: int = 4096,
) -> Tensor:
    """Compute detached per-step, per-token NLL `[T, B, S]` without full logits materialization."""
    t_steps = len(hidden_states)
    bsz, seq_len, dim = hidden_states[0].shape
    n_toks = bsz * seq_len
    y_flat = targets.reshape(n_toks).contiguous()
    valid = y_flat != ignore_index
    out = torch.empty((t_steps, n_toks), device=y_flat.device, dtype=torch.float32)

    with torch.no_grad():
        compute_dtype = hidden_states[0].dtype
        w_det = unembed_weight.detach()
        if w_det.dtype != compute_dtype:
            w_det = w_det.to(compute_dtype)
        for t in range(t_steps):
            ht = hidden_states[t].detach().reshape(n_toks, dim)
            for i in range(0, n_toks, chunk_size):
                j = min(i + chunk_size, n_toks)
                hc = ht[i:j].contiguous()
                yc = y_flat[i:j]
                if ht.is_cuda:
                    _, _, ce_c = _chunk_lse_ce_cuda(hc, w_det, yc, ignore_index)
                else:
                    lg = hc.float() @ unembed_weight.detach().float().t()
                    lse = lg.logsumexp(dim=-1)
                    vc = valid[i:j]
                    safe_y = yc.where(vc, torch.zeros_like(yc))
                    ce_c = (lse - lg.gather(1, safe_y[:, None]).squeeze(1)).where(vc, torch.zeros_like(lse))
                out[t, i:j] = ce_c
    return out.view(t_steps, bsz, seq_len)
