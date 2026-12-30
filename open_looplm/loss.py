"""Stage-I entropy-regularized and Stage-II adaptive halt-gate objectives (Ouro Eq. 3-6)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from src.kernels.looplm_ce import (
    WeightedChunkedLoopCE,
    chunked_token_nll,
    exit_pmf_from_hazards,
)


@dataclass
class Stage1Metrics:
    total_loss: Tensor
    lm_nll: Tensor
    exit_entropy: Tensor
    expected_depth: Tensor
    step_nlls: list[Tensor]


@dataclass
class Stage2Metrics:
    gate_loss: Tensor
    expected_depth: Tensor
    step_gate_losses: list[Tensor]


def _valid_mask_and_count(targets: Tensor, ignore_index: int) -> tuple[Tensor, Tensor]:
    valid = (targets != ignore_index).to(torch.float32)
    return valid, valid.sum().clamp_min(1.0)


def _exit_summary(pmf: Tensor, valid: Tensor, count: Tensor) -> tuple[Tensor, Tensor]:
    """Return `(mean_entropy, expected_depth)` over valid positions for `pmf [T, B, S]`."""
    ent_tok = -(pmf * pmf.clamp_min(1e-10).log()).sum(dim=0)
    mean_ent = (ent_tok * valid).sum() / count
    with torch.no_grad():
        depths = torch.arange(1, pmf.shape[0] + 1, device=pmf.device, dtype=torch.float32).view(-1, 1, 1)
        exp_depth = ((pmf * depths).sum(dim=0) * valid).sum() / count
    return mean_ent, exp_depth


def hazards_to_exit_pmf(halt_hazards: list[Tensor]) -> Tensor:
    """Convert list of `T` hazard tensors `[B, S]` into exit pmf `[T, B, S]`."""
    return exit_pmf_from_hazards(torch.stack(halt_hazards, dim=0))


def stage1_loss(
    step_logits: list[Tensor],
    halt_hazards: list[Tensor],
    targets: Tensor,
    *,
    beta_kl: float = 0.10,
    ignore_index: int = -100,
) -> tuple[Tensor, Stage1Metrics]:
    """Eager Ouro Stage-I objective: `E_{p(t|x)}[NLL_t] - beta_kl * H(p(.|x))`."""
    pmf = hazards_to_exit_pmf(halt_hazards)
    valid, count = _valid_mask_and_count(targets, ignore_index)

    nll_list: list[Tensor] = []
    step_means: list[Tensor] = []
    flat_y = targets.reshape(-1)
    for lg in step_logits:
        tok_nll = F.cross_entropy(
            lg.float().reshape(-1, lg.shape[-1]),
            flat_y,
            ignore_index=ignore_index,
            reduction="none",
        ).reshape_as(targets)
        nll_list.append(tok_nll)
        step_means.append(((tok_nll * valid).sum() / count).detach())

    lm_nll = ((pmf * torch.stack(nll_list, dim=0)).sum(dim=0) * valid).sum() / count
    mean_ent, exp_depth = _exit_summary(pmf, valid, count)
    objective = lm_nll - beta_kl * mean_ent

    return objective, Stage1Metrics(
        total_loss=objective.detach(),
        lm_nll=lm_nll.detach(),
        exit_entropy=mean_ent.detach(),
        expected_depth=exp_depth.detach(),
        step_nlls=step_means,
    )


def stage1_loss_fused(
    step_hidden: list[Tensor],
    unembed_weight: Tensor,
    halt_hazards: list[Tensor],
    targets: Tensor,
    *,
    beta_kl: float = 0.10,
    ignore_index: int = -100,
    chunk_size: int = 4096,
) -> tuple[Tensor, Stage1Metrics]:
    """Chunked-vocab Stage-I objective avoiding `[T, B, S, V]` logits materialization."""
    t_steps = len(step_hidden)
    bsz, seq_len, dim = step_hidden[0].shape
    n_toks = bsz * seq_len

    h_stack = torch.stack([h.reshape(n_toks, dim) for h in step_hidden], dim=0)
    pmf = hazards_to_exit_pmf(halt_hazards)
    lm_nll, step_means_t = WeightedChunkedLoopCE.apply(
        h_stack, unembed_weight, targets.reshape(n_toks), pmf.reshape(t_steps, n_toks),
        chunk_size, ignore_index,
    )
    valid, count = _valid_mask_and_count(targets, ignore_index)
    mean_ent, exp_depth = _exit_summary(pmf, valid, count)
    objective = lm_nll - beta_kl * mean_ent

    return objective, Stage1Metrics(
        total_loss=objective.detach(),
        lm_nll=lm_nll.detach(),
        exit_entropy=mean_ent.detach(),
        expected_depth=exp_depth.detach(),
        step_nlls=[step_means_t[t] for t in range(t_steps)],
    )


def _stage2_bce_from_nlls(
    nll_stack: Tensor,
    halt_hazards: list[Tensor],
    targets: Tensor,
    *,
    k: float,
    gamma: float,
    ignore_index: int,
) -> tuple[Tensor, Stage2Metrics]:
    t_steps = nll_stack.shape[0]
    if t_steps < 2:
        raise ValueError("Stage-II adaptive halt objective requires T >= 2")
    valid, count = _valid_mask_and_count(targets, ignore_index)

    # Vectorized across steps t = 1..T-1 (1-indexed 2..T)
    gain = (nll_stack[:-1] - nll_stack[1:]).clamp_min(0.0)          # [T-1, B, S]
    target_cont = torch.sigmoid(k * (gain - gamma))                # [T-1, B, S]
    lam = torch.stack(halt_hazards[1:], dim=0).float().clamp(1e-7, 1.0 - 1e-7)
    bce = -(target_cont * torch.log(1.0 - lam) + (1.0 - target_cont) * torch.log(lam))
    per_step = [((bce[idx] * valid).sum() / count) for idx in range(t_steps - 1)]
    loss = torch.stack(per_step).mean()

    with torch.no_grad():
        pmf = hazards_to_exit_pmf(halt_hazards)
        _, exp_depth = _exit_summary(pmf, valid, count)

    return loss, Stage2Metrics(
        gate_loss=loss.detach(),
        expected_depth=exp_depth.detach(),
        step_gate_losses=[x.detach() for x in per_step],
    )


def stage2_gate_loss(
    step_logits: list[Tensor],
    halt_hazards: list[Tensor],
    targets: Tensor,
    *,
    k: float = 50.0,
    gamma: float = 0.005,
    ignore_index: int = -100,
) -> tuple[Tensor, Stage2Metrics]:
    """Eager Ouro Stage-II adaptive halt-gate objective (LM frozen)."""
    flat_y = targets.reshape(-1)
    with torch.no_grad():
        nlls = torch.stack(
            [
                F.cross_entropy(
                    lg.float().reshape(-1, lg.shape[-1]),
                    flat_y,
                    ignore_index=ignore_index,
                    reduction="none",
                ).reshape_as(targets)
                for lg in step_logits
            ],
            dim=0,
        )
    return _stage2_bce_from_nlls(nlls, halt_hazards, targets, k=k, gamma=gamma, ignore_index=ignore_index)


def stage2_gate_loss_fused(
    step_hidden: list[Tensor],
    unembed_weight: Tensor,
    halt_hazards: list[Tensor],
    targets: Tensor,
    *,
    k: float = 50.0,
    gamma: float = 0.005,
    ignore_index: int = -100,
    chunk_size: int = 4096,
) -> tuple[Tensor, Stage2Metrics]:
    """Chunked-vocab Ouro Stage-II adaptive halt-gate objective (LM frozen)."""
    nlls = chunked_token_nll(
        step_hidden, unembed_weight, targets, ignore_index=ignore_index, chunk_size=chunk_size
    )
    return _stage2_bce_from_nlls(nlls, halt_hazards, targets, k=k, gamma=gamma, ignore_index=ignore_index)
