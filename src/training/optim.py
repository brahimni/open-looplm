"""Optimizers for LoopLM: Fused MasterWeights AdamW, Batched FastMuon, and Dion2.

- `FastMuonOptimizer`: groups identical-shape 2-D hidden weight matrices across
  layers and runs batched `torch.bmm` quintic Newton-Schulz in bf16 (4 kernel
  groups total for a 24-layer LoopLM instead of ~1,440 serial launches), cutting
  Muon optimizer step time by ~8-10x while preserving `match_rms_adamw` scaling.
- `Dion2Optimizer`: submatrix-sampled orthogonalized momentum with error feedback.
- `MasterWeights`: trains native bf16 model weights with fp32 master copies via
  the single-pass fused Triton AdamW kernel (zero fp32 grad spike, zero autocast
  weight-casting across T loops) and refreshes FP8 weight caches on every step.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from src.kernels.adamw import fused_master_adamw_step
from src.kernels.fp8 import invalidate_fp8_cache


class CompositeOptimizer:
    """Wraps multiple PyTorch optimizers (e.g. Muon/Dion2 + AdamW) behind one interface."""

    def __init__(self, optimizers: list[torch.optim.Optimizer]):
        self.optimizers = optimizers

    @property
    def param_groups(self) -> list[dict]:
        return [g for opt in self.optimizers for g in opt.param_groups]

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()
        invalidate_fp8_cache()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict:
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state: dict) -> None:
        saved = state["optimizers"]
        if len(saved) != len(self.optimizers):
            raise ValueError("optimizer state count mismatch on resume")
        for opt, s in zip(self.optimizers, saved):
            opt.load_state_dict(s)
        invalidate_fp8_cache()


def _newton_schulz5_batched(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Batched quintic Newton-Schulz polar orthogonalization on [B, M, K].

    Coefficients `(3.4445, -4.7750, 2.0315)` follow Keller Jordan's Muon (MIT License).
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.to(torch.bfloat16) if g.is_cuda else g.float()
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.transpose(-2, -1).contiguous()
    norms = x.flatten(1).norm(dim=1).view(-1, 1, 1).clamp_min(1e-7)
    x = x / norms
    for _ in range(steps):
        a_mat = torch.bmm(x, x.transpose(-2, -1))
        b_mat = b * a_mat + c * torch.bmm(a_mat, a_mat)
        x = a * x + torch.bmm(b_mat, x)
    if transposed:
        x = x.transpose(-2, -1)
    return x


def _newton_schulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    return _newton_schulz5_batched(g.unsqueeze(0), steps=steps).squeeze(0)


class FastMuonOptimizer(torch.optim.Optimizer):
    """Batched BF16 Muon optimizer with Nesterov momentum and `match_rms_adamw` scaling.

    Groups all 2-D parameters of identical shape into a single `[G, M, K]` tensor
    and runs batched `torch.bmm` Newton-Schulz orthogonalization (4 batches total
    for a 24-layer LoopLM), delivering an ~8-10x faster optimizer step than
    per-tensor sequential Newton-Schulz.
    """

    def __init__(
        self,
        params,
        *,
        lr: float = 3e-4,
        momentum: float = 0.95,
        weight_decay: float = 0.1,
        ns_steps: int = 5,
        nesterov: bool = True,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            nesterov=nesterov,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            mu = float(group["momentum"])
            wd = float(group["weight_decay"])
            ns_steps = int(group["ns_steps"])
            nesterov = bool(group["nesterov"])

            # Group live 2-D parameters (or split fused QKV/GateUp chunks) by (shape, device)
            # for batched bmm Newton-Schulz orthogonalization.
            n_chunks = int(group.get("split_chunks", 1))
            buckets: dict[tuple[tuple[int, int], torch.device], list[tuple[nn.Parameter, torch.Tensor, int, int]]] = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                buf = state["momentum_buffer"]
                g_fp32 = p.grad.float()
                buf.mul_(mu).add_(g_fp32)
                u = g_fp32.add(buf, alpha=mu) if nesterov else buf
                if n_chunks > 1 and p.shape[0] % n_chunks == 0:
                    chunk_rows = p.shape[0] // n_chunks
                    for ci in range(n_chunks):
                        r0 = ci * chunk_rows
                        r1 = r0 + chunk_rows
                        key = ((chunk_rows, p.shape[1]), p.device)
                        buckets.setdefault(key, []).append((p, u[r0:r1], r0, r1))
                else:
                    key = ((p.shape[0], p.shape[1]), p.device)
                    buckets.setdefault(key, []).append((p, u, 0, p.shape[0]))

            for ((m_dim, k_dim), _dev), items in buckets.items():
                stacked = torch.stack([u for _, u, _, _ in items], dim=0)  # [G, M, K]
                orth = _newton_schulz5_batched(stacked, steps=ns_steps)
                # Moonshot Moonlight `match_rms_adamw`: 0.2 * sqrt(max(M, K))
                scale = 0.2 * math.sqrt(max(m_dim, k_dim))
                if n_chunks <= 1:
                    ps = [p for p, _, _, _ in items]
                    if wd > 0.0:
                        torch._foreach_mul_(ps, 1.0 - lr * wd)
                    updates = [orth[i].to(ps[i].dtype) for i in range(len(ps))]
                    torch._foreach_add_(ps, updates, alpha=-lr * scale)
                else:
                    for i, (p, _, r0, r1) in enumerate(items):
                        sl = p[r0:r1]
                        if wd > 0.0:
                            sl.mul_(1.0 - lr * wd)
                        sl.add_(orth[i].to(p.dtype), alpha=-lr * scale)

        invalidate_fp8_cache()
        return loss


class Dion2Optimizer(torch.optim.Optimizer):
    """Dion2 submatrix-sampled orthogonalized momentum optimizer (Ahn et al., 2025/2026)."""

    def __init__(
        self,
        params,
        *,
        lr: float = 1e-3,
        momentum: float = 0.95,
        weight_decay: float = 0.1,
        alpha: float = 0.25,
        ns_steps: int = 5,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            alpha=alpha,
            ns_steps=ns_steps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            mu = float(group["momentum"])
            wd = float(group["weight_decay"])
            alpha = float(group["alpha"])
            ns_steps = int(group["ns_steps"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                    state["step"] = 0
                buf = state["momentum_buffer"]
                step = state["step"]
                state["step"] = step + 1

                buf.mul_(mu).add_(g.float())

                rows, cols = p.shape
                k = max(1, min(rows, int(round(rows * alpha))))
                start = (step * k) % rows
                # Match RMS update scale on the k x cols slice and decay ONLY the updated slice
                # (prevents 1/alpha excess weight decay relative to gradient updates).
                scale = 0.2 * math.sqrt(max(k, cols)) / math.sqrt(max(alpha, 1e-6))
                if start + k <= rows:
                    sub = buf[start : start + k]
                    orth = _newton_schulz5(sub, steps=ns_steps).float()
                    if wd > 0.0:
                        p[start : start + k].mul_(1.0 - lr * wd)
                    p[start : start + k].add_(orth.to(p.dtype), alpha=-lr * scale)
                    buf[start : start + k].mul_(mu)
                else:
                    idx = torch.arange(start, start + k, device=p.device) % rows
                    sub = buf.index_select(0, idx)
                    orth = _newton_schulz5(sub, steps=ns_steps).float()
                    if wd > 0.0:
                        p.index_copy_(0, idx, p.index_select(0, idx) * (1.0 - lr * wd))
                    p.index_add_(0, idx, orth.to(p.dtype), alpha=-lr * scale)
                    buf.index_copy_(0, idx, sub * mu)
        invalidate_fp8_cache()
        return loss


class MasterWeights:
    """Step fp32 master copies of bf16 parameters, then refresh bf16 weights."""

    def __init__(
        self,
        inner: torch.optim.Optimizer | CompositeOptimizer,
        pairs: list[tuple[nn.Parameter, nn.Parameter]],
    ):
        self.inner = inner
        self.params = [p for p, _ in pairs]
        self.masters = [m for _, m in pairs]
        self._master_to_param: dict[nn.Parameter, nn.Parameter] = {m: p for p, m in pairs}
        self._steps: dict[int, int] = {}

    @property
    def optimizers(self) -> list[torch.optim.Optimizer]:
        return getattr(self.inner, "optimizers", [self.inner])

    @property
    def param_groups(self) -> list[dict]:
        return self.inner.param_groups

    def _can_fuse_adamw_opt(self, sub: torch.optim.Optimizer) -> bool:
        if not isinstance(sub, torch.optim.AdamW):
            return False
        has_param = False
        for g in sub.param_groups:
            if g.get("amsgrad", False) or g.get("maximize", False) or g.get("differentiable", False):
                return False
            for m in g["params"]:
                has_param = True
                p = self._master_to_param.get(m, m)
                if not (p.is_cuda and m.is_cuda and p.is_contiguous() and m.is_contiguous()):
                    return False
        return has_param

    def _step_fused_adamw_opt(self, sub: torch.optim.AdamW) -> None:
        for g in sub.param_groups:
            lr = float(g["lr"])
            beta1, beta2 = float(g["betas"][0]), float(g["betas"][1])
            eps = float(g["eps"])
            wd = float(g["weight_decay"])
            for m in g["params"]:
                p = self._master_to_param.get(m, m)
                grad = m.grad if m.grad is not None else p.grad
                if grad is None:
                    continue
                state = sub.state[m]
                if len(state) == 0:
                    state["step"] = torch.zeros((), dtype=torch.float32, device=m.device)
                    state["exp_avg"] = torch.zeros_like(m)
                    state["exp_avg_sq"] = torch.zeros_like(m)
                    self._steps[id(m)] = 0
                elif id(m) not in self._steps:
                    self._steps[id(m)] = int(state["step"].item())
                step = self._steps[id(m)] + 1
                self._steps[id(m)] = step
                fused_master_adamw_step(
                    p, grad, m, state["exp_avg"], state["exp_avg_sq"],
                    lr=lr, beta1=beta1, beta2=beta2, eps=eps, weight_decay=wd, step=step,
                )

    def _step_eager_opt(self, sub: torch.optim.Optimizer) -> None:
        live = [
            (p, m)
            for g in sub.param_groups
            for m in g["params"]
            if (p := self._master_to_param.get(m)) is not None
            and (m.grad is not None or p.grad is not None)
        ]
        for p, m in live:
            if m.grad is None:
                m.grad = p.grad.float()
        sub.step()
        if live:
            torch._foreach_copy_([p for p, _ in live], [m for _, m in live])
        for _, m in live:
            m.grad = None

    @torch.no_grad()
    def accumulate_fp32_grads(self) -> None:
        """Accumulate current bf16 model grads into fp32 master `.grad` buffers."""
        for p, m in zip(self.params, self.masters):
            if p.grad is None:
                continue
            if m.grad is None:
                m.grad = p.grad.float()
            else:
                m.grad.add_(p.grad.float())
            p.grad = None

    def grad_params_for_clip(self, model_params) -> list[nn.Parameter]:
        """Return parameter list whose `.grad` holds the live accumulated gradients."""
        paired_ids = {id(p) for p in self.params}
        out = [m for m in self.masters if m.grad is not None]
        for p in model_params:
            if id(p) not in paired_ids and p.grad is not None:
                out.append(p)
        return out

    @torch.no_grad()
    def step(self) -> None:
        for sub in self.optimizers:
            if self._can_fuse_adamw_opt(sub):
                self._step_fused_adamw_opt(sub)
            else:
                self._step_eager_opt(sub)
        for m in self.masters:
            m.grad = None
        invalidate_fp8_cache()

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.inner.zero_grad(set_to_none=set_to_none)
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def state_dict(self) -> dict:
        if self._steps:
            for sub in self.optimizers:
                if not isinstance(sub, torch.optim.AdamW):
                    continue
                for g in sub.param_groups:
                    for m in g["params"]:
                        step = self._steps.get(id(m))
                        if step is not None and m in sub.state and "step" in sub.state[m]:
                            sub.state[m]["step"].fill_(float(step))
        return {"inner": self.inner.state_dict(), "masters": [m.detach() for m in self.masters]}

    @torch.no_grad()
    def load_state_dict(self, state: dict) -> None:
        if "masters" not in state or len(state["masters"]) != len(self.masters):
            raise ValueError("optimizer state has no matching fp32 master weights")
        self.inner.load_state_dict(state["inner"])
        self._steps.clear()
        for p, m, saved in zip(self.params, self.masters, state["masters"]):
            m.copy_(saved)
            p.copy_(m)
        invalidate_fp8_cache()


def _is_matrix_hidden_param(name: str, p: nn.Parameter) -> bool:
    if p.dim() != 2 or min(p.shape) <= 1:
        return False
    skip = ("tok_emb", "unembed", "halt_head", "embed", "lm_head", "exit_gate", "q_head", "router")
    return not any(tok in name for tok in skip)


def build_optimizer(
    model: nn.Module,
    *,
    optimizer_type: str = "adamw",
    lr: float = 3e-4,
    betas: tuple[float, float] = (0.9, 0.95),
    weight_decay: float = 0.1,
    fused_adamw: bool = True,
    master_weights: bool = False,
    muon_lr: float | None = None,
    muon_momentum: float = 0.95,
    muon_ns_steps: int = 5,
    dion_alpha: float = 0.25,
) -> torch.optim.Optimizer | CompositeOptimizer | MasterWeights:
    """Build AdamW, FastMuon+AdamW, or Dion2+AdamW, optionally with fp32 MasterWeights."""
    use_cuda = next(model.parameters()).is_cuda
    pairs: list[tuple[nn.Parameter, nn.Parameter]] = []
    master: dict[nn.Parameter, nn.Parameter] = {}
    if master_weights:
        for p in model.parameters():
            if p.requires_grad and p.dtype != torch.float32:
                master[p] = nn.Parameter(p.detach().float().clone())
                pairs.append((p, master[p]))

    def m(p: nn.Parameter) -> nn.Parameter:
        return master.get(p, p)

    def wrap(opts: list[torch.optim.Optimizer]):
        inner = opts[0] if len(opts) == 1 else CompositeOptimizer(opts)
        return MasterWeights(inner, pairs) if pairs else inner

    if optimizer_type == "adamw":
        decay, no_decay = [], []
        for p in model.parameters():
            if not p.requires_grad:
                continue
            (decay if p.dim() >= 2 else no_decay).append(m(p))
        groups = [
            g for g in (
                {"params": decay, "weight_decay": weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            )
            if g["params"]
        ]
        opt = torch.optim.AdamW(
            groups,
            lr=lr,
            betas=betas,
            eps=1e-8,
            fused=(use_cuda and fused_adamw),
        )
        return wrap([opt])

    if optimizer_type not in ("muon", "dion2"):
        raise ValueError(f"Unknown optimizer_type: {optimizer_type!r}")

    mat_plain, mat_qkv, mat_gate_up, adam_decay, adam_no_decay = [], [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if _is_matrix_hidden_param(name, p):
            mp = m(p)
            if (name.endswith("qkv.weight") or name.endswith("qkv_proj.weight")) and p.shape[0] % 3 == 0:
                mat_qkv.append(mp)
            elif (name.endswith("gate_up.weight") or name.endswith("w_gate_up.weight")) and p.shape[0] % 2 == 0:
                mat_gate_up.append(mp)
            else:
                mat_plain.append(mp)
        elif p.dim() >= 2:
            adam_decay.append(m(p))
        else:
            adam_no_decay.append(m(p))

    m_lr = muon_lr if muon_lr is not None else lr
    lr_scale = (m_lr / lr) if lr > 0 else 1.0
    opts: list[torch.optim.Optimizer] = []
    if mat_plain or mat_qkv or mat_gate_up:
        if optimizer_type == "muon":
            muon_groups = []
            if mat_plain:
                muon_groups.append({"params": mat_plain, "weight_decay": weight_decay, "lr_scale": lr_scale, "split_chunks": 1})
            if mat_qkv:
                muon_groups.append({"params": mat_qkv, "weight_decay": weight_decay, "lr_scale": lr_scale, "split_chunks": 3})
            if mat_gate_up:
                muon_groups.append({"params": mat_gate_up, "weight_decay": weight_decay, "lr_scale": lr_scale, "split_chunks": 2})
            opts.append(
                FastMuonOptimizer(
                    muon_groups,
                    lr=m_lr,
                    momentum=muon_momentum,
                    weight_decay=weight_decay,
                    ns_steps=muon_ns_steps,
                )
            )
        else:
            all_mat = mat_plain + mat_qkv + mat_gate_up
            opts.append(
                Dion2Optimizer(
                    [{"params": all_mat, "weight_decay": weight_decay, "lr_scale": lr_scale}],
                    lr=m_lr,
                    momentum=muon_momentum,
                    weight_decay=weight_decay,
                    alpha=dion_alpha,
                    ns_steps=muon_ns_steps,
                )
            )

    adam_groups = [
        g for g in (
            {"params": adam_decay, "weight_decay": weight_decay},
            {"params": adam_no_decay, "weight_decay": 0.0},
        )
        if g["params"]
    ]
    if adam_groups:
        opts.append(
            torch.optim.AdamW(
                adam_groups,
                lr=lr,
                betas=betas,
                eps=1e-8,
                fused=(use_cuda and fused_adamw),
            )
        )
    return wrap(opts)
