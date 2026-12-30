"""Standalone Stage-I and Stage-II training engines for `open_looplm`."""

from __future__ import annotations

import contextlib
import dataclasses
import math
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel as DDP

from src.kernels.fp8 import invalidate_fp8_cache
from src.training.optim import build_optimizer

from .checkpoint import remap_state_dict
from .config import LoopLMConfig
from .loss import (
    Stage1Metrics,
    Stage2Metrics,
    stage1_loss,
    stage1_loss_fused,
    stage2_gate_loss,
    stage2_gate_loss_fused,
)
from .model import LoopLM


def _dist_active() -> bool:
    return dist.is_available() and dist.is_initialized()


def _world_size() -> int:
    return dist.get_world_size() if _dist_active() else 1


def _is_primary() -> bool:
    return not _dist_active() or dist.get_rank() == 0


def _pick_device(spec: str) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if "LOCAL_RANK" in os.environ:
        return torch.device(f"cuda:{os.environ['LOCAL_RANK']}")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _snapshot_rng(dev: torch.device) -> dict:
    snap: dict = {"py": random.getstate(), "cpu": torch.get_rng_state()}
    if dev.type == "cuda" and torch.cuda.is_available():
        snap["cuda"] = torch.cuda.get_rng_state(dev)
    return snap


def _apply_rng(snap: dict | None, dev: torch.device) -> None:
    if not snap:
        return
    if "py" in snap:
        random.setstate(snap["py"])
    if "cpu" in snap:
        torch.set_rng_state(snap["cpu"].cpu())
    if "cuda" in snap and dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_rng_state(snap["cuda"].cpu(), dev)


def lr_factor(
    step: int,
    *,
    schedule: str,
    total_steps: int,
    warmup: int = 0,
    cooldown: int = 0,
    floor_ratio: float = 0.1,
) -> float:
    """Scalar LR multiplier for `constant`, `cosine`, `wsd` (1-sqrt), and `wsd_cosine`."""
    if warmup > 0 and step < warmup:
        return float(step + 1) / float(warmup)
    if schedule == "constant":
        return 1.0
    if schedule == "cosine":
        span = max(1, total_steps - warmup)
        frac = min(1.0, max(0.0, (step - warmup) / span))
        return floor_ratio + 0.5 * (1.0 - floor_ratio) * (1.0 + math.cos(math.pi * frac))
    if schedule in ("wsd", "wsd_cosine"):
        cd = cooldown if cooldown > 0 else max(1, int(0.1 * total_steps))
        start = max(warmup, total_steps - cd)
        if step < start:
            return 1.0
        frac = min(1.0, max(0.0, (step - start) / max(1, total_steps - start)))
        if schedule == "wsd":
            return 1.0 - (1.0 - floor_ratio) * math.sqrt(frac)
        return floor_ratio + 0.5 * (1.0 - floor_ratio) * (1.0 + math.cos(math.pi * frac))
    raise ValueError(f"Unsupported schedule={schedule!r}")


@dataclass
class TrainConfig:
    """Stage-I pretraining hyperparameters and runtime flags."""

    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    optimizer: str = "muon"
    muon_lr: float | None = None
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    dion_alpha: float = 0.25
    fused_adamw: bool = True

    bf16_params: bool = True
    fp32_grad_accum: bool = False
    use_amp: bool = True
    use_fused_ce: bool = True
    ce_chunk_size: int = 4096
    compile_model: bool = False
    gradient_checkpointing: bool = False
    ckpt_mode: str = "layer"

    lr_schedule: str = "wsd"
    warmup_steps: int = 200
    decay_steps: int = 0
    max_steps: int = 15_260
    grad_accum_steps: int = 8
    beta_kl: float = 0.10
    beta_kl_final: float | None = None
    num_recurrent_steps: int | None = None
    loop_curriculum_steps: int = 0
    loop_curriculum_t: int = 2

    out_ckpt_dir: str = "checkpoints"
    keep_last_k: int = 2
    milestone_steps: list[int] = field(default_factory=list)
    eval_only_milestones: bool = True
    device: str = "auto"


@dataclass
class StepResult:
    stepped: bool
    metrics: Stage1Metrics
    grad_norm: Tensor | None = None


class LoopTrainer:
    """Single-GPU / DDP Stage-I trainer with FP32 master weights, milestones, and lineage."""

    def __init__(self, arch: LoopLMConfig, cfg: TrainConfig):
        self.arch = arch
        self.cfg = cfg
        self.device = _pick_device(cfg.device)
        self.primary = _is_primary()

        net = LoopLM(arch).to(self.device)
        net.use_grad_ckpt = cfg.gradient_checkpointing
        net.ckpt_granularity = cfg.ckpt_mode
        if cfg.bf16_params and self.device.type == "cuda":
            net = net.to(dtype=torch.bfloat16)
        if cfg.compile_model and self.device.type == "cuda":
            net.compile_trunk()

        self.module: nn.Module = net
        if _dist_active():
            torch.cuda.set_device(self.device)
            self.module = DDP(self.module, device_ids=[self.device])

        self.opt = build_optimizer(
            self.module,
            optimizer_type=cfg.optimizer,
            lr=cfg.lr,
            betas=(cfg.beta1, cfg.beta2),
            weight_decay=cfg.weight_decay,
            fused_adamw=cfg.fused_adamw,
            master_weights=(cfg.bf16_params and self.device.type == "cuda"),
            muon_lr=cfg.muon_lr,
            muon_momentum=cfg.muon_momentum,
            muon_ns_steps=cfg.muon_ns_steps,
            dion_alpha=cfg.dion_alpha,
        )
        self.step: int = 0
        self._micro_i: int = 0
        self._micro_toks: int = 0
        self.tokens_seen: int = 0
        self.cum_flops: float = 0.0
        self.lineage: dict = {}
        self._apply_lr()

    @property
    def core(self) -> LoopLM:
        return self.module.module if isinstance(self.module, DDP) else self.module

    @property
    def active_loops(self) -> int:
        full_t = self.cfg.num_recurrent_steps or self.arch.max_recurrent_steps
        if self.cfg.loop_curriculum_steps > 0 and self.step < self.cfg.loop_curriculum_steps:
            return min(full_t, max(1, self.cfg.loop_curriculum_t))
        return full_t

    @property
    def active_beta_kl(self) -> float:
        """Current uniform-exit KL weight (supports linear WSD cooldown when `beta_kl_final` is set)."""
        if self.cfg.beta_kl_final is None:
            return float(self.cfg.beta_kl)
        cd = self.cfg.decay_steps if self.cfg.decay_steps > 0 else max(1, int(0.1 * self.cfg.max_steps))
        start = max(self.cfg.warmup_steps, self.cfg.max_steps - cd)
        if self.step < start:
            return float(self.cfg.beta_kl)
        frac = min(1.0, max(0.0, (self.step - start) / max(1, self.cfg.max_steps - start)))
        return float(self.cfg.beta_kl) + (float(self.cfg.beta_kl_final) - float(self.cfg.beta_kl)) * frac

    def _apply_lr(self) -> float:
        factor = lr_factor(
            self.step,
            schedule=self.cfg.lr_schedule,
            total_steps=self.cfg.max_steps,
            warmup=self.cfg.warmup_steps,
            cooldown=self.cfg.decay_steps,
            floor_ratio=self.cfg.min_lr_ratio,
        )
        cur_lr = self.cfg.lr * factor
        for g in self.opt.param_groups:
            g["lr"] = cur_lr * float(g.get("lr_scale", 1.0))
        return cur_lr

    def micro_step(self, batch: Tensor) -> StepResult:
        if isinstance(batch, (list, tuple)):
            batch = batch[0]
        batch = batch.to(self.device, non_blocking=True)
        inp, tgt = batch[:, :-1], batch[:, 1:]

        accum = max(1, self.cfg.grad_accum_steps)
        commit = (self._micro_i + 1) == accum
        loops = self.active_loops

        self.module.train()
        fp32_accum = self.cfg.fp32_grad_accum and hasattr(self.opt, "accumulate_fp32_grads")
        ddp = isinstance(self.module, DDP)
        no_sync = ddp and (fp32_accum or not commit)
        sync_guard = self.module.no_sync() if no_sync else contextlib.nullcontext()
        autocast_on = self.cfg.use_amp and self.device.type == "cuda" and not self.cfg.bf16_params

        with sync_guard:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_on):
                cur_beta_kl = self.active_beta_kl
                if self.cfg.use_fused_ce:
                    res = self.module(inp, num_steps=loops, compute_logits=False)
                    assert res.hidden_states is not None
                    loss, metrics = stage1_loss_fused(
                        res.hidden_states,
                        self.core.unembed.weight,
                        res.exit_lambdas,
                        tgt,
                        beta_kl=cur_beta_kl,
                        chunk_size=self.cfg.ce_chunk_size,
                    )
                else:
                    res = self.module(inp, num_steps=loops, compute_logits=True)
                    assert res.logits is not None
                    loss, metrics = stage1_loss(
                        res.logits, res.exit_lambdas, tgt, beta_kl=cur_beta_kl
                    )
            (loss / accum).backward()

        if fp32_accum:
            self.opt.accumulate_fp32_grads()

        self._micro_toks += int(inp.numel())
        self._micro_i += 1
        if not commit:
            return StepResult(stepped=False, metrics=metrics)

        if fp32_accum and hasattr(self.opt, "grad_params_for_clip"):
            grad_params = self.opt.grad_params_for_clip(self.module.parameters())
            if ddp:
                works = [
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, async_op=True)
                    for p in grad_params
                    if p.grad is not None
                ]
                for w in works:
                    w.wait()
        else:
            grad_params = self.module.parameters()

        gnorm = nn.utils.clip_grad_norm_(grad_params, self.cfg.grad_clip)
        self.opt.step()
        invalidate_fp8_cache()
        self.opt.zero_grad(set_to_none=True)

        global_toks = self._micro_toks * _world_size()
        self.tokens_seen += global_toks
        self.cum_flops += global_toks * self.arch.training_linear_flops_per_token(loops)
        self._micro_toks = 0
        self._micro_i = 0
        self.step += 1
        self._apply_lr()
        return StepResult(stepped=True, metrics=metrics, grad_norm=gnorm.detach())

    def save_checkpoint(self) -> Path:
        root = Path(self.cfg.out_ckpt_dir)
        dest = root / f"ckpt_{self.step:07d}.pt"
        if not self.primary:
            return dest
        root.mkdir(parents=True, exist_ok=True)
        staging = dest.with_suffix(".pt.tmp")
        torch.save(
            {
                "schema": "open_looplm/v2",
                "step": self.step,
                "weights": self.core.state_dict(),
                "opt_state": self.opt.state_dict(),
                "arch": dataclasses.asdict(self.arch),
                "run_cfg": dataclasses.asdict(self.cfg),
                "tokens_seen": self.tokens_seen,
                "cum_flops": self.cum_flops,
                "lineage": self.lineage,
                "rng": _snapshot_rng(self.device),
            },
            staging,
        )
        os.replace(staging, dest)

        if self.cfg.keep_last_k > 0:
            pinned = set(self.cfg.milestone_steps) if not self.cfg.eval_only_milestones else set()
            candidates = []
            for p_file in sorted(root.glob("ckpt_*.pt")):
                try:
                    st = int(p_file.stem.split("_")[1])
                except (IndexError, ValueError):
                    continue
                if st not in pinned:
                    candidates.append(p_file)
            for stale in candidates[: max(0, len(candidates) - self.cfg.keep_last_k)]:
                stale.unlink(missing_ok=True)
        return dest

    def save_milestone_snapshot(self) -> Path:
        """Write compact BF16 weight-only snapshot into sibling `milestones/` (never pruned)."""
        ms_root = Path(self.cfg.out_ckpt_dir).parent / "milestones"
        dest = ms_root / f"step_{self.step:07d}.pt"
        if not self.primary:
            return dest
        ms_root.mkdir(parents=True, exist_ok=True)
        staging = dest.with_suffix(".pt.tmp")
        bf16_sd = {
            k: v.detach().to(dtype=torch.bfloat16, device="cpu") if v.is_floating_point() else v.detach().cpu()
            for k, v in self.core.state_dict().items()
        }
        torch.save(
            {
                "schema": "open_looplm/v2",
                "weights_only": True,
                "step": self.step,
                "weights": bf16_sd,
                "arch": dataclasses.asdict(self.arch),
                "tokens_seen": self.tokens_seen,
                "cum_flops": self.cum_flops,
                "lineage": self.lineage,
            },
            staging,
        )
        os.replace(staging, dest)
        return dest

    def resume_from(self, path: str | Path, *, restore_rng: bool = True) -> int:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        raw_w = blob["weights"] if "weights" in blob else blob["model_state_dict"]
        self.core.load_state_dict(remap_state_dict(raw_w), strict=True)
        opt_sd = blob.get("opt_state", blob.get("optimizer_state_dict"))
        if opt_sd is not None:
            self.opt.load_state_dict(opt_sd)
        invalidate_fp8_cache()
        self.step = int(blob["step"])
        self.tokens_seen = int(blob.get("tokens_seen", 0))
        self.cum_flops = float(blob.get("cum_flops", 0.0))
        self._micro_i = 0
        self._micro_toks = 0
        self._apply_lr()
        if restore_rng and "rng" in blob:
            _apply_rng(blob["rng"], self.device)
        return self.step

    def warm_start(self, path: str | Path) -> None:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        raw_w = blob["weights"] if "weights" in blob else blob["model_state_dict"]
        self.core.load_state_dict(remap_state_dict(raw_w), strict=True)
        if hasattr(self.opt, "masters") and hasattr(self.opt, "params"):
            with torch.no_grad():
                for p, m in zip(self.opt.params, self.opt.masters):
                    m.copy_(p.detach().float())
        invalidate_fp8_cache()
        self.step = 0
        self._micro_i = 0
        self._micro_toks = 0
        self.tokens_seen = 0
        self.cum_flops = 0.0
        self._apply_lr()


@dataclass
class GateTrainConfig:
    """Stage-II adaptive halt-gate training hyperparameters."""

    lr: float = 3e-5
    min_lr_ratio: float = 0.1
    lr_schedule: str = "cosine"
    warmup_steps: int = 100
    decay_steps: int = 0
    beta1: float = 0.9
    beta2: float = 0.95
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    grad_accum_steps: int = 1
    max_steps: int = 10_000
    num_recurrent_steps: int = 4
    k: float = 50.0
    gamma: float = 0.005
    use_amp: bool = True
    use_fused_ce: bool = True
    ce_chunk_size: int = 4096
    out_ckpt_dir: str = "checkpoints"
    device: str = "auto"


@dataclass
class GateStepResult:
    stepped: bool
    metrics: Stage2Metrics
    grad_norm: Tensor | None = None


class GateTrainer:
    """Stage-II halt-gate trainer (freezes LM trunk/embeddings, tunes `halt_head` only)."""

    def __init__(self, arch: LoopLMConfig, cfg: GateTrainConfig):
        self.arch = arch
        self.cfg = cfg
        self.device = _pick_device(cfg.device)
        self.primary = _is_primary()

        net = LoopLM(arch).to(self.device)
        self.module: nn.Module = net
        self._freeze_backbone()
        if _dist_active():
            torch.cuda.set_device(self.device)
            self.module = DDP(self.module, device_ids=[self.device])
        self.opt = torch.optim.AdamW(
            self.core.halt_head.parameters(),
            lr=cfg.lr,
            betas=(cfg.beta1, cfg.beta2),
            weight_decay=cfg.weight_decay,
            fused=(self.device.type == "cuda"),
        )
        self.step = 0
        self._micro_i = 0
        self._apply_lr()

    @property
    def core(self) -> LoopLM:
        return self.module.module if isinstance(self.module, DDP) else self.module

    def _freeze_backbone(self) -> None:
        for name, param in self.core.named_parameters():
            param.requires_grad_("halt_head" in name)

    def _apply_lr(self) -> float:
        cur_lr = self.cfg.lr * lr_factor(
            self.step,
            schedule=self.cfg.lr_schedule,
            total_steps=self.cfg.max_steps,
            warmup=self.cfg.warmup_steps,
            cooldown=self.cfg.decay_steps,
            floor_ratio=self.cfg.min_lr_ratio,
        )
        for g in self.opt.param_groups:
            g["lr"] = cur_lr
        return cur_lr

    def load_backbone(self, path: str | Path) -> int:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        raw_w = blob["weights"] if "weights" in blob else blob["model_state_dict"]
        self.core.load_state_dict(remap_state_dict(raw_w), strict=True)
        self._freeze_backbone()
        invalidate_fp8_cache()
        return int(blob.get("step", 0))

    def micro_step(self, batch: Tensor) -> GateStepResult:
        if isinstance(batch, (list, tuple)):
            batch = batch[0]
        batch = batch.to(self.device, non_blocking=True)
        inp, tgt = batch[:, :-1], batch[:, 1:]

        accum = max(1, self.cfg.grad_accum_steps)
        commit = (self._micro_i + 1) == accum
        sync_guard = (
            self.module.no_sync()
            if (isinstance(self.module, DDP) and not commit)
            else contextlib.nullcontext()
        )
        amp_on = self.cfg.use_amp and self.device.type == "cuda"

        self.module.train()
        with sync_guard:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                if self.cfg.use_fused_ce:
                    res = self.module(inp, num_steps=self.cfg.num_recurrent_steps, compute_logits=False)
                    assert res.hidden_states is not None
                    loss, metrics = stage2_gate_loss_fused(
                        res.hidden_states,
                        self.core.unembed.weight,
                        res.exit_lambdas,
                        tgt,
                        k=self.cfg.k,
                        gamma=self.cfg.gamma,
                        chunk_size=self.cfg.ce_chunk_size,
                    )
                else:
                    res = self.module(inp, num_steps=self.cfg.num_recurrent_steps, compute_logits=True)
                    assert res.logits is not None
                    loss, metrics = stage2_gate_loss(
                        res.logits, res.exit_lambdas, tgt, k=self.cfg.k, gamma=self.cfg.gamma
                    )
            (loss / accum).backward()

        self._micro_i += 1
        if not commit:
            return GateStepResult(stepped=False, metrics=metrics)

        gnorm = nn.utils.clip_grad_norm_(self.core.halt_head.parameters(), self.cfg.grad_clip)
        self.opt.step()
        invalidate_fp8_cache()
        self.opt.zero_grad(set_to_none=True)
        self._micro_i = 0
        self.step += 1
        self._apply_lr()
        return GateStepResult(stepped=True, metrics=metrics, grad_norm=gnorm.detach())

    def save_checkpoint(self) -> Path:
        root = Path(self.cfg.out_ckpt_dir)
        dest = root / f"halt_{self.step:07d}.pt"
        if not self.primary:
            return dest
        root.mkdir(parents=True, exist_ok=True)
        staging = dest.with_suffix(".pt.tmp")
        torch.save(
            {
                "schema": "open_looplm/v2",
                "step": self.step,
                "weights": self.core.state_dict(),
                "opt_state": self.opt.state_dict(),
                "arch": dataclasses.asdict(self.arch),
                "gate_cfg": dataclasses.asdict(self.cfg),
            },
            staging,
        )
        os.replace(staging, dest)
        return dest
