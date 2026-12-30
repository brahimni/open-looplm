"""Clean standalone Stage-II adaptive exit-gate fine-tuning CLI (`open_looplm`)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from src.data.mixes import DATA_MIXES, make_mixed_dataloader

from .config import LoopLMConfig
from .trainer import GateTrainConfig, GateTrainer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage-II exit-gate fine-tuning (Ouro Eq. 5-6)")
    p.add_argument("--base-checkpoint", type=str, required=True)
    p.add_argument("--tokens-dir", type=str, required=True)
    p.add_argument("--shard-manifest", type=str, default=None)
    p.add_argument("--mixture", choices=sorted(DATA_MIXES), default="mix_a_marin_balanced")
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--k", type=float, default=50.0)
    p.add_argument("--gamma", type=float, default=0.005)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    is_ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if is_ddp:
        dist.init_process_group(backend="nccl")
        rank, world_size = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    else:
        rank, world_size = 0, 1

    torch.manual_seed(args.seed + rank)
    ckpt = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
    arch_d = ckpt["arch"] if "arch" in ckpt else ckpt["model_config"]
    model_cfg = LoopLMConfig.from_dict(arch_d)
    model_cfg.use_fp8 = False

    out_dir = Path(args.output_dir)
    gate_cfg = GateTrainConfig(
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        grad_accum_steps=args.grad_accum,
        num_recurrent_steps=model_cfg.max_recurrent_steps,
        k=args.k,
        gamma=args.gamma,
        out_ckpt_dir=str(out_dir / "checkpoints"),
        device=args.device,
    )
    trainer = GateTrainer(model_cfg, gate_cfg)
    trainer.load_backbone(args.base_checkpoint)

    dl = make_mixed_dataloader(
        tokens_root=args.tokens_dir,
        mix=args.mixture,
        seq_len=args.seq_len,
        micro_batch_size=args.batch_size,
        seed=args.seed,
        shard_manifest=args.shard_manifest,
    )
    it = iter(dl)
    metrics_path = out_dir / "gate_metrics.jsonl"
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    try:
        while trainer.step < args.max_steps:
            res_step = trainer.micro_step(next(it))
            if not res_step.stepped:
                continue
            step = trainer.step
            if rank == 0 and (step % args.log_every == 0 or step == args.max_steps):
                rec = {
                    "step": step,
                    "loss": float(res_step.metrics.gate_loss.item()),
                    "avg_exit_step": float(res_step.metrics.expected_depth.item()),
                    "grad_norm": float(res_step.grad_norm.item()) if res_step.grad_norm is not None else 0.0,
                    "lr": float(trainer.opt.param_groups[0]["lr"]),
                }
                with metrics_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(
                    f"[gate step {step:5d}/{args.max_steps}] loss={rec['loss']:.4f} "
                    f"avg_exit={rec['avg_exit_step']:.2f} lr={rec['lr']:.2e}",
                    flush=True,
                )
            if step % args.save_every == 0 or step == args.max_steps:
                trainer.save_checkpoint()
    finally:
        if is_ddp:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
