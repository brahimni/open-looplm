"""Clean standalone Stage-I pretraining CLI for `open_looplm` (single-GPU & DDP)."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path

import torch
import torch.distributed as dist

from src.data.mixes import DATA_MIXES, make_mixed_dataloader
from src.eval.bpb_eval import evaluate_bpb

from .config import PRESETS, LoopLMConfig
from .trainer import LoopTrainer, TrainConfig

_GPU_BF16_TFLOPS = (
    ("H200", 989.0),
    ("H100", 989.0),
    ("B200", 2250.0),
    ("A100", 312.0),
    ("L40S", 362.0),
    ("6000 ADA", 182.1),   # True BF16 Tensor Core peak with FP32 accumulation on AD102
    ("5000 ADA", 130.6),
    ("4090", 330.3),
    ("5090", 419.0),
)


def _gpu_peak_tflops(device: torch.device) -> float:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    name = torch.cuda.get_device_name(device).upper()
    for key, tflops in _GPU_BF16_TFLOPS:
        if key in name:
            return tflops
    return 312.0


def _parse_milestones(raw: str) -> list[int]:
    return sorted({int(x.strip()) for x in raw.split(",") if x.strip()})


def _collect_provenance(manifest_path: str | None, val_path: str | None) -> dict:
    """Capture git commit SHA, dirty state, and file SHA-256 hashes (Marin-style lineage)."""
    repo_root = Path(__file__).resolve().parent.parent
    git_sha, git_branch, git_dirty = "unknown", "unknown", None
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL
        ).decode().strip()
        git_branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL
        ).decode().strip()
        dirty_out = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo_root, stderr=subprocess.DEVNULL
        ).decode().strip()
        git_dirty = bool(dirty_out)
    except Exception:
        head_file = repo_root / ".git" / "HEAD"
        if head_file.is_file():
            head = head_file.read_text().strip()
            if head.startswith("ref: "):
                ref = head[5:].strip()
                git_branch = ref.rsplit("/", 1)[-1]
                ref_file = repo_root / ".git" / ref
                if ref_file.is_file():
                    git_sha = ref_file.read_text().strip()
                else:
                    packed = repo_root / ".git" / "packed-refs"
                    if packed.is_file():
                        for line in packed.read_text().splitlines():
                            if not line.startswith("#") and line.endswith(f" {ref}"):
                                git_sha = line.split()[0]
                                break
            elif len(head) >= 7:
                git_sha = head
                git_branch = "HEAD"

    def _sha256(path_str: str | None) -> str | None:
        if not path_str:
            return None
        p = Path(path_str)
        return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None

    return {
        "git_sha": git_sha,
        "git_branch": git_branch,
        "git_dirty": git_dirty,
        "shard_manifest_sha256": _sha256(manifest_path),
        "validation_sha256": _sha256(val_path),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a LoopLM with the standalone open_looplm engine")
    p.add_argument("--preset", choices=sorted(PRESETS), default="60m_core")
    p.add_argument("--vocab-size", type=int, default=49_152)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--num-steps", type=int, default=4)
    p.add_argument("--rope-base", type=float, default=10_000.0)
    p.add_argument("--norm-type", choices=("sandwich", "pre"), default="sandwich")
    p.add_argument("--no-norm-affine", action="store_true")
    p.add_argument("--qk-norm", action="store_true")
    p.add_argument("--prelude-layers", type=int, default=0)
    p.add_argument("--coda-layers", type=int, default=0)
    p.add_argument("--bptt-steps", type=int, default=None)
    p.add_argument("--no-fused-kernels", action="store_true")
    p.add_argument("--use-fp8", action="store_true")

    # Data
    p.add_argument("--tokens-dir", type=str, required=True)
    p.add_argument("--shard-manifest", type=str, default=None)
    p.add_argument("--mixture", choices=sorted(DATA_MIXES), default="mix_a_marin_balanced")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)

    # Optimization & schedule
    p.add_argument("--optimizer", choices=("adamw", "muon", "dion2"), default="muon")
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--muon-lr", type=float, default=None)
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--muon-ns-steps", type=int, default=5)
    p.add_argument("--dion-alpha", type=float, default=0.25)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--lr-schedule", choices=("constant", "cosine", "wsd"), default="wsd")
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--decay-steps", type=int, default=0)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--max-steps", type=int, default=15_260)
    p.add_argument("--beta-kl", type=float, default=0.10)
    p.add_argument("--beta-kl-final", type=float, default=None)
    p.add_argument("--loop-curriculum-steps", type=int, default=0)
    p.add_argument("--loop-curriculum-t", type=int, default=2)

    # Precision & memory
    p.add_argument("--no-bf16-params", action="store_true")
    p.add_argument("--fp32-grad-accum", action="store_true")
    p.add_argument("--no-fused-ce", action="store_true")
    p.add_argument("--ce-chunk-size", type=int, default=4096)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--ckpt-mode", choices=("layer", "loop"), default="layer")

    # Logging, eval, checkpointing
    p.add_argument("--exp-id", type=str, default="", help="Preregistered experiment ID (e.g. EXP-002)")
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=2500)
    p.add_argument("--keep-last-k", type=int, default=2)
    p.add_argument("--milestone-steps", type=str, default="")
    p.add_argument("--eval-only-milestones", action="store_true")
    p.add_argument("--resume-from", type=str, default=None)
    p.add_argument("--init-from", type=str, default=None)
    p.add_argument("--val-jsonl", type=str, default=None)
    p.add_argument("--tokenizer-dir", type=str, default=None)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--val-window-mode", choices=("truncate", "sliding"), default="truncate")
    p.add_argument("--dump-final-per-doc", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    is_ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if is_ddp:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
    else:
        rank, world_size = 0, 1

    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed + rank)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model_cfg = PRESETS[args.preset](
        vocab_size=args.vocab_size,
        max_seq_len=args.seq_len,
        max_recurrent_steps=args.num_steps,
        rope_base=args.rope_base,
        beta_kl=args.beta_kl,
        norm_type=args.norm_type,
        norm_affine=(not args.no_norm_affine),
        qk_norm=args.qk_norm,
        prelude_layers=args.prelude_layers,
        coda_layers=args.coda_layers,
        bptt_steps=args.bptt_steps,
        use_fused_kernels=(not args.no_fused_kernels),
        use_fp8=args.use_fp8,
    )

    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    milestones = _parse_milestones(args.milestone_steps)
    milestone_set = set(milestones)

    train_cfg = TrainConfig(
        lr=args.lr,
        min_lr_ratio=args.min_lr_ratio,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        optimizer=args.optimizer,
        muon_lr=args.muon_lr,
        muon_momentum=args.muon_momentum,
        muon_ns_steps=args.muon_ns_steps,
        dion_alpha=args.dion_alpha,
        bf16_params=(not args.no_bf16_params),
        fp32_grad_accum=args.fp32_grad_accum,
        use_fused_ce=(not args.no_fused_ce),
        ce_chunk_size=args.ce_chunk_size,
        compile_model=args.compile,
        gradient_checkpointing=args.grad_checkpoint,
        ckpt_mode=args.ckpt_mode,
        lr_schedule=args.lr_schedule,
        warmup_steps=args.warmup_steps,
        decay_steps=args.decay_steps,
        max_steps=args.max_steps,
        grad_accum_steps=args.grad_accum,
        beta_kl=args.beta_kl,
        beta_kl_final=args.beta_kl_final,
        num_recurrent_steps=args.num_steps,
        loop_curriculum_steps=args.loop_curriculum_steps,
        loop_curriculum_t=args.loop_curriculum_t,
        out_ckpt_dir=str(ckpt_dir),
        keep_last_k=args.keep_last_k,
        milestone_steps=milestones,
        eval_only_milestones=args.eval_only_milestones,
        device=args.device,
    )

    trainer = LoopTrainer(model_cfg, train_cfg)
    if args.resume_from:
        trainer.resume_from(args.resume_from)
    elif args.init_from:
        trainer.warm_start(args.init_from)

    skip_micro = trainer.step * args.grad_accum
    dataloader = make_mixed_dataloader(
        tokens_root=args.tokens_dir,
        mix=args.mixture,
        seq_len=args.seq_len,
        micro_batch_size=args.batch_size,
        seed=args.seed,
        shard_manifest=args.shard_manifest,
        skip_batches_per_rank=skip_micro,
    )

    tok = None
    val_path = Path(args.val_jsonl) if args.val_jsonl else None
    if rank == 0 and val_path and args.tokenizer_dir:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)

    provenance = _collect_provenance(args.shard_manifest, args.val_jsonl)
    if args.exp_id:
        provenance["exp_id"] = args.exp_id
    trainer.lineage = provenance

    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(
            json.dumps(
                {
                    "engine": "open_looplm_v1",
                    "provenance": provenance,
                    "model": dataclasses.asdict(model_cfg),
                    "train": dataclasses.asdict(train_cfg),
                    "args": vars(args),
                    "world_size": world_size,
                },
                indent=2,
            )
        )

    stop_requested = False

    def _on_signal(signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGUSR1, _on_signal)

    peak_tflops = _gpu_peak_tflops(trainer.device)
    n_non_emb = model_cfg.non_embedding_parameters()
    n_eff_non_emb = model_cfg.effective_non_emb_parameters(args.num_steps)
    n_eff_hw = model_cfg.effective_parameters(args.num_steps)

    metrics_path = out_dir / "metrics.jsonl"
    data_iter = iter(dataloader)
    t_start = time.perf_counter()
    t_win = t_start
    tok_win = trainer.tokens_seen
    flops_win = trainer.cum_flops

    try:
        while trainer.step < args.max_steps and not stop_requested:
            batch = next(data_iter)
            res_step = trainer.micro_step(batch)
            if not res_step.stepped:
                continue

            step = trainer.step
            m = res_step.metrics
            if rank == 0 and (step % args.log_every == 0 or step == args.max_steps):
                now = time.perf_counter()
                dt = max(1e-6, now - t_win)
                tok_s = (trainer.tokens_seen - tok_win) / dt
                flops_s = (trainer.cum_flops - flops_win) / dt
                mfu = (100.0 * flops_s / (peak_tflops * 1e12 * world_size)) if peak_tflops > 0 else 0.0
                peak_gb = (
                    torch.cuda.max_memory_allocated(trainer.device) / (1024**3)
                    if trainer.device.type == "cuda"
                    else 0.0
                )
                task_loss = float(m.lm_nll.item())
                rec = {
                    "step": step,
                    "elapsed_s": round(now - t_start, 2),
                    "tokens": trainer.tokens_seen,
                    "tpp_unique": trainer.tokens_seen / max(1, n_non_emb),
                    "tpp_eff_non_emb": trainer.tokens_seen / max(1, n_eff_non_emb),
                    "tpp_eff": trainer.tokens_seen / max(1, n_eff_hw),
                    "flops": trainer.cum_flops,
                    "loss": float(m.total_loss.item()),
                    "task_loss": task_loss,
                    "entropy": float(m.exit_entropy.item()),
                    "avg_exit_step": float(m.expected_depth.item()),
                    "grad_norm": float(res_step.grad_norm.item()) if res_step.grad_norm is not None else 0.0,
                    "lr": float(trainer.opt.param_groups[-1]["lr"]),
                    "beta_kl": float(trainer.active_beta_kl),
                    "tok_s": tok_s,
                    "tok_s_per_gpu": tok_s / world_size,
                    "mfu": mfu,
                    "peak_vram_gb": round(peak_gb, 2),
                    "per_step_losses": [float(x.item()) for x in m.step_nlls],
                }
                with metrics_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(
                    f"[step {step:6d}/{args.max_steps}] tok={trainer.tokens_seen/1e6:7.1f}M "
                    f"task={task_loss:.4f} H={rec['entropy']:.3f} exit={rec['avg_exit_step']:.2f} "
                    f"gn={rec['grad_norm']:.2f} lr={rec['lr']:.2e} {tok_s/1e3:.1f}k tok/s MFU={mfu:.1f}%",
                    flush=True,
                )
                t_win = now
                tok_win = trainer.tokens_seen
                flops_win = trainer.cum_flops

            if rank == 0 and tok is not None and val_path is not None and args.eval_every > 0 and (
                step % args.eval_every == 0 or step == args.max_steps
            ):
                res = evaluate_bpb(
                    trainer.core,
                    tok,
                    val_path,
                    max_seq_len=args.seq_len,
                    device=trainer.device,
                    num_steps=args.num_steps,
                    use_bf16=True,
                    window_mode=args.val_window_mode,
                )
                ev = {
                    "step": step,
                    "tokens": trainer.tokens_seen,
                    "flops": trainer.cum_flops,
                    "val_bpb": res.overall_bpb,
                    "val_per_step_bpb": res.per_step_bpb,
                    "val_per_source_bpb": res.per_source_bpb,
                    "val_exit_stats": res.exit_stats,
                }
                with metrics_path.open("a") as f:
                    f.write(json.dumps(ev) + "\n")
                print(
                    f"  [val step {step}] bpb={res.overall_bpb:.6f} steps={res.per_step_bpb}",
                    flush=True,
                )

            if args.eval_only_milestones and step in milestone_set:
                trainer.save_milestone_snapshot()

            if (args.save_every > 0 and step % args.save_every == 0) or step == args.max_steps or (
                not args.eval_only_milestones and step in milestone_set
            ):
                trainer.save_checkpoint()

            if is_ddp:
                stop_t = torch.tensor([1 if stop_requested else 0], device=trainer.device, dtype=torch.int32)
                dist.all_reduce(stop_t, op=dist.ReduceOp.MAX)
                if int(stop_t.item()) > 0:
                    stop_requested = True

        if stop_requested:
            trainer.save_checkpoint()

        if is_ddp:
            # Synchronize and tear down NCCL cleanly BEFORE rank 0 runs multi-minute single-GPU final evals.
            dist.barrier()
            dist.destroy_process_group()
            is_ddp = False

        if rank == 0 and args.dump_final_per_doc and tok is not None and val_path is not None:
            for mode in ("truncate", "sliding"):
                res = evaluate_bpb(
                    trainer.core,
                    tok,
                    val_path,
                    max_seq_len=args.seq_len,
                    device=trainer.device,
                    num_steps=args.num_steps,
                    use_bf16=True,
                    window_mode=mode,
                    return_per_doc=True,
                )
                (out_dir / f"final_per_doc_{mode}.json").write_text(
                    json.dumps(dataclasses.asdict(res), indent=2)
                )
    finally:
        if is_ddp:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
