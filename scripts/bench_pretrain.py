#!/usr/bin/env python
"""Paired same-GPU throughput benchmark and CUDA profiler for `open_looplm`."""

from __future__ import annotations

import argparse
import gc
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from open_looplm import PRESETS, LoopLM, LoopLMConfig, stage1_loss, stage1_loss_fused
from src.kernels.fp8 import invalidate_fp8_cache
from src.training.optim import build_optimizer


def gpu_peak_bf16_tflops() -> tuple[str, float]:
    if not torch.cuda.is_available():
        return "CPU", 1.0
    name = torch.cuda.get_device_name(0)
    upper = name.upper()
    if "H100" in upper or "H200" in upper:
        return name, 989.0
    if "B200" in upper:
        return name, 2250.0
    if "6000 ADA" in upper:
        return name, 364.2
    if "5000 ADA" in upper:
        return name, 130.6
    if "L40S" in upper:
        return name, 362.0
    if "A100" in upper:
        return name, 312.0
    return name, 312.0


def build_preset(
    name: str,
    seq_len: int,
    num_steps: int,
    *,
    norm_type: str = "sandwich",
    use_fused_kernels: bool = True,
    use_fp8: bool = False,
    qk_norm: bool = False,
    bptt_steps: int | None = None,
) -> LoopLMConfig:
    return PRESETS[name](
        max_seq_len=seq_len,
        max_recurrent_steps=num_steps,
        norm_type=norm_type,
        use_fused_kernels=use_fused_kernels,
        use_fp8=use_fp8,
        qk_norm=qk_norm,
        bptt_steps=bptt_steps,
    )


def flops_per_token(cfg: LoopLMConfig, seq_len: int, num_steps: int) -> tuple[float, float, int, int]:
    total_params = cfg.num_parameters()
    eff_params = cfg.effective_parameters(num_steps)
    linear_flops = cfg.training_linear_flops_per_token(num_steps)
    bwd_frac = min(cfg.bptt_steps, num_steps) / max(1, num_steps) if cfg.bptt_steps is not None else 1.0
    bptt_scale = (1.0 + 2.0 * bwd_frac) / 3.0
    attn_flops = (
        6.0
        * (cfg.prelude_layers + cfg.coda_layers + cfg.num_layers * num_steps)
        * seq_len
        * cfg.hidden_size
        * bptt_scale
    )
    return linear_flops, linear_flops + attn_flops, total_params, eff_params


def run_arm(
    cfg: LoopLMConfig,
    *,
    batch_size: int,
    seq_len: int,
    num_steps: int,
    grad_ckpt: bool,
    ckpt_mode: str = "layer",
    use_fused_ce: bool = True,
    bf16_params: bool = True,
    optimizer_type: str = "muon",
    fused_adamw: bool = True,
    compile_model: bool = False,
    ce_chunk_size: int = 8192,
    grad_accum: int = 8,
    warmup: int = 3,
    timed: int = 8,
    profile: bool = False,
    label: str = "arm",
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed(0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model = LoopLM(cfg).to(device)
    model.use_grad_ckpt = grad_ckpt
    model.ckpt_granularity = ckpt_mode
    if bf16_params and device.type == "cuda":
        model = model.to(dtype=torch.bfloat16)
    if compile_model and device.type == "cuda":
        torch._dynamo.reset()
        model.compile_trunk()

    optimizer = build_optimizer(
        model,
        optimizer_type=optimizer_type,
        lr=3e-4,
        betas=(0.9, 0.95),
        weight_decay=0.1,
        fused_adamw=fused_adamw,
        master_weights=(bf16_params and device.type == "cuda"),
    )

    tokens = torch.randint(0, cfg.vocab_size, (batch_size, seq_len + 1), device=device)
    x = tokens[:, :-1]
    targets = tokens[:, 1:]
    use_autocast = (device.type == "cuda") and (not bf16_params)

    def step_fn() -> float:
        model.train()
        last_l = 0.0
        for _ in range(grad_accum):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
                out = model(x, num_steps=num_steps, compute_logits=(not use_fused_ce))
                if use_fused_ce:
                    assert out.hidden_states is not None
                    loss, _ = stage1_loss_fused(
                        out.hidden_states,
                        model.unembed.weight,
                        out.exit_lambdas,
                        targets,
                        beta_kl=cfg.beta_kl,
                        chunk_size=ce_chunk_size,
                    )
                else:
                    assert out.logits is not None
                    loss, _ = stage1_loss(out.logits, out.exit_lambdas, targets, beta_kl=cfg.beta_kl)
            (loss / grad_accum).backward()
            last_l = float(loss.detach())
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        invalidate_fp8_cache()
        optimizer.zero_grad(set_to_none=True)
        return last_l

    try:
        for _ in range(warmup):
            step_fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        times_ms: list[float] = []
        last_loss = 0.0
        for _ in range(timed):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            last_loss = step_fn()
            if device.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
        med_ms = statistics.median(times_ms)
        toks_per_step = batch_size * grad_accum * seq_len
        tok_s = toks_per_step / (med_ms / 1000.0)
        gpu_name, peak_tflops = gpu_peak_bf16_tflops()
        lin_f, tot_f, total_p, eff_p = flops_per_token(cfg, seq_len, num_steps)
        mfu_lin = (lin_f * tok_s) / (peak_tflops * 1e12) * 100.0
        mfu_tot = (tot_f * tok_s) / (peak_tflops * 1e12) * 100.0

        print(
            f"[{label}] {gpu_name} | params={total_p/1e6:.1f}M (eff={eff_p/1e6:.1f}M, T={num_steps}) "
            f"| B={batch_size}x{grad_accum} S={seq_len} ckpt={grad_ckpt} | "
            f"med={med_ms:.1f} ms | {tok_s:,.0f} tok/s | "
            f"MFU(6ND)={mfu_lin:.1f}% MFU(tot)={mfu_tot:.1f}% | "
            f"peak={peak_gb:.2f} GB | loss={last_loss:.4f}",
            flush=True,
        )

        if profile and device.type == "cuda":
            activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            with torch.profiler.profile(activities=activities, record_shapes=False) as prof:
                for _ in range(2):
                    step_fn()
                torch.cuda.synchronize()
            print(f"\n--- Top 20 CUDA ops ({label}, 2 steps) ---")
            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20))
            print(flush=True)
    finally:
        del model, optimizer, tokens, x, targets
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "label": label,
        "med_ms": med_ms,
        "tok_s": tok_s,
        "mfu_6nd": mfu_lin,
        "mfu_tot": mfu_tot,
        "peak_gb": peak_gb,
        "loss": last_loss,
    }


def run_paired_suite(
    preset: str,
    base_b: int,
    base_ckpt: bool,
    fast_b: int,
    fast_ckpt: bool,
    seq_len: int,
    num_steps: int,
    warmup: int,
    timed: int,
    profile: bool,
    grad_accum: int = 8,
) -> None:
    print(
        f"\n================ PAIRED BENCHMARK: {preset} (S={seq_len}, T={num_steps}, accum={grad_accum}) ================",
        flush=True,
    )
    base_accum = max(1, (fast_b * grad_accum) // max(1, base_b))
    cfg_eager = build_preset(
        preset, seq_len, num_steps, norm_type="sandwich", use_fused_kernels=False, use_fp8=False
    )
    r_base = run_arm(
        cfg_eager, batch_size=base_b, seq_len=seq_len, num_steps=num_steps,
        grad_ckpt=base_ckpt, use_fused_ce=False, bf16_params=False,
        optimizer_type="adamw", fused_adamw=False, grad_accum=base_accum,
        warmup=warmup, timed=timed, profile=False, label=f"{preset}-eager-base",
    )

    cfg_bf16 = build_preset(
        preset, seq_len, num_steps, norm_type="sandwich", use_fused_kernels=True, use_fp8=False
    )
    r_sand_bf16 = run_arm(
        cfg_bf16, batch_size=fast_b, seq_len=seq_len, num_steps=num_steps,
        grad_ckpt=fast_ckpt, use_fused_ce=True, bf16_params=True,
        optimizer_type="adamw", fused_adamw=True, grad_accum=grad_accum,
        warmup=warmup, timed=timed, profile=False, label=f"{preset}-bf16-sand-adamw",
    )

    cfg_fp8 = build_preset(
        preset, seq_len, num_steps, norm_type="sandwich", use_fused_kernels=True, use_fp8=True
    )
    r_sand_fp8 = run_arm(
        cfg_fp8, batch_size=fast_b, seq_len=seq_len, num_steps=num_steps,
        grad_ckpt=fast_ckpt, use_fused_ce=True, bf16_params=True,
        optimizer_type="adamw", fused_adamw=True, grad_accum=grad_accum,
        warmup=warmup, timed=timed, profile=False, label=f"{preset}-fp8-sand-adamw",
    )
    r_muon_fp8 = run_arm(
        cfg_fp8, batch_size=fast_b, seq_len=seq_len, num_steps=num_steps,
        grad_ckpt=fast_ckpt, use_fused_ce=True, bf16_params=True,
        optimizer_type="muon", fused_adamw=True, grad_accum=grad_accum,
        warmup=warmup, timed=timed, profile=profile, label=f"{preset}-fp8-sand-muon",
    )

    r_base2 = run_arm(
        cfg_eager, batch_size=base_b, seq_len=seq_len, num_steps=num_steps,
        grad_ckpt=base_ckpt, use_fused_ce=False, bf16_params=False,
        optimizer_type="adamw", fused_adamw=False, grad_accum=base_accum,
        warmup=warmup, timed=timed, profile=False, label=f"{preset}-eager-base-2",
    )
    base_tok_s = 0.5 * (r_base["tok_s"] + r_base2["tok_s"])
    print(f"\n--- Summary for {preset} (eager baseline mean = {base_tok_s:,.0f} tok/s) ---")
    for r in (r_sand_bf16, r_sand_fp8, r_muon_fp8):
        print(
            f"  {r['label']:<24} | {r['tok_s']:>9,.0f} tok/s | "
            f"{r['tok_s'] / base_tok_s:5.2f}x | MFU(6ND)={r['mfu_6nd']:5.1f}% | peak={r['peak_gb']:5.2f} GB",
            flush=True,
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="sweep-pair", choices=["pair", "sweep-pair"])
    p.add_argument("--preset", default="145m", choices=sorted(PRESETS))
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--fast-batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--num-steps", type=int, default=4)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--fast-grad-ckpt", action="store_true")
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--timed", type=int, default=8)
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()

    if args.mode == "sweep-pair":
        is_h100 = torch.cuda.is_available() and "H100" in torch.cuda.get_device_name(0).upper()
        specs = (
            [("145m", 4, False, 8, False), ("500m", 4, True, 4, False), ("1b", 4, True, 4, False)]
            if is_h100
            else [("145m", 4, False, 4, False), ("500m", 4, True, 2, False), ("1b", 2, True, 2, False)]
        )
        for preset, b_bs, b_ckpt, f_bs, f_ckpt in specs:
            run_paired_suite(
                preset, b_bs, b_ckpt, f_bs, f_ckpt,
                args.seq_len, args.num_steps, args.warmup, args.timed,
                profile=(args.profile and preset == "145m"),
                grad_accum=args.grad_accum,
            )
    else:
        run_paired_suite(
            args.preset, args.batch_size, args.grad_ckpt,
            args.fast_batch_size, args.fast_grad_ckpt,
            args.seq_len, args.num_steps, args.warmup, args.timed, args.profile,
            grad_accum=args.grad_accum,
        )


if __name__ == "__main__":
    main()
