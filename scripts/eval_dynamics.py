#!/usr/bin/env python
"""Evaluate LoopLM training dynamics across intermediate checkpoints (§6).

Scans a checkpoint or milestone directory (`step_*.pt`), evaluates every checkpoint
on the frozen `validation.jsonl`, and computes:
  - Per-loop-step BPB across `t = 1..max_eval_steps` (including `T > T_max` extrapolation e.g. `t = 5..8`)
  - Paired 448-doc bootstrap 95% CIs for within-checkpoint depth refinement:
      * Delta_{1->T_train} = BPB(T=1) - BPB(T=T_train)  (overall and per-domain)
      * Delta_{T_train->T_extrap} = BPB(T=T_train) - BPB(T=T_extrap) when extrapolated
  - Learned exit-distribution statistics on `validation.jsonl`:
      * mean_exit_step, exit_entropy, exit_probs (overall and per-domain)
  - Optional per-doc NLL JSON caching per checkpoint for cross-run matched-compute comparisons.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.compare_runs_ci import load_model_from_ckpt, paired_bootstrap_bpb_diff
from src.eval.bpb_eval import evaluate_bpb


def _parse_step(path: Path) -> int:
    try:
        return int(path.stem.split("_")[1])
    except (IndexError, ValueError):
        return -1


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate LoopLM training dynamics across checkpoints")
    p.add_argument("--ckpt-dir", required=True, help="Directory containing step_*.pt checkpoints or milestones")
    p.add_argument("--tokenizer-id", required=True)
    p.add_argument("--validation-path", required=True)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--max-eval-steps", type=int, default=8,
                   help="Number of recurrent steps to evaluate for LoopLM models (e.g. 8 for T=1..4 + T=5..8 extrapolation; dense T=1 models automatically evaluate T=1).")
    p.add_argument("--window-mode", default="truncate", choices=["truncate", "sliding"])
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--disable-fp8", action="store_true", help="Evaluate FP8-trained milestones in BF16 (removes eval-time FP8 shift)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--output-json", required=True)
    p.add_argument("--cache-per-doc-dir", default=None,
                   help="Optional directory to save per-checkpoint per-doc NLL JSONs for matched-compute CIs.")
    args = p.parse_args()

    from transformers import AutoTokenizer

    ckpt_dir = Path(args.ckpt_dir)
    ckpts = sorted(ckpt_dir.glob("step_*.pt"), key=_parse_step)
    if not ckpts:
        raise FileNotFoundError(f"No step_*.pt files found under {ckpt_dir}")

    tok = AutoTokenizer.from_pretrained(args.tokenizer_id)
    cache_dir = Path(args.cache_per_doc_dir) if args.cache_per_doc_dir else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    val_sha = None

    print(f"=== Evaluating {len(ckpts)} checkpoints in {ckpt_dir} (mode={args.window_mode}, max_eval_steps={args.max_eval_steps}) ===", flush=True)
    for ckpt_path in ckpts:
        model, ckpt = load_model_from_ckpt(ckpt_path, args.device, use_fp8=(False if args.disable_fp8 else None))
        native_t = int(model.config.max_recurrent_steps)
        eval_t = 1 if native_t == 1 else max(native_t, args.max_eval_steps)

        res = evaluate_bpb(
            model,
            tok,
            args.validation_path,
            max_seq_len=args.max_seq_len,
            device=args.device,
            num_steps=eval_t,
            window_mode=args.window_mode,
            return_per_doc=True,
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        val_sha = res.validation_sha256
        step = int(ckpt.get("step", _parse_step(ckpt_path)))
        tokens_seen = int(ckpt.get("tokens_seen", 0))
        cum_flops = float(ckpt.get("cum_flops", 0.0))

        # Paired 448-doc bootstrap CI for refinement gap: BPB(T=1) - BPB(T=native_t)
        # Note paired_bootstrap_bpb_diff computes B - A, so passing A=T=native_t, B=T=1 gives T1 - T_native (positive = looping helps).
        delta_1_to_t = None
        delta_1_to_t_by_source = {}
        if native_t > 1 and res.per_doc:
            t_key = f"T={native_t}"
            delta_1_to_t = paired_bootstrap_bpb_diff(
                res.per_doc,
                res.per_doc,
                step_key_a=t_key,
                step_key_b="T=1",
                n_boot=args.n_boot,
            )
            sources = sorted({d["source"] for d in res.per_doc})
            for s in sources:
                ds = [d for d in res.per_doc if d["source"] == s]
                delta_1_to_t_by_source[s] = paired_bootstrap_bpb_diff(
                    ds, ds, step_key_a=t_key, step_key_b="T=1", n_boot=args.n_boot
                )

        delta_extrap = None
        if native_t > 1 and eval_t > native_t and res.per_doc:
            delta_extrap = paired_bootstrap_bpb_diff(
                res.per_doc,
                res.per_doc,
                step_key_a=f"T={eval_t}",
                step_key_b=f"T={native_t}",
                n_boot=args.n_boot,
            )

        entry = {
            "checkpoint": str(ckpt_path),
            "step": step,
            "tokens_seen": tokens_seen,
            "cum_flops": cum_flops,
            "native_max_steps": native_t,
            "eval_steps": eval_t,
            "overall_bpb": res.overall_bpb,
            "per_step_bpb": res.per_step_bpb,
            "per_source_bpb": res.per_source_bpb,
            "per_source_per_step_bpb": res.per_source_per_step_bpb,
            "exit_stats": res.exit_stats,
            "delta_t1_minus_tnative": delta_1_to_t,
            "delta_t1_minus_tnative_by_source": delta_1_to_t_by_source,
            "delta_tnative_minus_textrap": delta_extrap,
        }
        rows.append(entry)

        if cache_dir is not None and res.per_doc is not None:
            cache_payload = {
                "path": str(ckpt_path),
                "step": step,
                "tokens_seen": tokens_seen,
                "cum_flops": cum_flops,
                "validation_sha256": res.validation_sha256,
                "window_mode": args.window_mode,
                "overall_bpb": res.overall_bpb,
                "per_step_bpb": res.per_step_bpb,
                "per_source_bpb": res.per_source_bpb,
                "exit_stats": res.exit_stats,
                "per_doc": res.per_doc,
            }
            (cache_dir / f"step_{step:07d}_{args.window_mode}.json").write_text(
                json.dumps(cache_payload, indent=2) + "\n", encoding="utf-8"
            )

        d_str = ""
        if delta_1_to_t is not None:
            d_str = (
                f" | Δ(T1-T{native_t})={delta_1_to_t['diff_b_minus_a']:+.4f} "
                f"[{delta_1_to_t['ci95_lo']:+.4f}, {delta_1_to_t['ci95_hi']:+.4f}]"
            )
        e_str = ""
        if res.exit_stats:
            e_str = f" | exit={res.exit_stats['mean_exit_step']:.2f} H={res.exit_stats['exit_entropy']:.3f}"
        t8_str = f" | T8={res.per_step_bpb['T=8']:.4f}" if "T=8" in res.per_step_bpb else ""
        print(
            f"  step {step:6d} | T1={res.per_step_bpb.get('T=1', 0):.4f} "
            f"T{native_t}={res.per_step_bpb.get(f'T={native_t}', 0):.4f}{t8_str}{d_str}{e_str}",
            flush=True,
        )

    out = {
        "ckpt_dir": str(ckpt_dir),
        "validation_sha256": val_sha,
        "window_mode": args.window_mode,
        "max_eval_steps": args.max_eval_steps,
        "n_boot": args.n_boot,
        "checkpoints": rows,
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved dynamics report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
