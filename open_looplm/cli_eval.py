"""Clean standalone evaluation CLI for `open_looplm` (frozen BPB + optional lm-eval)."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from src.eval.bpb_eval import evaluate_bpb

from .checkpoint import load_checkpoint_model


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate an open_looplm (or legacy) checkpoint")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--tokenizer-dir", type=str, required=True)
    p.add_argument("--val-jsonl", type=str, default=None, help="Run frozen validation.jsonl BPB eval")
    p.add_argument("--window-mode", choices=("truncate", "sliding"), default="truncate")
    p.add_argument("--num-steps", type=int, default=None)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--tasks", type=str, default="", help="Optional comma-separated lm-eval tasks")
    p.add_argument("--q-exit", type=float, default=None)
    p.add_argument("--kv-cache-mode", choices=("full", "last_step"), default="full")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--output-json", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    model, ckpt = load_checkpoint_model(args.checkpoint, device=dev, dtype=dtype, use_fp8=False)
    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)

    out: dict = {
        "checkpoint": str(args.checkpoint),
        "step": int(ckpt.get("step", -1)),
        "tokens_seen": int(ckpt.get("tokens_seen", 0)),
        "cum_flops": float(ckpt.get("cum_flops", 0.0)),
    }

    if args.val_jsonl:
        res = evaluate_bpb(
            model,
            tok,
            args.val_jsonl,
            max_seq_len=args.max_seq_len,
            device=dev,
            num_steps=args.num_steps,
            use_bf16=(dev.type == "cuda"),
            window_mode=args.window_mode,
            return_per_doc=True,
        )
        out["bpb"] = dataclasses.asdict(res)
        print(
            f"[BPB | {args.window_mode}] overall={res.overall_bpb:.6f} steps={res.per_step_bpb}",
            flush=True,
        )

    if args.tasks.strip():
        import lm_eval
        from .lm_eval import OpenLoopLMEval

        wrapper = OpenLoopLMEval(
            model,
            tok,
            num_steps=args.num_steps,
            q_exit_threshold=args.q_exit,
            kv_cache_mode=args.kv_cache_mode,
            max_length=args.max_seq_len,
            device=dev,
            dtype=dtype,
        )
        task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]
        lm_res = lm_eval.simple_evaluate(model=wrapper, tasks=task_list, limit=args.limit)
        out["lm_eval"] = lm_res.get("results", {})
        print(json.dumps(out["lm_eval"], indent=2), flush=True)

    if args.output_json:
        p_out = Path(args.output_json)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        p_out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
