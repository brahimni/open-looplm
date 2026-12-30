#!/usr/bin/env python
"""Evaluate HuggingFace open dense baselines (including intermediate checkpoints) on validation.jsonl.

Uses `src.eval.bpb_eval.evaluate_bpb` so Byte/NLL accounting is identical to our LoopLM
checkpoints and saves per-document NLLs for paired 448-doc bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval.bpb_eval import evaluate_bpb


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate HF CausalLM baseline on frozen validation.jsonl")
    p.add_argument("--model-id", required=True)
    p.add_argument("--revision", default="main")
    p.add_argument("--validation-path", required=True)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--window-mode", default="truncate", choices=["truncate", "sliding"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--output-json", required=True)
    args = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    tok = AutoTokenizer.from_pretrained(
        args.model_id,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
        local_files_only=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
        local_files_only=True,
        dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
    ).to(dev)
    model.eval()

    res = evaluate_bpb(
        model,
        tok,
        args.validation_path,
        max_seq_len=args.max_seq_len,
        device=dev,
        use_bf16=(dev.type == "cuda"),
        window_mode=args.window_mode,
        return_per_doc=True,
    )
    print(
        f"[{args.model_id}@{args.revision} | {args.window_mode}] "
        f"overall_bpb={res.overall_bpb:.4f} | B/tok={res.bytes_per_token:.4f} | "
        f"per_source={res.per_source_bpb}",
        flush=True,
    )
    out = {
        "model_id": args.model_id,
        "revision": args.revision,
        "validation_sha256": res.validation_sha256,
        "max_seq_len": args.max_seq_len,
        "window_mode": args.window_mode,
        "overall_bpb": res.overall_bpb,
        "overall_nll_nats": res.overall_nll_nats,
        "bytes_per_token": res.bytes_per_token,
        "total_utf8_bytes": res.total_utf8_bytes,
        "total_predicted_tokens": res.total_predicted_tokens,
        "per_source_bpb": res.per_source_bpb,
        "per_doc": res.per_doc,
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
