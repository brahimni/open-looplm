#!/usr/bin/env python
"""Compare two LoopLM checkpoints with paired 448-doc bootstrap 95% confidence intervals.

Evaluates each checkpoint on the exact same frozen `validation.jsonl`, records per-doc
UTF-8 bytes and NLL (for every loop step T=1..T_max), and computes paired document-level
bootstrap 95% CIs (ratio estimator: sum(nats) / (ln(2) * sum(bytes))) for:
  - Overall BPB difference (B - A)
  - Per-domain BPB differences across all 7 domains
  - Within-model loop refinement (T=1 - T=4) with 95% CI
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from open_looplm import LoopLM, load_checkpoint_model
from src.eval.bpb_eval import evaluate_bpb


def load_model_from_ckpt(ckpt_path: Path, device: str, *, use_fp8: bool | None = None) -> tuple[LoopLM, dict]:
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    return load_checkpoint_model(ckpt_path, device=dev, dtype=dtype, use_fp8=use_fp8)


def paired_bootstrap_bpb_diff(
    docs_a: list[dict],
    docs_b: list[dict],
    *,
    step_key_a: str | None = None,
    step_key_b: str | None = None,
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap CI for BPB(B) - BPB(A) over matched documents."""
    assert len(docs_a) == len(docs_b), "Document count mismatch"
    n = len(docs_a)
    bytes_arr = np.array([d["utf8_bytes"] for d in docs_a], dtype=np.float64)
    assert np.all(bytes_arr == np.array([d["utf8_bytes"] for d in docs_b], dtype=np.float64))

    na = np.array(
        [d["nats_by_step"][step_key_a] if step_key_a else d["nats"] for d in docs_a],
        dtype=np.float64,
    )
    nb = np.array(
        [d["nats_by_step"][step_key_b] if step_key_b else d["nats"] for d in docs_b],
        dtype=np.float64,
    )
    ln2 = math.log(2.0)
    bpb_a = float(na.sum() / (ln2 * bytes_arr.sum()))
    bpb_b = float(nb.sum() / (ln2 * bytes_arr.sum()))
    diff = bpb_b - bpb_a

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    denom = ln2 * bytes_arr[idx].sum(axis=1)
    boot_diffs = (nb[idx].sum(axis=1) - na[idx].sum(axis=1)) / denom
    lo, hi = np.quantile(boot_diffs, [0.025, 0.975])
    return {
        "bpb_a": round(bpb_a, 6),
        "bpb_b": round(bpb_b, 6),
        "diff_b_minus_a": round(diff, 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "se": round(float(boot_diffs.std(ddof=1)), 6),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Paired 448-doc bootstrap BPB comparison")
    p.add_argument("--ckpt-a", required=True, help="Baseline checkpoint (.pt) or cached per-doc .json")
    p.add_argument("--ckpt-b", default=None, help="Challenger checkpoint (.pt) or cached per-doc .json (omit to dump --ckpt-a per-doc JSON only)")
    p.add_argument("--tokenizer-id", required=True)
    p.add_argument("--validation-path", required=True)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--window-mode", default="truncate", choices=["truncate", "sliding"])
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--disable-fp8", action="store_true", help="Evaluate FP8-trained weights in BF16 (removes eval-time FP8 shift)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--output-json", default=None)
    args = p.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer_id)

    def _eval_or_load(path_str: str) -> dict:
        pth = Path(path_str)
        if pth.suffix == ".json":
            return json.loads(pth.read_text(encoding="utf-8"))
        model, ckpt = load_model_from_ckpt(pth, args.device, use_fp8=(False if args.disable_fp8 else None))
        res = evaluate_bpb(
            model,
            tok,
            args.validation_path,
            max_seq_len=args.max_seq_len,
            device=args.device,
            window_mode=args.window_mode,
            return_per_doc=True,
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            "path": str(pth),
            "step": ckpt.get("step"),
            "validation_sha256": res.validation_sha256,
            "overall_bpb": res.overall_bpb,
            "per_step_bpb": res.per_step_bpb,
            "per_source_bpb": res.per_source_bpb,
            "per_doc": res.per_doc,
        }

    ra = _eval_or_load(args.ckpt_a)
    if not args.ckpt_b:
        ra["window_mode"] = args.window_mode
        print(
            f"[per-doc dump | {args.window_mode}] {args.ckpt_a} -> "
            f"overall_bpb={ra['overall_bpb']:.4f} | steps={ra['per_step_bpb']}",
            flush=True,
        )
        if args.output_json:
            Path(args.output_json).write_text(json.dumps(ra, indent=2) + "\n", encoding="utf-8")
        return

    rb = _eval_or_load(args.ckpt_b)
    assert ra["validation_sha256"] == rb["validation_sha256"], "Validation SHA mismatch!"

    overall = paired_bootstrap_bpb_diff(ra["per_doc"], rb["per_doc"], n_boot=args.n_boot)
    sources = sorted({d["source"] for d in ra["per_doc"]})
    by_source = {}
    for s in sources:
        da = [d for d in ra["per_doc"] if d["source"] == s]
        db = [d for d in rb["per_doc"] if d["source"] == s]
        by_source[s] = paired_bootstrap_bpb_diff(da, db, n_boot=args.n_boot)

    out = {
        "a": args.ckpt_a,
        "b": args.ckpt_b,
        "validation_sha256": ra["validation_sha256"],
        "window_mode": args.window_mode,
        "n_boot": args.n_boot,
        "overall": overall,
        "by_source": by_source,
    }
    print(f"\n=== Paired Bootstrap Comparison (B - A, n={len(ra['per_doc'])} docs, {args.n_boot} resamples) ===")
    print(
        f"OVERALL : A={overall['bpb_a']:.4f} | B={overall['bpb_b']:.4f} | "
        f"diff={overall['diff_b_minus_a']:+.4f}  95% CI [{overall['ci95_lo']:+.4f}, {overall['ci95_hi']:+.4f}]"
    )
    for s, v in by_source.items():
        print(
            f"  {s:14s}: A={v['bpb_a']:.4f} | B={v['bpb_b']:.4f} | "
            f"diff={v['diff_b_minus_a']:+.4f}  95% CI [{v['ci95_lo']:+.4f}, {v['ci95_hi']:+.4f}]"
        )
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
