#!/usr/bin/env python
"""Evaluate HuggingFace ByteDance/Ouro-1.4B (T=1..4) on our frozen validation.jsonl.

Computes exact tokenizer-independent Bits-Per-Byte (overall, per-domain, and per-doc
for paired bootstrap CIs) across recurrent depths T=1..4 using our exact `bpb_eval`
UTF-8 byte accounting so Ouro-1.4B is compared apples-to-apples against our LoopLM models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@torch.no_grad()
def evaluate_ouro_bpb(
    model_id: str,
    validation_path: Path,
    *,
    max_seq_len: int = 2048,
    window_mode: str = "truncate",
    steps: tuple[int, ...] = (1, 2, 3, 4),
    device: str = "cuda",
    local_files_only: bool = True,
) -> dict:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    raw_bytes = validation_path.read_bytes()
    val_sha = hashlib.sha256(raw_bytes).hexdigest()
    docs = [json.loads(line) for line in raw_bytes.decode("utf-8").split("\n") if line.strip()]

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, local_files_only=local_files_only)
    bos_id = tok.bos_token_id if tok.bos_token_id is not None else (tok.eos_token_id or 0)
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")

    # Pre-tokenize once so every T uses identical byte/token windows.
    prepared: list[tuple[str, str, int, list[tuple[list[int], list[int]]]]] = []
    for doc_idx, doc in enumerate(docs):
        text = doc["text"]
        src = doc.get("source", "unknown")
        ids = tok.encode(text, add_special_tokens=False)
        if not ids:
            continue
        seq = [int(bos_id)] + ids
        if window_mode == "truncate" and len(seq) > max_seq_len + 1:
            seq = seq[: max_seq_len + 1]
            scored_text = tok.decode(seq[1:], skip_special_tokens=False)
            doc_bytes = max(1, len(scored_text.encode("utf-8")))
            windows = [(seq[:-1], seq[1:])]
        elif window_mode == "sliding" and len(seq) > max_seq_len + 1:
            doc_bytes = len(text.encode("utf-8"))
            windows = []
            for start in range(0, len(seq) - 1, max_seq_len):
                end = min(len(seq), start + max_seq_len + 1)
                if end - start >= 2:
                    windows.append((seq[start : end - 1], seq[start + 1 : end]))
        else:
            doc_bytes = len(text.encode("utf-8"))
            windows = [(seq[:-1], seq[1:])]
        prepared.append((doc.get("id", f"{src}:{doc_idx:04d}"), src, doc_bytes, windows))

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True, local_files_only=local_files_only)
    # Disable early exit during fixed-T depth sweeps so every token executes exactly T steps.
    if hasattr(cfg, "early_exit_threshold"):
        cfg.early_exit_threshold = 1.0
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        config=cfg,
        trust_remote_code=True,
        local_files_only=local_files_only,
        torch_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
    ).to(dev)
    model.eval()

    max_t = max(steps)
    if hasattr(model.config, "total_ut_steps"):
        model.config.total_ut_steps = int(max_t)
    if hasattr(model, "model") and hasattr(model.model, "total_ut_steps"):
        model.model.total_ut_steps = int(max_t)

    ln2 = math.log(2.0)
    total_bytes = 0
    total_tokens = 0
    step_total_nats: dict[int, float] = {t: 0.0 for t in steps}
    step_src_nats: dict[int, dict[str, float]] = {t: {} for t in steps}
    src_bytes: dict[str, int] = {}
    per_doc_by_t: dict[int, list[dict]] = {t: [] for t in steps}

    for doc_id, src, doc_bytes, windows in prepared:
        doc_nats_t = {t: 0.0 for t in steps}
        doc_toks = 0
        for x_ids, y_ids in windows:
            x = torch.tensor([x_ids], dtype=torch.long, device=dev)
            y = torch.tensor([y_ids], dtype=torch.long, device=dev)
            doc_toks += y.numel()
            _, hidden_states_list, _ = model.model(input_ids=x, use_cache=False)
            for t in steps:
                lg = model.lm_head(hidden_states_list[t - 1])
                doc_nats_t[t] += float(
                    F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), y.reshape(-1), reduction="sum").item()
                )
        total_bytes += doc_bytes
        total_tokens += doc_toks
        src_bytes[src] = src_bytes.get(src, 0) + doc_bytes
        for t in steps:
            step_total_nats[t] += doc_nats_t[t]
            step_src_nats[t][src] = step_src_nats[t].get(src, 0.0) + doc_nats_t[t]
            per_doc_by_t[t].append(
                {
                    "id": doc_id,
                    "source": src,
                    "utf8_bytes": doc_bytes,
                    "tokens": doc_toks,
                    "nats": doc_nats_t[t],
                }
            )

    results_by_t: dict[str, dict] = {}
    for t in steps:
        bpb = step_total_nats[t] / (ln2 * max(1, total_bytes))
        per_src = {s: round(step_src_nats[t][s] / (ln2 * max(1, src_bytes[s])), 6) for s in sorted(src_bytes)}
        print(
            f"[Ouro-1.4B T={t} | {window_mode}] overall_bpb={bpb:.4f} | "
            f"B/tok={total_bytes/max(1,total_tokens):.4f} | per_source={per_src}",
            flush=True,
        )
        results_by_t[f"T={t}"] = {
            "overall_bpb": round(bpb, 6),
            "overall_nll_nats": round(step_total_nats[t] / max(1, total_tokens), 6),
            "bytes_per_token": round(total_bytes / max(1, total_tokens), 4),
            "total_utf8_bytes": total_bytes,
            "total_predicted_tokens": total_tokens,
            "per_source_bpb": per_src,
            "per_doc": per_doc_by_t[t],
        }

    return {
        "model_id": model_id,
        "validation_sha256": val_sha,
        "max_seq_len": max_seq_len,
        "window_mode": window_mode,
        "results_by_t": results_by_t,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate ByteDance/Ouro-1.4B BPB on frozen validation.jsonl")
    p.add_argument("--model-id", default="ByteDance/Ouro-1.4B")
    p.add_argument("--validation-path", required=True)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--window-mode", default="truncate", choices=["truncate", "sliding"])
    p.add_argument("--steps", default="1,2,3,4")
    p.add_argument("--device", default="cuda")
    p.add_argument("--output-json", default=None)
    args = p.parse_args()

    steps = tuple(int(x.strip()) for x in args.steps.split(",") if x.strip())
    res = evaluate_ouro_bpb(
        args.model_id,
        Path(args.validation_path),
        max_seq_len=args.max_seq_len,
        window_mode=args.window_mode,
        steps=steps,
        device=args.device,
    )
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
