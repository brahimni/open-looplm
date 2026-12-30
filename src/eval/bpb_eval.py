"""Exact tokenizer-independent held-out Bits-Per-Byte (BPB) evaluator.

Evaluates a LoopLM (or HuggingFace CausalLM such as ByteDance/Ouro-1.4B) on the
frozen multi-domain `validation.jsonl`, verifying `validation_sha256` and computing:
  - Total NLL (nats) / Total UTF-8 bytes -> exact BPB = total_nats / (ln(2) * total_bytes).
  - Overall BPB and per-domain BPB (`atlantic_cc`, `fineweb_edu`, `finepdfs_edu`,
    `dclm_web`, `math`, `code`, `cosmopedia`).
  - Per-recurrent-step BPB across t = 1..T for LoopLM models so we directly measure
    latent-reasoning gain per extra loop step!
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F


@dataclass
class BPBResult:
    validation_sha256: str
    total_docs: int
    total_utf8_bytes: int
    total_predicted_tokens: int
    bytes_per_token: float
    overall_nll_nats: float
    overall_bpb: float
    per_step_bpb: dict[str, float]
    per_source_bpb: dict[str, float]
    per_doc: list[dict] | None = None
    per_source_per_step_bpb: dict[str, dict[str, float]] | None = None
    exit_stats: dict | None = None


@torch.no_grad()
def evaluate_bpb(
    model,
    tokenizer,
    validation_path: str | Path,
    max_seq_len: int = 2048,
    device: str | torch.device = "cuda",
    num_steps: int | None = None,
    use_bf16: bool = True,
    window_mode: str = "truncate",
    return_per_doc: bool = False,
) -> BPBResult:
    """Compute exact held-out BPB (overall, per-source, and per-loop-step) on `validation.jsonl`.

    `window_mode`:
      - "truncate": scores first `max_seq_len` tokens with exact UTF-8 byte count of the scored prefix.
      - "sliding": scores the entire document in contiguous non-overlapping `max_seq_len` windows.
    """
    val_path = Path(validation_path)
    raw_bytes = val_path.read_bytes()
    val_sha = hashlib.sha256(raw_bytes).hexdigest()
    docs = [json.loads(line) for line in raw_bytes.decode("utf-8").split("\n") if line.strip()]

    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    was_training = bool(getattr(model, "training", False))
    model.eval()
    bos_id = tokenizer.bos_token_id
    if bos_id is None:
        bos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    total_nats = 0.0
    total_bytes = 0
    total_tokens = 0
    step_nats: dict[int, float] = {}
    src_nats: dict[str, float] = {}
    src_step_nats: dict[str, dict[int, float]] = {}
    src_bytes: dict[str, int] = {}
    per_doc_rows: list[dict] = []
    # Exit-distribution accumulators over the model's native T_max steps (when exit_lambdas present).
    native_t = int(getattr(getattr(model, "config", None), "max_recurrent_steps", 0) or 0)
    exit_prob_sum: torch.Tensor | None = None
    exit_ent_sum = 0.0
    exit_tok_count = 0
    src_exit_prob_sum: dict[str, torch.Tensor] = {}
    src_exit_ent_sum: dict[str, float] = {}
    src_exit_tok_count: dict[str, int] = {}

    amp_enabled = use_bf16 and dev.type == "cuda"

    try:
        for doc_idx, doc in enumerate(docs):
            text = doc["text"]
            source = doc.get("source", "unknown")
            ids = tokenizer.encode(text, add_special_tokens=False)
            if not ids:
                continue
            seq = [int(bos_id)] + ids
            if window_mode == "truncate" and len(seq) > max_seq_len + 1:
                seq = seq[: max_seq_len + 1]
                scored_text = tokenizer.decode(seq[1:], skip_special_tokens=False)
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

            doc_step_nats: dict[int, float] = {}
            doc_nats = 0.0
            doc_toks = 0
            for x_ids, y_ids in windows:
                x = torch.tensor([x_ids], dtype=torch.long, device=dev)
                y = torch.tensor([y_ids], dtype=torch.long, device=dev)
                doc_toks += y.numel()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    if hasattr(model, "config") and hasattr(model.config, "max_recurrent_steps"):
                        out = model(x, num_steps=num_steps, compute_logits=True)
                        all_logits = out.logits
                        w_nats = 0.0
                        ref_step = min(len(all_logits), native_t) if native_t > 0 else len(all_logits)
                        for t_idx, lg in enumerate(all_logits, start=1):
                            nt = float(
                                F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), y.reshape(-1), reduction="sum").item()
                            )
                            doc_step_nats[t_idx] = doc_step_nats.get(t_idx, 0.0) + nt
                            if t_idx == ref_step:
                                w_nats = nt
                        lams = getattr(out, "exit_lambdas", None)
                        if lams and native_t > 0 and len(lams) >= native_t:
                            # Compute exact survival-based exit distribution p_phi(t | x) over t = 1..native_t.
                            t_use = native_t
                            lam_t = torch.stack([l.float().reshape(-1) for l in lams[:t_use]], dim=-1)  # [N, T]
                            probs = torch.empty_like(lam_t)
                            surv = torch.ones(lam_t.shape[0], device=lam_t.device, dtype=torch.float32)
                            for k in range(t_use - 1):
                                probs[:, k] = lam_t[:, k] * surv
                                surv = surv * (1.0 - lam_t[:, k])
                            probs[:, t_use - 1] = surv
                            p_sum = probs.sum(dim=0).cpu()
                            ent = float((-(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)).sum().item())
                            n_tok_w = int(lam_t.shape[0])
                            exit_prob_sum = p_sum if exit_prob_sum is None else (exit_prob_sum + p_sum)
                            exit_ent_sum += ent
                            exit_tok_count += n_tok_w
                            if source not in src_exit_prob_sum:
                                src_exit_prob_sum[source] = p_sum.clone()
                                src_exit_ent_sum[source] = ent
                                src_exit_tok_count[source] = n_tok_w
                            else:
                                src_exit_prob_sum[source] += p_sum
                                src_exit_ent_sum[source] += ent
                                src_exit_tok_count[source] += n_tok_w
                    else:
                        out = model(x)
                        final_lg = out.logits
                        w_nats = float(
                            F.cross_entropy(final_lg.float().reshape(-1, final_lg.size(-1)), y.reshape(-1), reduction="sum").item()
                        )
                        doc_step_nats[1] = doc_step_nats.get(1, 0.0) + w_nats
                doc_nats += w_nats

            for t_idx, nt in doc_step_nats.items():
                step_nats[t_idx] = step_nats.get(t_idx, 0.0) + nt
                dmap = src_step_nats.setdefault(source, {})
                dmap[t_idx] = dmap.get(t_idx, 0.0) + nt
            total_nats += doc_nats
            total_bytes += doc_bytes
            total_tokens += doc_toks
            src_nats[source] = src_nats.get(source, 0.0) + doc_nats
            src_bytes[source] = src_bytes.get(source, 0) + doc_bytes
            if return_per_doc:
                per_doc_rows.append(
                    {
                        "id": doc.get("id", f"{source}:{doc_idx:04d}"),
                        "source": source,
                        "utf8_bytes": doc_bytes,
                        "tokens": doc_toks,
                        "nats": doc_nats,
                        "nats_by_step": {f"T={t}": v for t, v in sorted(doc_step_nats.items())},
                    }
                )
    finally:
        if was_training:
            model.train()

    ln2 = math.log(2.0)
    overall_bpb = total_nats / (ln2 * max(1, total_bytes))
    overall_nll = total_nats / max(1, total_tokens)
    per_step = {
        f"T={t}": round(n / (ln2 * max(1, total_bytes)), 6)
        for t, n in sorted(step_nats.items())
    }
    per_source = {
        s: round(src_nats[s] / (ln2 * max(1, src_bytes[s])), 6)
        for s in sorted(src_nats)
    }
    per_source_per_step = {
        s: {
            f"T={t}": round(n / (ln2 * max(1, src_bytes[s])), 6)
            for t, n in sorted(dmap.items())
        }
        for s, dmap in sorted(src_step_nats.items())
    }
    exit_stats: dict | None = None
    if exit_prob_sum is not None and exit_tok_count > 0:
        t_steps = torch.arange(1, exit_prob_sum.numel() + 1, dtype=torch.float32)
        p_mean = exit_prob_sum / float(exit_tok_count)
        by_src_exit = {}
        for s in sorted(src_exit_prob_sum):
            cnt = max(1, src_exit_tok_count[s])
            ps = src_exit_prob_sum[s] / float(cnt)
            by_src_exit[s] = {
                "mean_exit_step": round(float((ps * t_steps).sum().item()), 5),
                "exit_entropy": round(src_exit_ent_sum[s] / float(cnt), 5),
                "exit_probs": {f"T={i+1}": round(float(ps[i].item()), 5) for i in range(ps.numel())},
            }
        exit_stats = {
            "native_max_steps": int(exit_prob_sum.numel()),
            "mean_exit_step": round(float((p_mean * t_steps).sum().item()), 5),
            "exit_entropy": round(exit_ent_sum / float(exit_tok_count), 5),
            "exit_probs": {f"T={i+1}": round(float(p_mean[i].item()), 5) for i in range(p_mean.numel())},
            "per_source": by_src_exit,
        }

    return BPBResult(
        validation_sha256=val_sha,
        total_docs=len(docs),
        total_utf8_bytes=total_bytes,
        total_predicted_tokens=total_tokens,
        bytes_per_token=round(total_bytes / max(1, total_tokens), 4),
        overall_nll_nats=round(overall_nll, 6),
        overall_bpb=round(overall_bpb, 6),
        per_step_bpb=per_step,
        per_source_bpb=per_source,
        per_doc=per_doc_rows if return_per_doc else None,
        per_source_per_step_bpb=per_source_per_step,
        exit_stats=exit_stats,
    )
