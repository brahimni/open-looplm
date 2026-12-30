#!/usr/bin/env python
"""Analyze real-data head-to-head parity gate runs (validation BPB vs wall-clock time)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_run(run_dir: Path) -> dict:
    mpath = run_dir / "metrics.jsonl"
    train_recs, val_recs = [], []
    for line in mpath.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("type") == "val_bpb":
            val_recs.append(r)
        else:
            train_recs.append(r)
    return {"name": run_dir.name, "train": train_recs, "val": val_recs}


def time_to_bpb(val_recs: list[dict], target: float) -> float | None:
    """Linearly interpolate wall-clock seconds to first reach `target` val BPB."""
    prev = None
    for r in val_recs:
        b = r["val_bpb"]
        t = r["elapsed_s"]
        if b <= target:
            if prev is None:
                return float(t)
            b0, t0 = prev["val_bpb"], prev["elapsed_s"]
            if b0 == b:
                return float(t)
            frac = (b0 - target) / (b0 - b)
            return float(t0 + frac * (t - t0))
        prev = r
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", required=True, help="Parent directory containing arm subdirs")
    p.add_argument("--baseline", default="arm1_pristine_sandwich_adamw")
    args = p.parse_args()

    root = Path(args.runs_dir)
    runs = [
        load_run(d)
        for d in sorted(root.iterdir())
        if not d.name.startswith("_") and (d / "metrics.jsonl").is_file()
    ]
    if not runs:
        raise FileNotFoundError(f"No metrics.jsonl runs found under {root}")

    base = next((r for r in runs if r["name"] == args.baseline), runs[0])
    target_bpb = base["val"][-1]["val_bpb"] if base["val"] else None
    base_time = base["val"][-1]["elapsed_s"] if base["val"] else None

    print(f"| Arm | Val Step | Final Val BPB | Δ BPB vs Base | T=1→T=4 BPB | Mean tok/s | Wall Time to Base BPB ({target_bpb:.4f}) | True Speedup |")
    print("|---|---:|---:|---:|---|---:|---:|---:|")
    for r in runs:
        if not r["val"]:
            continue
        last_v = r["val"][-1]
        vstep = last_v["step"]
        bpb = last_v["val_bpb"]
        delta = bpb - target_bpb if target_bpb is not None else 0.0
        steps = last_v.get("val_per_step_bpb", {})
        t14 = f"{steps.get('T=1', float('nan')):.4f}→{steps.get('T=4', bpb):.4f}"
        toks_s = (
            sum(x["tok_s"] for x in r["train"]) / max(1, len(r["train"]))
            if r["train"]
            else 0.0
        )
        t_hit = time_to_bpb(r["val"], target_bpb) if target_bpb is not None else None
        t_str = f"{t_hit/60:.1f}m" if t_hit is not None else f">{last_v['elapsed_s']/60:.1f}m (missed)"
        spd = f"{base_time / t_hit:.2f}×" if (t_hit and base_time) else "—"
        print(f"| `{r['name']}` | `{vstep}` | `{bpb:.4f}` | `{delta:+.4f}` | `{t14}` | `{toks_s:,.0f}` | `{t_str}` | **{spd}** |")


if __name__ == "__main__":
    main()
