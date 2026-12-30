#!/usr/bin/env python
"""Freeze an immutable JSON shard manifest from `data/corpus_v1/tokens/`.

Passing `--shard-manifest <path>` to `python -m open_looplm.cli_train` guarantees that every arm
in a comparison (multi-seed noise floor, LR sweep, norm/optimizer ablation, mix
screen) trains on the exact same shard snapshot and order even if additional
shards are ingested later.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path


def freeze_manifest(tokens_root: Path, output_path: Path) -> dict:
    domains: dict[str, list[str]] = {}
    tokens_by_domain: dict[str, int] = {}

    for sub in sorted(tokens_root.iterdir()):
        if not sub.is_dir():
            continue
        shards = sorted(glob.glob(str(sub / "*.npy")))
        if not shards:
            continue
        rel = [str(Path(p).relative_to(tokens_root)) for p in shards]
        domains[sub.name] = rel
        toks = sum(max(0, Path(p).stat().st_size - 128) // 2 for p in shards)
        tokens_by_domain[sub.name] = toks

    canonical = json.dumps(domains, sort_keys=True).encode("utf-8")
    manifest = {
        "tokens_root": str(tokens_root.resolve()),
        "manifest_sha256": hashlib.sha256(canonical).hexdigest(),
        "total_tokens": sum(tokens_by_domain.values()),
        "tokens_by_domain": tokens_by_domain,
        "shard_counts": {k: len(v) for k, v in domains.items()},
        "domains": domains,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Freeze immutable per-domain shard manifest")
    p.add_argument("--tokens-root", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    m = freeze_manifest(Path(args.tokens_root), Path(args.output))
    print(
        f"Froze manifest sha256={m['manifest_sha256'][:16]} | "
        f"total={m['total_tokens']/1e9:.2f}B tokens | shards={m['shard_counts']} -> {args.output}"
    )


if __name__ == "__main__":
    main()
