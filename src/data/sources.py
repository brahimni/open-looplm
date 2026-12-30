"""Pinned Marin + high-signal pretraining corpus registry for LoopLM.

All repositories are ungated HuggingFace Parquet datasets verified live, with
pinned commit SHAs for full open-source reproducibility.

Disk-budget architecture (~50B-100B clean token pool):
  - Token shards are stored per domain in `data/tokens/<domain>/shard_XXXX.npy`
    (uint16, 100M tokens = 200 MB per shard).
  - 60B clean tokens = ~120 GB; 80B = ~160 GB; 100B = ~200 GB on disk.
  - Raw Parquet shards are downloaded in small rolling batches, cleaned/filtered/
    tokenized, and immediately deleted from temporary staging.
  - Optional local read-only Parquet shards under `$RAW_CORPUS_ROOT`
    (when set and present) are read read-only first and NEVER modified or deleted.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CorpusSource:
    name: str
    role: str  # "web" | "edu" | "pdf" | "math" | "code" | "textbook"
    hf_repo: str
    revision: str
    shard_prefix: str
    text_field: str = "text"
    pool_share: float = 0.10
    exclude_substrings: tuple[str, ...] = ("contaminated",)
    local_readonly_dirs: tuple[str, ...] = ()
    metadata_filters: dict[str, Any] = field(default_factory=dict)
    description: str = ""

    def passes_metadata_filter(self, row: dict[str, Any]) -> bool:
        """Apply fast source-native quality/language/decon metadata checks."""
        mf = self.metadata_filters
        if not mf:
            return True

        if "require_empty_list" in mf:
            for col in mf["require_empty_list"]:
                val = row.get(col)
                if val is not None and len(val) > 0:
                    return False

        if "min_float" in mf:
            for col, thresh in mf["min_float"].items():
                val = row.get(col)
                if val is not None and float(val) < thresh:
                    return False

        if "min_int" in mf:
            for col, thresh in mf["min_int"].items():
                val = row.get(col)
                if val is not None and int(val) < thresh:
                    return False

        if "equals" in mf:
            for col, expected in mf["equals"].items():
                val = row.get(col)
                if val is not None and val != expected:
                    return False

        return True

    def local_parquet_files(self) -> list[Path]:
        """Return any read-only local Parquet files available without downloading.

        Relative entries in `local_readonly_dirs` are resolved beneath the
        `$RAW_CORPUS_ROOT` environment variable when set.
        """
        raw_root_env = os.environ.get("RAW_CORPUS_ROOT", "").strip()
        raw_root = Path(raw_root_env) if raw_root_env else None
        out: list[Path] = []
        for d in self.local_readonly_dirs:
            p = Path(d)
            if not p.is_absolute():
                if raw_root is None:
                    continue
                p = raw_root / p
            if p.is_dir():
                out.extend(sorted(p.glob("*.parquet")))
        return out


# Default 7-domain Marin + clean corpus pool (shares sum to 1.00).
# At 60B target pool: ~15B Atlantic-CC, 13.2B FineWeb-Edu, 9B FinePDFs-Edu,
# 6B DCLM, 7.2B Math, 6B Code, 3.6B Cosmopedia -> ~120 GB uint16 shards on disk.
# At 80B target pool: ~160 GB uint16 shards on disk.
CORPUS_SOURCES: tuple[CorpusSource, ...] = (
    CorpusSource(
        name="atlantic_cc",
        role="web",
        hf_repo="commoncrawl/atlantic-cc-v1.0",
        revision="c8f07446b3",
        shard_prefix="data-parquet/crawl=CC-MAIN-2024",
        text_field="text",
        pool_share=0.25,
        exclude_substrings=("contaminated",),
        metadata_filters={
            "require_empty_list": ("decon_matches",),
            "min_float": {"pooled_prob": 0.50},
        },
        description="Marin Dec 2026 Atlantic-CC v1.0 high-signal Common Crawl web corpus (non-contaminated shards).",
    ),
    CorpusSource(
        name="fineweb_edu",
        role="edu",
        hf_repo="HuggingFaceFW/fineweb-edu",
        revision="87f09149ef",
        shard_prefix="sample/100BT/",
        text_field="text",
        pool_share=0.22,
        local_readonly_dirs=("fineweb-edu",),
        metadata_filters={
            "min_int": {"int_score": 3},
            "min_float": {"language_score": 0.80},
        },
        description="FineWeb-Edu 100BT sample (educational score >= 3).",
    ),
    CorpusSource(
        name="finepdfs_edu",
        role="pdf",
        hf_repo="HuggingFaceFW/finepdfs-edu",
        revision="9cfabe2127",
        shard_prefix="data/eng_Latn/train/",
        text_field="text",
        pool_share=0.15,
        metadata_filters={
            "equals": {"full_doc_lid": "eng_Latn"},
            "min_float": {"full_doc_lid_score": 0.80},
        },
        description="FinePDFs-Edu English educational PDFs, textbooks, and technical papers.",
    ),
    CorpusSource(
        name="dclm_web",
        role="web",
        hf_repo="mlfoundations/dclm-baseline-1.0-parquet",
        revision="817d675276",
        shard_prefix="filtered/",
        text_field="text",
        pool_share=0.10,
        metadata_filters={
            "equals": {"language": "en"},
            "min_float": {"language_score": 0.80},
        },
        description="DCLM-Baseline 1.0 quality-filtered general web prose.",
    ),
    CorpusSource(
        name="math",
        role="math",
        hf_repo="HuggingFaceTB/finemath",
        revision="e92b25a616",
        shard_prefix="finemath-4plus/",
        text_field="text",
        pool_share=0.12,
        local_readonly_dirs=(
            "finemath",
            "open-web-math",
        ),
        metadata_filters={
            "min_int": {"int_score": 4},
        },
        description="FineMath-4+ (plus read-only OpenWebMath/FineMath local shards).",
    ),
    CorpusSource(
        name="code",
        role="code",
        hf_repo="OpenCoder-LLM/opc-fineweb-code-corpus",
        revision="9e8e48e666",
        shard_prefix="data/",
        text_field="text",
        pool_share=0.10,
        local_readonly_dirs=("code-python",),
        description="OpenCoder FineWeb-Code corpus + read-only Python code shards.",
    ),
    CorpusSource(
        name="cosmopedia",
        role="textbook",
        hf_repo="HuggingFaceTB/smollm-corpus",
        revision="3ba9d60577",
        shard_prefix="cosmopedia-v2/",
        text_field="text",
        pool_share=0.06,
        local_readonly_dirs=("cosmopedia",),
        description="Cosmopedia-v2 synthetic textbooks and explanations (also upweighted in Stage-2 annealing).",
    ),
)

SOURCE_BY_NAME: dict[str, CorpusSource] = {s.name: s for s in CORPUS_SOURCES}

# Priority order for cross-domain deduplication: highest-signal specialized domains first
# so dedup retains the cleanest copy (e.g., Math/Code/PDF/Textbook/Edu before general Web).
DEDUP_PRIORITY_ORDER: tuple[str, ...] = (
    "math",
    "code",
    "finepdfs_edu",
    "cosmopedia",
    "fineweb_edu",
    "atlantic_cc",
    "dclm_web",
)


def get_source(name: str) -> CorpusSource:
    if name not in SOURCE_BY_NAME:
        raise KeyError(f"Unknown source {name!r}. Available: {sorted(SOURCE_BY_NAME)}")
    return SOURCE_BY_NAME[name]


def list_remote_shards(source: CorpusSource) -> list[str]:
    """List pinned remote Parquet shard paths for `source` from HuggingFace Hub."""
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.dataset_info(source.hf_repo, revision=source.revision, files_metadata=False)
    shards: list[str] = []
    for sib in info.siblings or []:
        rfn = sib.rfilename
        if not rfn.startswith(source.shard_prefix) or not rfn.endswith(".parquet"):
            continue
        if any(bad in rfn for bad in source.exclude_substrings):
            continue
        shards.append(rfn)
    return sorted(shards)
