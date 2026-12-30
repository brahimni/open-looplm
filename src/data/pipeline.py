"""Disk-safe rolling data preparation pipeline for LoopLM.

Orchestrates the full Step 2 workflow within a tight disk budget:
  1. `build-decon`: builds & saves the 13-gram + short-question benchmark index.
  2. `reserve-val`: samples & freezes a stratified multi-domain held-out validation
     set (`validation.jsonl`, exact `validation_sha256` + UTF-8 byte totals) BEFORE
     any training shards or tokenizer samples are produced.
  3. `export-tokenizer-sample`: streams a balanced, quality-filtered, decontaminated,
     misalignment-filtered text sample (~2-4 GB) across domains to train our clean
     49,152-vocab BPE tokenizer (never touching validation docs).
  4. `ingest`: rolling batch pipeline per domain:
       - reads local read-only Parquet shards first (NEVER modifies or deletes them),
       - then downloads small rolling batches from HuggingFace into `output/.staging/`,
       - applies metadata filter -> exact + MinHash LSH dedup -> Round-3 quality filter
         -> 13-gram benchmark + held-out validation near-copy decon -> Anthropic ~3%
         misalignment filter -> fast BPE tokenization -> atomic uint16 `.npy` shards
         (100M tokens = 200 MB per shard),
       - immediately deletes downloaded staging Parquet files after each shard batch!
       - persists full manifest, filter drop telemetry, and resume state.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pyarrow.parquet as pq

from .decon import HeldOutNearCopyGuard, NgramIndex, batch_ngram_hashes, collect_benchmark_texts
from .dedup import StreamingDeduplicator, _band_keys_from_shingles, exact_digest, make_hash_params
from .misalignment_filter import MisalignmentAuditStats, MisalignmentFilter
from .quality import quality_reason
from .sources import (
    CORPUS_SOURCES,
    DEDUP_PRIORITY_ORDER,
    CorpusSource,
    get_source,
    list_remote_shards,
)

VALIDATION_FILENAME = "validation.jsonl"
DECON_FILENAME = "decon_index.npz"
DEFAULT_SHARD_TOKENS = 100_000_000  # 100M uint16 tokens = 200 MB per shard


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_shard_to_staging(source: CorpusSource, remote_relpath: str, staging_dir: Path) -> Path:
    """Download one remote Parquet shard cleanly into `staging_dir` (caller deletes after use)."""
    from huggingface_hub import hf_hub_download

    staging_dir.mkdir(parents=True, exist_ok=True)
    local_target = staging_dir / Path(remote_relpath).name
    downloaded = hf_hub_download(
        repo_id=source.hf_repo,
        repo_type="dataset",
        revision=source.revision,
        filename=remote_relpath,
        local_dir=str(staging_dir / "_dl"),
    )
    src_path = Path(downloaded)
    if src_path.resolve() != local_target.resolve():
        shutil.copyfile(src_path, local_target)
        # Clean staging copy inside _dl immediately so we don't store 2x.
        try:
            src_path.unlink()
        except OSError:
            pass
    return local_target


def _iter_parquet_filtered_texts(
    parquet_path: Path,
    source: CorpusSource,
    batch_size: int = 2048,
    max_rows: int | None = None,
) -> Iterator[list[str]]:
    """Read Parquet in bounded batches applying source-native metadata filters."""
    pf = pq.ParquetFile(parquet_path)
    schema_cols = set(pf.schema_arrow.names)
    text_col = source.text_field
    if text_col not in schema_cols:
        for alt in ("text", "code", "content"):
            if alt in schema_cols:
                text_col = alt
                break
        else:
            raise KeyError(
                f"{parquet_path}: missing text column {source.text_field!r} in {sorted(schema_cols)}"
            )

    needed_cols = [text_col]
    mf = source.metadata_filters
    for group in ("require_empty_list",):
        for c in mf.get(group, ()):
            if c in schema_cols and c not in needed_cols:
                needed_cols.append(c)
    for group in ("min_float", "min_int", "equals"):
        for c in mf.get(group, {}):
            if c in schema_cols and c not in needed_cols:
                needed_cols.append(c)

    seen = 0
    for batch in pf.iter_batches(batch_size=batch_size, columns=needed_cols):
        cols = {name: batch.column(i).to_pylist() for i, name in enumerate(needed_cols)}
        n = batch.num_rows
        texts: list[str] = []
        for i in range(n):
            if max_rows is not None and seen >= max_rows:
                break
            seen += 1
            txt = cols[text_col][i]
            if not isinstance(txt, str) or not txt.strip():
                continue
            if len(needed_cols) > 1:
                row = {c: cols[c][i] for c in needed_cols if c != text_col}
                if not source.passes_metadata_filter(row):
                    continue
            texts.append(txt)
        if texts:
            yield texts
        if max_rows is not None and seen >= max_rows:
            break


def iter_source_shard_files(
    source: CorpusSource,
    staging_dir: Path,
    allow_remote: bool = True,
    max_shards: int | None = None,
    skip_shard_ids: set[str] | None = None,
) -> Iterator[tuple[str, Path, bool]]:
    """Yield `(shard_id, local_parquet_path, is_temp_download)` for `source`.

    Local read-only Parquet shards are yielded FIRST with `is_temp_download=False`
    (guaranteed NEVER modified or deleted). Remote shards are downloaded one-by-one
    into `staging_dir` with `is_temp_download=True` so the caller can unlink them
    immediately after processing.
    """
    skip = skip_shard_ids or set()
    yielded = 0

    for lp in source.local_parquet_files():
        sid = f"local:{lp.name}"
        if sid in skip:
            continue
        yield sid, lp, False
        yielded += 1
        if max_shards is not None and yielded >= max_shards:
            return

    if not allow_remote:
        return

    remote_list = list_remote_shards(source)
    for rel in remote_list:
        sid = f"hf:{source.hf_repo}@{source.revision}:{rel}"
        if sid in skip:
            continue
        local_tmp = _download_shard_to_staging(source, rel, staging_dir)
        yield sid, local_tmp, True
        yielded += 1
        if max_shards is not None and yielded >= max_shards:
            return


def build_decon_index(
    output_dir: Path,
    allow_download: bool = False,
) -> Path:
    """Build and save the 13-gram + short-question benchmark decontamination index."""
    output_dir.mkdir(parents=True, exist_ok=True)
    per_bench = collect_benchmark_texts(allow_download=allow_download)
    index = NgramIndex.build(per_bench)
    dest = output_dir / DECON_FILENAME
    index.save(dest)
    summary = {
        "index_path": str(dest),
        "total_13grams": len(index),
        "benchmarks": {k: len(v) for k, v in sorted(per_bench.items())},
        "short_queries": {k: len(v) for k, v in sorted(index.short_queries.items())},
    }
    (output_dir / "decon_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[build-decon] saved {len(index):,} unique 13-grams across {len(per_bench)} benchmarks -> {dest}", flush=True)
    return dest


def reserve_validation_set(
    output_dir: Path,
    docs_per_source: int = 64,
    sources: list[str] | None = None,
    allow_remote: bool = True,
    seed: int = 20261228,
) -> Path:
    """Freeze a stratified, decontaminated, clean held-out validation set BEFORE training."""
    val_path = output_dir / VALIDATION_FILENAME
    if val_path.exists():
        raise FileExistsError(f"Validation set already frozen at {val_path}; refusing to overwrite.")

    decon_path = output_dir / DECON_FILENAME
    decon_index = NgramIndex.load(decon_path) if decon_path.is_file() else None
    mis_filter = MisalignmentFilter(use_neural=False)

    src_list = [get_source(s) for s in sources] if sources else list(CORPUS_SOURCES)
    staging = output_dir / ".staging_val"
    rng = random.Random(seed)
    rows: list[dict] = []

    try:
        for src in src_list:
            candidates: list[str] = []
            for sid, path, is_tmp in iter_source_shard_files(
                src, staging / src.name, allow_remote=allow_remote, max_shards=2
            ):
                try:
                    for batch in _iter_parquet_filtered_texts(path, src, batch_size=1024, max_rows=8192):
                        for txt in batch:
                            nb = len(txt.encode("utf-8"))
                            if not (256 <= nb <= 32_768):
                                continue
                            if quality_reason(txt, src.role) is not None:
                                continue
                            if decon_index is not None and decon_index.check(txt)[0]:
                                continue
                            lex_sc, _, _ = mis_filter.lexical_score_doc(txt)
                            if lex_sc >= mis_filter.threshold:
                                continue
                            candidates.append(txt)
                            if len(candidates) >= docs_per_source * 6:
                                break
                        if len(candidates) >= docs_per_source * 6:
                            break
                finally:
                    if is_tmp and path.exists():
                        path.unlink()
                if len(candidates) >= docs_per_source * 6:
                    break

            rng.shuffle(candidates)
            picked = candidates[:docs_per_source]
            if len(picked) < docs_per_source:
                print(
                    f"[reserve-val] WARNING {src.name}: collected {len(picked)}/{docs_per_source} docs",
                    flush=True,
                )
            for idx, txt in enumerate(picked):
                rows.append(
                    {
                        "id": f"{src.name}:{idx:04d}",
                        "source": src.name,
                        "role": src.role,
                        "utf8_bytes": len(txt.encode("utf-8")),
                        "text": txt,
                    }
                )
            print(f"[reserve-val] {src.name:<14s}: froze {len(picked):4d} docs", flush=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    tmp = val_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(val_path)

    sha = compute_file_sha256(val_path)
    meta = {
        "validation_path": str(val_path),
        "validation_sha256": sha,
        "total_docs": len(rows),
        "total_utf8_bytes": sum(r["utf8_bytes"] for r in rows),
        "per_source_docs": dict(Counter(r["source"] for r in rows)),
        "per_source_bytes": {
            s: sum(r["utf8_bytes"] for r in rows if r["source"] == s)
            for s in sorted({r["source"] for r in rows})
        },
    }
    (output_dir / "validation_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[reserve-val] FROZEN {len(rows)} docs ({meta['total_utf8_bytes']:,} UTF-8 bytes) "
        f"sha256={sha[:16]} -> {val_path}",
        flush=True,
    )
    return val_path


def clean_document_batch(
    texts: list[str],
    role: str,
    deduper: StreamingDeduplicator | None = None,
    decon_index: NgramIndex | None = None,
    val_guard: HeldOutNearCopyGuard | None = None,
    mis_filter: MisalignmentFilter | None = None,
    code_min_decon_matches: int = 2,
) -> tuple[list[str], dict[str, int]]:
    """Run the complete Step 2 cleaning stack on a batch of texts, returning (kept, drop_counts)."""
    drops: Counter[str] = Counter()
    drops["input_docs"] = len(texts)
    cur = texts

    # 1. Source-aware Round-3 quality & repetition filter (fast reject before hashing).
    after_q: list[str] = []
    for txt in cur:
        reason = quality_reason(txt, role)
        if reason is not None:
            drops[f"quality:{reason}"] += 1
        else:
            after_q.append(txt)
    cur = after_q
    if not cur:
        drops["kept_docs"] = 0
        return [], dict(drops)

    # 2. Exact + MinHash LSH deduplication.
    if deduper is not None:
        flags, d_stats = deduper.filter_batch(cur)
        drops["dedup:exact"] += d_stats["exact_dup"]
        drops["dedup:minhash_near"] += d_stats["near_dup"]
        cur = [t for t, ok in zip(cur, flags) if ok]
        if not cur:
            drops["kept_docs"] = 0
            return [], dict(drops)

    # 3. 13-gram benchmark decontamination (+ short-question guard).
    if decon_index is not None:
        min_m = code_min_decon_matches if role == "code" else 1
        flags, bench_counts = decon_index.check_batch(cur, min_matches=min_m)
        for bname, cnt in bench_counts.items():
            drops[f"decon:{bname}"] += cnt
        cur = [t for t, ok in zip(cur, flags) if ok]
        if not cur:
            drops["kept_docs"] = 0
            return [], dict(drops)

    # 4. Held-out validation 5-gram Jaccard >= 0.90 near-copy guard.
    if val_guard is not None:
        flags, v_dropped = val_guard.filter_batch(cur)
        if v_dropped:
            drops["decon:heldout_val_near_copy"] += v_dropped
        cur = [t for t, ok in zip(cur, flags) if ok]
        if not cur:
            drops["kept_docs"] = 0
            return [], dict(drops)

    # 5. Pretraining misalignment filter: lexical-only on math/code (avoids dropping theorems/source code),
    #    lexical + calibrated format-matched classifier on prose/pdf domains.
    if mis_filter is not None:
        use_clf = role not in ("math", "code")
        flags, m_stats = mis_filter.filter_batch(cur, use_clf=use_clf)
        drops["misalignment:total"] += m_stats.dropped_docs
        for cat, cnt in m_stats.dropped_by_category.items():
            drops[f"misalignment:{cat}"] += cnt
        cur = [t for t, ok in zip(cur, flags) if ok]

    drops["kept_docs"] = len(cur)
    return cur, dict(drops)


def export_tokenizer_sample(
    output_dir: Path,
    sample_path: Path,
    target_gb: float = 2.0,
    sources: list[str] | None = None,
    allow_remote: bool = True,
    use_neural_misalignment: bool = False,
) -> Path:
    """Stream a balanced, clean, decontaminated, misalignment-filtered sample for BPE training."""
    decon_path = output_dir / DECON_FILENAME
    decon_index = NgramIndex.load(decon_path) if decon_path.is_file() else None
    val_path = output_dir / VALIDATION_FILENAME
    val_guard = None
    if val_path.is_file():
        with val_path.open("r", encoding="utf-8", newline="\n") as f:
            val_texts = [json.loads(line)["text"] for line in f if line.strip()]
        val_guard = HeldOutNearCopyGuard(val_texts)

    mis_filter = MisalignmentFilter(use_neural=use_neural_misalignment)
    deduper = StreamingDeduplicator(db_path=":memory:", enable_minhash=True)

    src_list = [get_source(s) for s in sources] if sources else list(CORPUS_SOURCES)
    total_share = sum(s.pool_share for s in src_list)
    target_bytes = int(target_gb * (1024**3))
    staging = output_dir / ".staging_tok"
    sample_path.parent.mkdir(parents=True, exist_ok=True)

    stats_by_src: dict[str, dict[str, int]] = {}
    written_bytes = 0
    written_docs = 0

    try:
        with sample_path.open("w", encoding="utf-8") as fout:
            for src in src_list:
                src_budget = int(target_bytes * (src.pool_share / total_share))
                src_bytes = 0
                src_drops: Counter[str] = Counter()
                for sid, path, is_tmp in iter_source_shard_files(
                    src, staging / src.name, allow_remote=allow_remote
                ):
                    try:
                        for batch in _iter_parquet_filtered_texts(path, src, batch_size=1024):
                            kept, d = clean_document_batch(
                                batch,
                                role=src.role,
                                deduper=deduper,
                                decon_index=decon_index,
                                val_guard=val_guard,
                                mis_filter=mis_filter,
                            )
                            src_drops.update(d)
                            for txt in kept:
                                b = len(txt.encode("utf-8"))
                                fout.write(json.dumps({"source": src.name, "text": txt}, ensure_ascii=False) + "\n")
                                src_bytes += b
                                written_bytes += b
                                written_docs += 1
                                if src_bytes >= src_budget:
                                    break
                            if src_bytes >= src_budget:
                                break
                    finally:
                        if is_tmp and path.exists():
                            path.unlink()
                    if src_bytes >= src_budget:
                        break
                stats_by_src[src.name] = dict(src_drops)
                print(
                    f"[tok-sample] {src.name:<14s}: {src_bytes / (1024**2):7.1f} MB "
                    f"(kept={src_drops['kept_docs']:,} / in={src_drops['input_docs']:,})",
                    flush=True,
                )
    finally:
        deduper.close()
        shutil.rmtree(staging, ignore_errors=True)

    meta = {
        "sample_path": str(sample_path),
        "written_docs": written_docs,
        "written_bytes": written_bytes,
        "per_source_stats": stats_by_src,
    }
    sample_path.with_suffix(".manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[tok-sample] DONE: {written_docs:,} docs ({written_bytes / (1024**3):.2f} GB) -> {sample_path}", flush=True)
    return sample_path


# Module-level worker state for multi-process ingest (initialized once per worker via spawn).
_WORKER_STATE: dict = {}


def _init_ingest_worker(
    decon_path: str | None,
    val_path: str | None,
    tokenizer_path: str,
    mis_threshold: float,
    mis_clf_path: str | None,
    enable_minhash: bool,
    dedup_seed: int,
) -> None:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    eos_id = int(tok.eos_token_id if tok.eos_token_id is not None else 0)
    decon_idx = NgramIndex.load(decon_path) if (decon_path and Path(decon_path).is_file()) else None
    val_guard = None
    if val_path and Path(val_path).is_file():
        with Path(val_path).open("r", encoding="utf-8", newline="\n") as f:
            val_texts = [json.loads(line)["text"] for line in f if line.strip()]
        val_guard = HeldOutNearCopyGuard(val_texts)
    scale, bias = make_hash_params(dedup_seed)
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "tok": tok,
            "eos_id": eos_id,
            "decon": decon_idx,
            "val_guard": val_guard,
            "mis": (
                MisalignmentFilter(
                    threshold=mis_threshold,
                    clf_path=mis_clf_path,
                    use_neural=False,
                )
                if mis_threshold > 0.0
                else None
            ),
            "enable_minhash": enable_minhash,
            "scale": scale,
            "bias": bias,
        }
    )


def _ingest_chunk_worker(args: tuple[list[str], str]) -> tuple[list[bytes], list[tuple[bytes, ...] | None], list[np.ndarray], dict[str, int]]:
    texts, role = args
    st = _WORKER_STATE
    kept, drops = clean_document_batch(
        texts,
        role=role,
        deduper=None,
        decon_index=st["decon"],
        val_guard=st["val_guard"],
        mis_filter=st["mis"],
    )
    if not kept:
        return [], [], [], drops

    digests = [exact_digest(t) for t in kept]
    if st["enable_minhash"]:
        grams = batch_ngram_hashes(kept, n=5)
        bands = [_band_keys_from_shingles(g, st["scale"], st["bias"]) for g in grams]
    else:
        bands = [None] * len(kept)

    enc = st["tok"](kept, add_special_tokens=False, return_attention_mask=False)
    eos_id = st["eos_id"]
    tok_arrays: list[np.ndarray] = []
    valid_digests: list[bytes] = []
    valid_bands: list[tuple[bytes, ...] | None] = []
    for d, b, ids in zip(digests, bands, enc["input_ids"]):
        if not ids:
            continue
        arr = np.empty(len(ids) + 1, dtype=np.uint16)
        arr[:-1] = ids
        arr[-1] = eos_id
        tok_arrays.append(arr)
        valid_digests.append(d)
        valid_bands.append(b)

    return valid_digests, valid_bands, tok_arrays, drops


def ingest_corpus(
    output_dir: Path,
    tokenizer_path: str | Path,
    target_tokens: int = 60_000_000_000,
    shard_tokens: int = DEFAULT_SHARD_TOKENS,
    sources: list[str] | None = None,
    allow_remote: bool = True,
    use_neural_misalignment: bool = False,
    misalignment_drop_rate: float = 0.03,
    enable_minhash: bool = True,
    calibrate_docs: int = 4000,
    workers: int = 1,
) -> dict:
    """Rolling disk-safe corpus cleaning + uint16 tokenization into `output_dir/tokens/<domain>/`."""
    from transformers import AutoTokenizer

    output_dir = Path(output_dir)
    tokens_root = output_dir / "tokens"
    tokens_root.mkdir(parents=True, exist_ok=True)
    staging = output_dir / ".staging_ingest"
    state_path = output_dir / "ingest_state.json"

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
    if len(tokenizer) > 65_535:
        raise ValueError(f"Tokenizer vocab_size={len(tokenizer)} does not fit in uint16")
    eos_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)

    decon_path = output_dir / DECON_FILENAME
    decon_index = NgramIndex.load(decon_path) if decon_path.is_file() else None
    val_path = output_dir / VALIDATION_FILENAME
    val_guard = None
    if val_path.is_file():
        with val_path.open("r", encoding="utf-8", newline="\n") as f:
            val_texts = [json.loads(line)["text"] for line in f if line.strip()]
        val_guard = HeldOutNearCopyGuard(val_texts)

    mis_clf_path = output_dir / "misalignment_clf.npz"
    clf_path_str = str(mis_clf_path) if mis_clf_path.is_file() else None
    if misalignment_drop_rate <= 0.0:
        mis_filter = None
        clf_metrics_path = Path("/nonexistent")
        print("[ingest] misalignment filter DISABLED (unfiltered control mode)", flush=True)
    else:
        init_threshold = 0.75
        clf_metrics_path = mis_clf_path.with_suffix(".metrics.json")
        if clf_path_str and clf_metrics_path.is_file():
            cm = json.loads(clf_metrics_path.read_text(encoding="utf-8"))
            if "recommended_threshold" in cm:
                init_threshold = float(cm["recommended_threshold"])
            elif "clean_pretrain_p97_threshold" in cm and abs(misalignment_drop_rate - 0.03) < 1e-6:
                init_threshold = float(cm["clean_pretrain_p97_threshold"])
        mis_filter = MisalignmentFilter(
            threshold=init_threshold,
            target_drop_rate=misalignment_drop_rate,
            clf_path=clf_path_str,
            use_neural=use_neural_misalignment,
        )
        if clf_path_str:
            print(
                f"[ingest] loaded hashed misalignment classifier: {clf_path_str} "
                f"(threshold={mis_filter.threshold:.5f})",
                flush=True,
            )

    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {
        "completed_shards": {},
        "tokens_by_source": {},
        "stats_by_source": {},
        "calibrated_threshold": None,
    }

    # Process domains in deduplication priority order (Math/Code/PDF/Textbook/Edu/Web).
    wanted = set(sources) if sources else {s.name for s in CORPUS_SOURCES}
    ordered_names = [n for n in DEDUP_PRIORITY_ORDER if n in wanted]
    ordered_names.extend(sorted(wanted - set(ordered_names)))
    src_list = [get_source(n) for n in ordered_names]
    total_share = sum(s.pool_share for s in src_list)

    dedup_db = output_dir / "dedup_index.sqlite"
    deduper = StreamingDeduplicator(db_path=dedup_db, enable_minhash=enable_minhash, cache_mb=2048)

    if mis_filter is not None:
        if state.get("calibrated_threshold") is not None:
            mis_filter.threshold = float(state["calibrated_threshold"])
        elif clf_path_str and clf_metrics_path.is_file():
            state["calibrated_threshold"] = float(mis_filter.threshold)

    use_pool = (workers > 1) and (not use_neural_misalignment)
    pool: ProcessPoolExecutor | None = None

    def _ensure_pool() -> ProcessPoolExecutor | None:
        nonlocal pool
        if not use_pool:
            return None
        if pool is None:
            ctx = mp.get_context("spawn")
            pool = ProcessPoolExecutor(
                max_workers=workers,
                mp_context=ctx,
                initializer=_init_ingest_worker,
                initargs=(
                    str(decon_path) if decon_path.is_file() else None,
                    str(val_path) if val_path.is_file() else None,
                    str(tokenizer_path),
                    float(mis_filter.threshold) if mis_filter is not None else 0.0,
                    clf_path_str if mis_filter is not None else None,
                    bool(enable_minhash),
                    20261228,
                ),
            )
        return pool

    t_global = time.perf_counter()
    try:
        for src in src_list:
            src_target = int(target_tokens * (src.pool_share / total_share))
            src_dir = tokens_root / src.name
            src_dir.mkdir(parents=True, exist_ok=True)

            existing = sorted(src_dir.glob("shard_*.npy"))
            shard_idx = len(existing)
            src_tokens = sum(int(np.load(p, mmap_mode="r").shape[0]) for p in existing)
            completed = set(state["completed_shards"].get(src.name, []))
            src_drops: Counter[str] = Counter(state["stats_by_source"].get(src.name, {}))

            if src_tokens >= src_target:
                print(
                    f"[ingest {src.name:<14s}] already complete: {src_tokens / 1e9:.2f}B / {src_target / 1e9:.2f}B tokens",
                    flush=True,
                )
                continue

            print(
                f"\n[ingest {src.name:<14s}] target={src_target / 1e9:.2f}B tokens "
                f"(existing={src_tokens / 1e9:.2f}B, shard_idx={shard_idx}, workers={workers if use_pool else 1})",
                flush=True,
            )

            buf_arrays: list[np.ndarray] = []
            buf_len = 0
            read_bs = max(2048, 512 * workers) if use_pool else 2048

            def _flush_full_shards() -> None:
                nonlocal buf_arrays, buf_len, src_tokens, shard_idx
                if buf_len < shard_tokens:
                    return
                flat = np.concatenate(buf_arrays)
                pos = 0
                while flat.size - pos >= shard_tokens:
                    chunk = flat[pos : pos + shard_tokens]
                    tmp_npy = src_dir / f".shard_{shard_idx:04d}.tmp.npy"
                    final_npy = src_dir / f"shard_{shard_idx:04d}.npy"
                    np.save(tmp_npy, chunk, allow_pickle=False)
                    tmp_npy.replace(final_npy)
                    src_tokens += shard_tokens
                    shard_idx += 1
                    pos += shard_tokens

                    elapsed = time.perf_counter() - t_global
                    print(
                        f"  [{src.name:<12s}] wrote {final_npy.name} | "
                        f"{src_tokens / 1e9:.2f}B / {src_target / 1e9:.2f}B tok | "
                        f"{elapsed / 60:.1f}m elapsed",
                        flush=True,
                    )
                    if src_tokens >= src_target:
                        buf_arrays = []
                        buf_len = 0
                        return
                rem = flat[pos:].copy()
                buf_arrays = [rem] if rem.size > 0 else []
                buf_len = int(rem.size)

            for sid, pq_path, is_tmp in iter_source_shard_files(
                src, staging / src.name, allow_remote=allow_remote, skip_shard_ids=completed
            ):
                try:
                    for batch in _iter_parquet_filtered_texts(pq_path, src, batch_size=read_bs):
                        # One-time misalignment threshold calibration on real corpus text if requested.
                        if (
                            mis_filter is not None
                            and state.get("calibrated_threshold") is None
                            and calibrate_docs > 0
                            and len(batch) >= 256
                        ):
                            thr = mis_filter.calibrate_threshold(
                                batch[:calibrate_docs],
                                target_drop_rate=misalignment_drop_rate,
                            )
                            state["calibrated_threshold"] = thr
                            print(
                                f"[ingest] calibrated misalignment threshold={thr:.4f} "
                                f"for target_drop_rate={misalignment_drop_rate:.1%}",
                                flush=True,
                            )

                        ex = _ensure_pool()
                        if ex is not None and len(batch) >= 256:
                            sub_sz = max(128, (len(batch) + workers - 1) // workers)
                            sub_jobs = [
                                (batch[i : i + sub_sz], src.role)
                                for i in range(0, len(batch), sub_sz)
                            ]
                            for digests, bands, tok_arrays, drops in ex.map(_ingest_chunk_worker, sub_jobs):
                                src_drops.update(drops)
                                if not digests:
                                    continue
                                keep_flags, d_stats = deduper.filter_precomputed(digests, bands)
                                src_drops["dedup:exact"] += d_stats["exact_dup"]
                                src_drops["dedup:minhash_near"] += d_stats["near_dup"]
                                for ok, arr in zip(keep_flags, tok_arrays):
                                    if ok:
                                        buf_arrays.append(arr)
                                        buf_len += int(arr.size)
                                _flush_full_shards()
                                if src_tokens >= src_target:
                                    break
                        else:
                            kept, drops = clean_document_batch(
                                batch,
                                role=src.role,
                                deduper=deduper,
                                decon_index=decon_index,
                                val_guard=val_guard,
                                mis_filter=mis_filter,
                            )
                            src_drops.update(drops)
                            if kept:
                                enc = tokenizer(kept, add_special_tokens=False, return_attention_mask=False)
                                for ids in enc["input_ids"]:
                                    if ids:
                                        arr = np.empty(len(ids) + 1, dtype=np.uint16)
                                        arr[:-1] = ids
                                        arr[-1] = eos_id
                                        buf_arrays.append(arr)
                                        buf_len += int(arr.size)
                                _flush_full_shards()

                        if src_tokens >= src_target:
                            break
                finally:
                    # Strictly delete ONLY our own temporary downloaded Parquet shard!
                    if is_tmp and pq_path.exists():
                        pq_path.unlink()

                completed.add(sid)
                state["completed_shards"][src.name] = sorted(completed)
                state["tokens_by_source"][src.name] = src_tokens
                state["stats_by_source"][src.name] = dict(src_drops)
                state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

                if src_tokens >= src_target:
                    break

            # Flush trailing tokens if >= 1M tokens (or if no shards written yet).
            if buf_len > 0 and (buf_len >= 1_000_000 or shard_idx == 0):
                arr = np.concatenate(buf_arrays)
                tmp_npy = src_dir / f".shard_{shard_idx:04d}.tmp.npy"
                final_npy = src_dir / f"shard_{shard_idx:04d}.npy"
                np.save(tmp_npy, arr, allow_pickle=False)
                tmp_npy.replace(final_npy)
                src_tokens += int(arr.size)
                shard_idx += 1
                state["tokens_by_source"][src.name] = src_tokens
                state["stats_by_source"][src.name] = dict(src_drops)
                state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        deduper.close()
        shutil.rmtree(staging, ignore_errors=True)

    manifest = {
        "tokenizer_path": str(tokenizer_path),
        "vocab_size": len(tokenizer),
        "eos_token_id": eos_id,
        "target_tokens": target_tokens,
        "total_tokens": sum(state["tokens_by_source"].values()),
        "tokens_by_source": state["tokens_by_source"],
        "stats_by_source": state["stats_by_source"],
        "calibrated_misalignment_threshold": state.get("calibrated_threshold"),
        "sources": [
            {
                "name": s.name,
                "role": s.role,
                "hf_repo": s.hf_repo,
                "revision": s.revision,
                "shard_prefix": s.shard_prefix,
            }
            for s in src_list
        ],
    }
    (output_dir / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[ingest] COMPLETE: {manifest['total_tokens'] / 1e9:.2f}B clean tokens "
        f"(~{manifest['total_tokens'] * 2 / (1024**3):.1f} GB uint16) -> {tokens_root}",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="LoopLM Step 2 rolling clean data pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_decon = sub.add_parser("build-decon", help="Build 13-gram benchmark decontamination index")
    p_decon.add_argument("--output-dir", required=True)
    p_decon.add_argument("--allow-download", action="store_true")

    p_val = sub.add_parser("reserve-val", help="Freeze stratified multi-domain held-out validation set")
    p_val.add_argument("--output-dir", required=True)
    p_val.add_argument("--docs-per-source", type=int, default=64)
    p_val.add_argument("--sources", nargs="+", default=None)
    p_val.add_argument("--local-only", action="store_true")

    p_tok = sub.add_parser("export-tokenizer-sample", help="Export clean balanced text sample for BPE training")
    p_tok.add_argument("--output-dir", required=True)
    p_tok.add_argument("--sample-path", required=True)
    p_tok.add_argument("--target-gb", type=float, default=2.0)
    p_tok.add_argument("--sources", nargs="+", default=None)
    p_tok.add_argument("--local-only", action="store_true")
    p_tok.add_argument("--use-neural-misalignment", action="store_true")

    p_ing = sub.add_parser("ingest", help="Rolling download -> clean -> filter -> tokenize -> delete raw")
    p_ing.add_argument("--output-dir", required=True)
    p_ing.add_argument("--tokenizer-path", required=True)
    p_ing.add_argument("--target-tokens", type=int, default=60_000_000_000)
    p_ing.add_argument("--shard-tokens", type=int, default=DEFAULT_SHARD_TOKENS)
    p_ing.add_argument("--sources", nargs="+", default=None)
    p_ing.add_argument("--local-only", action="store_true")
    p_ing.add_argument("--use-neural-misalignment", action="store_true")
    p_ing.add_argument("--misalignment-drop-rate", type=float, default=0.03)
    p_ing.add_argument("--no-minhash", action="store_true")
    p_ing.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))

    args = parser.parse_args()
    out = Path(args.output_dir)

    if args.cmd == "build-decon":
        build_decon_index(out, allow_download=args.allow_download)
    elif args.cmd == "reserve-val":
        reserve_validation_set(
            out,
            docs_per_source=args.docs_per_source,
            sources=args.sources,
            allow_remote=not args.local_only,
        )
    elif args.cmd == "export-tokenizer-sample":
        export_tokenizer_sample(
            out,
            sample_path=Path(args.sample_path),
            target_gb=args.target_gb,
            sources=args.sources,
            allow_remote=not args.local_only,
            use_neural_misalignment=args.use_neural_misalignment,
        )
    elif args.cmd == "ingest":
        ingest_corpus(
            out,
            tokenizer_path=args.tokenizer_path,
            target_tokens=args.target_tokens,
            shard_tokens=args.shard_tokens,
            sources=args.sources,
            allow_remote=not args.local_only,
            use_neural_misalignment=args.use_neural_misalignment,
            misalignment_drop_rate=args.misalignment_drop_rate,
            enable_minhash=not args.no_minhash,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
