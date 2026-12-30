"""Streaming exact + MinHash LSH (8 bands x 16 rows) deduplicator.

Backed by a bounded-memory SQLite database so rolling corpus ingestion across
tens of millions of documents stays inside fixed RAM (~1-2 GB page cache) and
eliminates duplicates both within and across domains.
"""

from __future__ import annotations

import sqlite3
from hashlib import blake2b
from pathlib import Path

import numpy as np

from .decon import batch_ngram_hashes, normalise, text_ngram_hashes

BANDS = 8
ROWS_PER_BAND = 16
NUM_HASHES = BANDS * ROWS_PER_BAND  # 128 hashes -> ~0.88 Jaccard threshold
MIN_SHINGLES = 30


def make_hash_params(seed: int = 20261228) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic odd multipliers and biases for 128 universal uint64 hashes."""
    rng = np.random.default_rng(seed)
    scale = (rng.bit_generator.random_raw((NUM_HASHES, 1)) | np.uint64(1)).astype(np.uint64)
    bias = rng.bit_generator.random_raw((NUM_HASHES, 1)).astype(np.uint64)
    return scale, bias


def exact_digest(text: str) -> bytes:
    """16-byte BLAKE2b digest of normalized lowercase alphanumeric document text."""
    norm_bytes = normalise(text).tobytes()
    return blake2b(norm_bytes, digest_size=16, person=b"looplm-exact").digest()


def _band_keys_from_shingles(
    raw_hashes: np.ndarray,
    scale: np.ndarray,
    bias: np.ndarray,
    min_shingles: int = MIN_SHINGLES,
) -> tuple[bytes, ...] | None:
    if raw_hashes.size < min_shingles:
        return None
    shingles = np.unique(raw_hashes)
    if shingles.size < min_shingles:
        return None
    with np.errstate(over="ignore"):
        sig = (scale * shingles[None, :] + bias).min(axis=1).reshape(BANDS, ROWS_PER_BAND)
    return tuple(
        blake2b(sig[b].tobytes(), digest_size=8, person=f"lm-b{b:02d}".encode()).digest()
        for b in range(BANDS)
    )


def minhash_band_keys(
    text: str,
    scale: np.ndarray,
    bias: np.ndarray,
    min_shingles: int = MIN_SHINGLES,
) -> tuple[bytes, ...] | None:
    """Compute 8 8-byte LSH band keys over unique word 5-grams, or None if too short."""
    return _band_keys_from_shingles(text_ngram_hashes(text, n=5), scale, bias, min_shingles)


class StreamingDeduplicator:
    """Exact + MinHash LSH streaming deduplicator using SQLite WITHOUT ROWID tables."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        enable_minhash: bool = True,
        cache_mb: int = 1024,
        seed: int = 20261228,
    ):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.enable_minhash = enable_minhash
        self.scale, self.bias = make_hash_params(seed)

        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute("PRAGMA journal_mode = OFF")
        self.conn.execute("PRAGMA synchronous = OFF")
        self.conn.execute(f"PRAGMA cache_size = -{int(cache_mb) * 1024}")
        self.conn.execute("CREATE TABLE IF NOT EXISTS exact (digest BLOB PRIMARY KEY) WITHOUT ROWID")
        if self.enable_minhash:
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS bands (digest BLOB PRIMARY KEY) WITHOUT ROWID"
            )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "StreamingDeduplicator":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def filter_batch(self, texts: list[str]) -> tuple[list[bool], dict[str, int]]:
        """Deduplicate a batch of texts in-order with vectorized 5-gram hashing & batched SQL."""
        cur = self.conn.cursor()
        n = len(texts)
        keep: list[bool] = [False] * n
        stats = {
            "input": n,
            "exact_dup": 0,
            "near_dup": 0,
            "short_kept": 0,
            "kept": 0,
        }
        if n == 0:
            return keep, stats

        # 1. Exact digest dedup (in-batch + batched SQLite lookup in chunks of 500)
        digests = [exact_digest(t) for t in texts]
        uniq_digests = list(dict.fromkeys(digests))
        existing_exact: set[bytes] = set()
        for i in range(0, len(uniq_digests), 500):
            chunk = uniq_digests[i : i + 500]
            ph = ",".join("?" for _ in chunk)
            for (d,) in cur.execute(f"SELECT digest FROM exact WHERE digest IN ({ph})", chunk):
                existing_exact.add(d)

        survivor_idx: list[int] = []
        seen_in_batch: set[bytes] = set()
        for i, ed in enumerate(digests):
            if ed in existing_exact or ed in seen_in_batch:
                stats["exact_dup"] += 1
            else:
                seen_in_batch.add(ed)
                survivor_idx.append(i)

        if not survivor_idx:
            return keep, stats

        if not self.enable_minhash:
            with self.conn:
                cur.executemany(
                    "INSERT OR IGNORE INTO exact VALUES (?)",
                    [(digests[i],) for i in survivor_idx],
                )
            for i in survivor_idx:
                keep[i] = True
            stats["kept"] = len(survivor_idx)
            return keep, stats

        # 2. Vectorized batch 5-gram hashing for all exact-dedup survivors
        surv_texts = [texts[i] for i in survivor_idx]
        gram_list = batch_ngram_hashes(surv_texts, n=5)
        band_keys_list = [
            _band_keys_from_shingles(g, self.scale, self.bias) for g in gram_list
        ]

        # Batch-query existing LSH bands in SQLite (chunks of 500 keys)
        all_keys: list[bytes] = []
        for keys in band_keys_list:
            if keys is not None:
                all_keys.extend(keys)
        uniq_keys = list(dict.fromkeys(all_keys))
        existing_bands: set[bytes] = set()
        for i in range(0, len(uniq_keys), 500):
            chunk = uniq_keys[i : i + 500]
            ph = ",".join("?" for _ in chunk)
            for (b,) in cur.execute(f"SELECT digest FROM bands WHERE digest IN ({ph})", chunk):
                existing_bands.add(b)

        new_exact: list[tuple[bytes]] = []
        new_bands: list[tuple[bytes]] = []
        seen_bands_batch: set[bytes] = set()

        for idx, keys in zip(survivor_idx, band_keys_list):
            if keys is None:
                keep[idx] = True
                new_exact.append((digests[idx],))
                stats["short_kept"] += 1
                stats["kept"] += 1
                continue
            if any((k in existing_bands or k in seen_bands_batch) for k in keys):
                stats["near_dup"] += 1
                continue
            keep[idx] = True
            new_exact.append((digests[idx],))
            for k in keys:
                seen_bands_batch.add(k)
                new_bands.append((k,))
            stats["kept"] += 1

        with self.conn:
            if new_exact:
                cur.executemany("INSERT OR IGNORE INTO exact VALUES (?)", new_exact)
            if new_bands:
                cur.executemany("INSERT OR IGNORE INTO bands VALUES (?)", new_bands)

        return keep, stats

    def filter_precomputed(
        self,
        digests: list[bytes],
        band_keys_list: list[tuple[bytes, ...] | None],
    ) -> tuple[list[bool], dict[str, int]]:
        """SQLite dedup over worker-precomputed exact digests & MinHash band keys."""
        cur = self.conn.cursor()
        n = len(digests)
        keep: list[bool] = [False] * n
        stats = {
            "input": n,
            "exact_dup": 0,
            "near_dup": 0,
            "short_kept": 0,
            "kept": 0,
        }
        if n == 0:
            return keep, stats

        uniq_digests = list(dict.fromkeys(digests))
        existing_exact: set[bytes] = set()
        for i in range(0, len(uniq_digests), 500):
            chunk = uniq_digests[i : i + 500]
            ph = ",".join("?" for _ in chunk)
            for (d,) in cur.execute(f"SELECT digest FROM exact WHERE digest IN ({ph})", chunk):
                existing_exact.add(d)

        survivor_idx: list[int] = []
        seen_in_batch: set[bytes] = set()
        for i, ed in enumerate(digests):
            if ed in existing_exact or ed in seen_in_batch:
                stats["exact_dup"] += 1
            else:
                seen_in_batch.add(ed)
                survivor_idx.append(i)

        if not survivor_idx:
            return keep, stats

        if not self.enable_minhash:
            with self.conn:
                cur.executemany(
                    "INSERT OR IGNORE INTO exact VALUES (?)",
                    [(digests[i],) for i in survivor_idx],
                )
            for i in survivor_idx:
                keep[i] = True
            stats["kept"] = len(survivor_idx)
            return keep, stats

        all_keys: list[bytes] = []
        for idx in survivor_idx:
            keys = band_keys_list[idx]
            if keys is not None:
                all_keys.extend(keys)
        uniq_keys = list(dict.fromkeys(all_keys))
        existing_bands: set[bytes] = set()
        for i in range(0, len(uniq_keys), 500):
            chunk = uniq_keys[i : i + 500]
            ph = ",".join("?" for _ in chunk)
            for (b,) in cur.execute(f"SELECT digest FROM bands WHERE digest IN ({ph})", chunk):
                existing_bands.add(b)

        new_exact: list[tuple[bytes]] = []
        new_bands: list[tuple[bytes]] = []
        seen_bands_batch: set[bytes] = set()

        for idx in survivor_idx:
            keys = band_keys_list[idx]
            if keys is None:
                keep[idx] = True
                new_exact.append((digests[idx],))
                stats["short_kept"] += 1
                stats["kept"] += 1
                continue
            if any((k in existing_bands or k in seen_bands_batch) for k in keys):
                stats["near_dup"] += 1
                continue
            keep[idx] = True
            new_exact.append((digests[idx],))
            for k in keys:
                seen_bands_batch.add(k)
                new_bands.append((k,))
            stats["kept"] += 1

        with self.conn:
            if new_exact:
                cur.executemany("INSERT OR IGNORE INTO exact VALUES (?)", new_exact)
            if new_bands:
                cur.executemany("INSERT OR IGNORE INTO bands VALUES (?)", new_bands)

        return keep, stats
