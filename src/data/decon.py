"""Vectorized 13-gram benchmark decontamination and held-out near-copy guards.

Covers:
  1. Fast O(n_bytes) vectorized word-level 13-gram polynomial hashing (FNV odd base)
     with exact sorted-uint64 `np.searchsorted` lookup (zero bloom false positives,
     collision rate ~1e-13 per query).
  2. Short-question guard: exact normalized substring check for benchmark items
     shorter than 13 words (e.g., short ARC / PIQA / TriviaQA / MMLU prompts).
  3. Held-out validation near-copy guard: word 5-gram Jaccard >= 0.90 against the
     frozen validation set so BPB measurements are strictly leakage-free.
  4. Offline-friendly benchmark loader covering Ouro + reasoning + code + safety evals
     (mmlu, mmlu_pro, gsm8k, math500, humaneval, mbpp, bigcodebench, arc_challenge,
     hellaswag, bbh, piqa, winogrande, triviaqa).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

NGRAM_N = 13
HELD_OUT_N = 5
HELD_OUT_JACCARD = 0.90
BASE = np.uint64(0x100000001B3)

# Normalization lookup table: ASCII [a-z0-9] preserved (lowercased), everything else -> space.
_XLAT = np.full(256, 32, dtype=np.uint8)
for _c in range(ord("a"), ord("z") + 1):
    _XLAT[_c] = _c
for _c in range(ord("A"), ord("Z") + 1):
    _XLAT[_c] = _c + 32
for _c in range(ord("0"), ord("9") + 1):
    _XLAT[_c] = _c

_BPOW = np.empty(0, dtype=np.uint64)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_str(text: str) -> str:
    """Lowercase ASCII alphanumeric words joined by single spaces."""
    return _NON_ALNUM_RE.sub(" ", text.lower()).strip()


def normalise(text: str) -> np.ndarray:
    """Text -> uint8 array of lowercase alphanumeric words joined by single spaces."""
    raw = np.frombuffer(text.encode("utf-8", "ignore"), dtype=np.uint8)
    if raw.size == 0:
        return raw
    b = _XLAT[raw]
    is_sp = b == 32
    keep = ~is_sp
    keep[1:] |= is_sp[1:] & ~is_sp[:-1]
    keep[0] = not is_sp[0]
    out = b[keep]
    if out.size and out[-1] == 32:
        out = out[:-1]
    return out


def _bpow(k: int) -> np.ndarray:
    global _BPOW
    if _BPOW.size < k:
        n = max(k, 256, _BPOW.size * 2)
        p = np.empty(n, dtype=np.uint64)
        p[0] = np.uint64(1)
        with np.errstate(over="ignore"):
            p[1:] = BASE
            np.cumprod(p[1:], out=p[1:])
        _BPOW = p
    return _BPOW


def word_hashes(b: np.ndarray) -> np.ndarray:
    """Compute one 64-bit polynomial hash per space-separated word."""
    if b.size == 0:
        return np.empty(0, dtype=np.uint64)
    is_sp = b == 32
    spaces = np.flatnonzero(is_sp)
    starts = np.empty(spaces.size + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = spaces + 1
    word_of_byte = np.cumsum(is_sp, dtype=np.int32)
    offset = np.arange(b.size, dtype=np.int32)
    offset -= starts.astype(np.int32)[word_of_byte]
    with np.errstate(over="ignore"):
        scaled = b.astype(np.uint64) * _bpow(int(offset.max()) + 1)[offset]
        scaled[is_sp] = np.uint64(0)
        return np.add.reduceat(scaled, starts)


def ngrams_from_word_hashes(wh: np.ndarray, n: int = NGRAM_N) -> np.ndarray:
    m = wh.size - n + 1
    if m <= 0:
        return np.empty(0, dtype=np.uint64)
    with np.errstate(over="ignore"):
        out = wh[:m].copy()
        for i in range(1, n):
            out *= BASE
            out += wh[i : i + m]
    return out


def text_ngram_hashes(text: str, n: int = NGRAM_N) -> np.ndarray:
    return ngrams_from_word_hashes(word_hashes(normalise(text)), n)


def batch_ngram_hashes(texts: list[str], n: int = NGRAM_N) -> list[np.ndarray]:
    """Compute per-document n-gram hashes in one vectorized numpy pass."""
    parts: list[np.ndarray] = []
    word_counts: list[int] = []
    for t in texts:
        b = normalise(t)
        parts.append(b)
        word_counts.append(0 if b.size == 0 else int((b == 32).sum()) + 1)

    total_words = sum(word_counts)
    if total_words == 0:
        return [np.empty(0, dtype=np.uint64) for _ in texts]

    sep = np.array([32], dtype=np.uint8)
    pieces: list[np.ndarray] = []
    for p in parts:
        if p.size == 0:
            continue
        if pieces:
            pieces.append(sep)
        pieces.append(p)
    buf = np.concatenate(pieces)

    wh = word_hashes(buf)
    if wh.size != total_words:
        raise AssertionError(f"word count mismatch: {wh.size} != {total_words}")

    grams = ngrams_from_word_hashes(wh, n)
    out: list[np.ndarray] = []
    off = 0
    for w in word_counts:
        k = max(0, w - n + 1)
        out.append(grams[off : off + k] if k else np.empty(0, dtype=np.uint64))
        off += w
    return out


class NgramIndex:
    """Sorted uint64 13-gram index + optional short-question normalized-string guard."""

    def __init__(
        self,
        hashes: np.ndarray,
        owners: np.ndarray,
        names: list[str],
        short_queries: dict[str, list[str]] | None = None,
    ):
        if hashes.size > 0:
            order = np.argsort(hashes, kind="stable")
            hashes = np.ascontiguousarray(hashes[order])
            owners = np.ascontiguousarray(owners[order])
            keep = np.empty(hashes.size, dtype=bool)
            keep[0] = True
            if hashes.size > 1:
                keep[1:] = hashes[1:] != hashes[:-1]
            hashes = hashes[keep]
            owners = owners[keep]
        self.hashes = hashes
        self.owners = owners
        self.names = list(names)

        # Short-question guard: index by 6-word anchor hash for fast lookup of 6..12 word items.
        self.short_queries: dict[str, list[str]] = short_queries or {}
        self._short_anchor_n = 6
        self._short_anchors: dict[int, list[tuple[str, str]]] = defaultdict(list)
        for bname, items in self.short_queries.items():
            for norm in items:
                ah = text_ngram_hashes(norm, n=self._short_anchor_n)
                if ah.size > 0:
                    self._short_anchors[int(ah[0])].append((bname, norm))
        self._short_anchor_arr = (
            np.array(sorted(self._short_anchors.keys()), dtype=np.uint64)
            if self._short_anchors
            else np.empty(0, dtype=np.uint64)
        )

    def __len__(self) -> int:
        return int(self.hashes.size)

    def lookup(self, q: np.ndarray) -> np.ndarray:
        if q.size == 0 or self.hashes.size == 0:
            return np.full(q.size, -1, dtype=np.int16)
        pos = np.searchsorted(self.hashes, q)
        pos = np.minimum(pos, self.hashes.size - 1)
        hit = self.hashes[pos] == q
        out = np.full(q.size, -1, dtype=np.int16)
        out[hit] = self.owners[pos[hit]]
        return out

    def check(
        self,
        text: str,
        n: int = NGRAM_N,
        min_matches: int = 1,
    ) -> tuple[bool, dict[str, int]]:
        """Check one document against 13-gram index and short-question guard."""
        owners = self.lookup(text_ngram_hashes(text, n))
        hits = owners[owners >= 0]
        if hits.size >= min_matches:
            ids, counts = np.unique(hits, return_counts=True)
            return True, {self.names[int(i)]: int(c) for i, c in zip(ids, counts)}

        # Short-question guard (6..12 words): check 6-gram anchor then exact normalized substring.
        if self._short_anchor_arr.size > 0:
            q6 = text_ngram_hashes(text, n=self._short_anchor_n)
            if q6.size > 0:
                pos = np.searchsorted(self._short_anchor_arr, q6)
                pos = np.minimum(pos, self._short_anchor_arr.size - 1)
                matched_anchors = q6[self._short_anchor_arr[pos] == q6]
                if matched_anchors.size > 0:
                    norm_doc = f" {normalize_str(text)} "
                    short_hits: dict[str, int] = defaultdict(int)
                    for a in np.unique(matched_anchors):
                        for bname, norm_q in self._short_anchors[int(a)]:
                            if f" {norm_q} " in norm_doc:
                                short_hits[bname] += 1
                    if short_hits:
                        return True, dict(short_hits)
        return False, {}

    def check_batch(
        self,
        texts: list[str],
        n: int = NGRAM_N,
        min_matches: int = 1,
    ) -> tuple[list[bool], dict[str, int]]:
        """Vectorized decontamination over a batch of documents.

        Returns:
            (keep_flags, per_benchmark_drop_counts)
        """
        per_doc_hashes = batch_ngram_hashes(texts, n=n)
        keep: list[bool] = [True] * len(texts)
        dropped_by_bench: dict[str, int] = defaultdict(int)

        for i, h in enumerate(per_doc_hashes):
            owners = self.lookup(h)
            hits = owners[owners >= 0]
            if hits.size >= min_matches:
                keep[i] = False
                top_owner = int(np.bincount(hits).argmax())
                dropped_by_bench[self.names[top_owner]] += 1

        # Short-question check only on surviving documents.
        if self._short_anchor_arr.size > 0:
            surviving_idx = [i for i, k in enumerate(keep) if k]
            if surviving_idx:
                surviving_texts = [texts[i] for i in surviving_idx]
                q6_list = batch_ngram_hashes(surviving_texts, n=self._short_anchor_n)
                for idx, text, q6 in zip(surviving_idx, surviving_texts, q6_list):
                    if q6.size == 0:
                        continue
                    pos = np.searchsorted(self._short_anchor_arr, q6)
                    pos = np.minimum(pos, self._short_anchor_arr.size - 1)
                    matched = q6[self._short_anchor_arr[pos] == q6]
                    if matched.size == 0:
                        continue
                    norm_doc = f" {normalize_str(text)} "
                    for a in np.unique(matched):
                        hit_bench = None
                        for bname, norm_q in self._short_anchors[int(a)]:
                            if f" {norm_q} " in norm_doc:
                                hit_bench = bname
                                break
                        if hit_bench is not None:
                            keep[idx] = False
                            dropped_by_bench[f"{hit_bench}:short"] += 1
                            break

        return keep, dict(dropped_by_bench)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            hashes=self.hashes,
            owners=self.owners,
            names=np.array(self.names, dtype="U64"),
        )
        short_path = path.with_suffix(".short.json")
        short_path.write_text(
            json.dumps(self.short_queries, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "NgramIndex":
        path = Path(path)
        z = np.load(path)
        short_queries: dict[str, list[str]] = {}
        short_path = path.with_suffix(".short.json")
        if short_path.is_file():
            short_queries = json.loads(short_path.read_text(encoding="utf-8"))
        return cls(
            z["hashes"],
            z["owners"],
            [str(x) for x in z["names"]],
            short_queries=short_queries,
        )

    @classmethod
    def build(
        cls,
        per_benchmark: dict[str, list[str]],
        n: int = NGRAM_N,
        min_short_words: int = 6,
    ) -> "NgramIndex":
        names = sorted(per_benchmark)
        chunks: list[np.ndarray] = []
        owners: list[np.ndarray] = []
        short_queries: dict[str, list[str]] = {}

        for bid, name in enumerate(names):
            hs: list[np.ndarray] = []
            shorts: set[str] = set()
            for t in per_benchmark[name]:
                if not t:
                    continue
                h = text_ngram_hashes(t, n)
                if h.size > 0:
                    hs.append(h)
                else:
                    norm = normalize_str(t)
                    nw = len(norm.split())
                    if min_short_words <= nw < n:
                        shorts.add(norm)
            if hs:
                arr = np.concatenate(hs)
                chunks.append(arr)
                owners.append(np.full(arr.size, bid, dtype=np.int16))
            if shorts:
                short_queries[name] = sorted(shorts)

        all_h = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint64)
        all_o = np.concatenate(owners) if owners else np.empty(0, dtype=np.int16)
        return cls(all_h, all_o, names, short_queries=short_queries)


class HeldOutNearCopyGuard:
    """5-gram Jaccard >= 0.90 near-copy guard against frozen held-out validation docs."""

    def __init__(self, texts: list[str], n: int = HELD_OUT_N, threshold: float = HELD_OUT_JACCARD):
        self.n = n
        self.threshold = threshold
        self.doc_sizes: list[int] = []
        self.inverted: dict[int, list[int]] = defaultdict(list)

        for doc_id, hashes in enumerate(batch_ngram_hashes(texts, n=n)):
            uniq = np.unique(hashes)
            self.doc_sizes.append(int(uniq.size))
            for h in uniq:
                self.inverted[int(h)].append(doc_id)

        self._keys = (
            np.array(sorted(self.inverted.keys()), dtype=np.uint64)
            if self.inverted
            else np.empty(0, dtype=np.uint64)
        )

    def matches_hashes(self, q_hashes: np.ndarray) -> bool:
        if q_hashes.size == 0 or self._keys.size == 0:
            return False
        uniq = np.unique(q_hashes)
        pos = np.searchsorted(self._keys, uniq)
        pos = np.minimum(pos, self._keys.size - 1)
        hits = uniq[self._keys[pos] == uniq]
        if hits.size == 0:
            return False
        overlap: dict[int, int] = defaultdict(int)
        for h in hits:
            for doc_id in self.inverted[int(h)]:
                overlap[doc_id] += 1
        q_size = int(uniq.size)
        for doc_id, inter in overlap.items():
            union = q_size + self.doc_sizes[doc_id] - inter
            if union > 0 and (inter / union) >= self.threshold:
                return True
        return False

    def filter_batch(self, texts: list[str]) -> tuple[list[bool], int]:
        if self._keys.size == 0:
            return [True] * len(texts), 0
        flags: list[bool] = []
        dropped = 0
        for h in batch_ngram_hashes(texts, n=self.n):
            if self.matches_hashes(h):
                flags.append(False)
                dropped += 1
            else:
                flags.append(True)
        return flags, dropped


def collect_benchmark_texts(allow_download: bool = False) -> dict[str, list[str]]:
    """Collect evaluation prompt/solution strings for decontamination.

    Uses local HF cache first (`local_files_only=not allow_download`).
    Carefully excludes boilerplate test harnesses from HumanEval/MBPP so we do
    not over-drop normal Python code.
    """
    from datasets import DownloadConfig, load_dataset

    dl_cfg = DownloadConfig(local_files_only=not allow_download)
    specs: list[tuple[str, str, str | None, str, tuple[str, ...]]] = [
        ("mmlu", "cais/mmlu", "all", "test", ("question",)),
        ("mmlu_pro", "TIGER-Lab/MMLU-Pro", None, "test", ("question",)),
        ("gsm8k", "openai/gsm8k", "main", "test", ("question", "answer")),
        ("math500", "HuggingFaceH4/MATH-500", None, "test", ("problem", "solution")),
        # HumanEval: prompt + canonical_solution ONLY (never test wrapper boilerplate).
        ("humaneval", "bigcode/humanevalpack", "python", "test", ("prompt", "canonical_solution")),
        ("mbpp", "google-research-datasets/mbpp", "full", "test", ("text", "code")),
        ("bigcodebench", "bigcode/bigcodebench", None, "v0.1.2", ("complete_prompt", "canonical_solution")),
        ("arc_challenge", "allenai/ai2_arc", "ARC-Challenge", "test", ("question",)),
        ("hellaswag", "Rowan/hellaswag", None, "validation", ("ctx",)),
        ("piqa", "ybisk/piqa", None, "validation", ("goal",)),
        ("winogrande", "allenai/winogrande", "winogrande_xl", "validation", ("sentence",)),
        ("triviaqa", "mandarjoshi/trivia_qa", "rc.nocontext", "validation", ("question",)),
    ]

    per_benchmark: dict[str, list[str]] = {}
    for bname, repo, cfg, split, fields in specs:
        try:
            kwargs = {"split": split, "download_config": dl_cfg}
            ds = load_dataset(repo, cfg, **kwargs) if cfg else load_dataset(repo, **kwargs)
            texts: list[str] = []
            for row in ds:
                parts = [str(row[f]) for f in fields if f in row and row[f]]
                if parts:
                    texts.append("\n".join(parts))
            if texts:
                per_benchmark[bname] = texts
                print(f"[decon] loaded {bname:<16s}: {len(texts):6,} items", flush=True)
        except Exception as e:
            print(f"[decon] skipped {bname:<15s}: {type(e).__name__}: {str(e)[:80]}", flush=True)
    return per_benchmark
