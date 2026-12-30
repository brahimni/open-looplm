"""Domain-mixture specifications and worker/rank-safe streaming shard loader.

Storing clean pretokenized uint16 shards by domain (`data/tokens/<domain>/*.npy`)
allows running our Chinchilla scaling sweep, all 3 distinct 1B data-mix copies,
and Stage-2 'Closing the Loop' mid-training annealing from ONE shared 50B-100B
clean token pool with ZERO duplicate shard copies on disk.
"""

from __future__ import annotations

import glob
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, IterableDataset, get_worker_info


@dataclass(frozen=True)
class DataMixSpec:
    name: str
    description: str
    weights: dict[str, float]

    def normalized_weights(self, available_domains: set[str] | None = None) -> dict[str, float]:
        w = {
            k: float(v)
            for k, v in self.weights.items()
            if v > 0.0 and (available_domains is None or k in available_domains)
        }
        total = sum(w.values())
        if total <= 0.0:
            raise ValueError(
                f"Mix {self.name!r} has zero positive weight over available domains {available_domains}"
            )
        return {k: v / total for k, v in w.items()}


# Canonical data mixes for Step 3 (Chinchilla sweep) and Step 4 (3x 1B copies + Stage-2 annealing).
DATA_MIXES: dict[str, DataMixSpec] = {
    "mix_a_marin_balanced": DataMixSpec(
        name="mix_a_marin_balanced",
        description="Marin-style balanced web + educational + PDF + math + code mix (default sweep & Copy 1).",
        weights={
            "atlantic_cc": 0.25,
            "fineweb_edu": 0.22,
            "finepdfs_edu": 0.15,
            "dclm_web": 0.10,
            "math": 0.12,
            "code": 0.10,
            "cosmopedia": 0.06,
        },
    ),
    "mix_b_reasoning_heavy": DataMixSpec(
        name="mix_b_reasoning_heavy",
        description="Math + code reasoning-heavy mix (1B Copy 2; targets latent-reasoning leverage in LoopLM).",
        weights={
            "atlantic_cc": 0.15,
            "fineweb_edu": 0.18,
            "finepdfs_edu": 0.15,
            "dclm_web": 0.05,
            "math": 0.22,
            "code": 0.20,
            "cosmopedia": 0.05,
        },
    ),
    "mix_c_knowledge_textbook": DataMixSpec(
        name="mix_c_knowledge_textbook",
        description="Textbook + educational PDF knowledge-dense mix (1B Copy 3; tests knowledge-vs-reasoning tradeoff).",
        weights={
            "atlantic_cc": 0.15,
            "fineweb_edu": 0.28,
            "finepdfs_edu": 0.25,
            "dclm_web": 0.05,
            "math": 0.10,
            "code": 0.07,
            "cosmopedia": 0.10,
        },
    ),
    "stage2_midtrain_anneal": DataMixSpec(
        name="stage2_midtrain_anneal",
        description="Closing-the-Loop Stage-2 high-signal annealing & long-context mix (final 10-15% of tokens).",
        weights={
            "finepdfs_edu": 0.30,
            "math": 0.25,
            "code": 0.20,
            "cosmopedia": 0.15,
            "fineweb_edu": 0.10,
        },
    ),
}


def get_mix_spec(name_or_path: str) -> DataMixSpec:
    """Resolve a built-in mix name or load a JSON mix file."""
    if name_or_path in DATA_MIXES:
        return DATA_MIXES[name_or_path]
    p = Path(name_or_path)
    if p.is_file():
        d = json.loads(p.read_text(encoding="utf-8"))
        return DataMixSpec(
            name=d.get("name", p.stem),
            description=d.get("description", ""),
            weights={str(k): float(v) for k, v in d["weights"].items()},
        )
    raise KeyError(
        f"Unknown data mix {name_or_path!r}. Built-in: {sorted(DATA_MIXES)} or path to JSON."
    )


def _partition_for_rank_and_worker(items: list[str]) -> tuple[list[str], int]:
    """Deterministically partition shards across DDP ranks AND DataLoader workers."""
    rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
    world = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1

    worker_info = get_worker_info()
    worker_id = worker_info.id if worker_info is not None else 0
    num_workers = worker_info.num_workers if worker_info is not None else 1

    global_slot = rank * num_workers + worker_id
    total_slots = world * num_workers

    if len(items) >= total_slots:
        mine = items[global_slot::total_slots]
    else:
        # When fewer shards than workers exist (e.g., small unit tests), every worker gets
        # at least one shard with distinct stride offset in the chunk stream instead of starving.
        mine = [items[global_slot % len(items)]]
    return mine, global_slot


class _DomainShardStream:
    """Infinite cycling chunk iterator over one domain's uint16 .npy shards.

    Supports O(num_shards) exact chunk fast-forwarding via `start_chunk` using
    only `.npy` header shapes (no disk data reads) for seamless `--resume-from`.
    """

    def __init__(
        self,
        shards: list[str],
        chunk_len: int,
        seed: int,
        shuffle: bool = True,
        start_chunk: int = 0,
    ):
        self.shards = list(shards)
        self.chunk_len = chunk_len
        self.seed = seed
        self.shuffle = shuffle
        self.start_chunk = max(0, int(start_chunk))
        self.epoch = 0
        self._iter = self._generator()

    def _generator(self):
        skip_toks = 0
        sizes: dict[str, int] = {}
        if self.start_chunk > 0:
            sizes = {p: int(np.load(p, mmap_mode="r").size) for p in self.shards}
            chunks_per_epoch = sum(sizes.values()) // self.chunk_len
            if chunks_per_epoch <= 0:
                raise ValueError(
                    f"Shard stream has fewer than chunk_len={self.chunk_len} total tokens"
                )
            self.epoch = self.start_chunk // chunks_per_epoch
            rem_chunks = self.start_chunk % chunks_per_epoch
            skip_toks = rem_chunks * self.chunk_len

        while True:
            order = list(self.shards)
            if self.shuffle:
                rng = random.Random(self.seed + self.epoch * 1_000_003)
                rng.shuffle(order)
            self.epoch += 1

            remainder = np.empty(0, dtype=np.uint16)
            for path in order:
                if skip_toks > 0:
                    sz = sizes.get(path)
                    if sz is None:
                        sz = int(np.load(path, mmap_mode="r").size)
                    if skip_toks >= sz:
                        skip_toks -= sz
                        continue
                    arr = np.load(path, mmap_mode="r")
                    if arr.ndim != 1:
                        arr = arr.reshape(-1)
                    offset = skip_toks
                    skip_toks = 0
                else:
                    arr = np.load(path, mmap_mode="r")
                    if arr.ndim != 1:
                        arr = arr.reshape(-1)
                    if remainder.size > 0:
                        need = self.chunk_len - remainder.size
                        if arr.size >= need:
                            first = np.concatenate([remainder, np.asarray(arr[:need], dtype=np.uint16)])
                            yield torch.from_numpy(first.astype(np.int64))
                            offset = need
                            remainder = np.empty(0, dtype=np.uint16)
                        else:
                            remainder = np.concatenate([remainder, np.asarray(arr, dtype=np.uint16)])
                            continue
                    else:
                        offset = 0

                n_full = (arr.size - offset) // self.chunk_len
                for i in range(n_full):
                    lo = offset + i * self.chunk_len
                    chunk = np.asarray(arr[lo : lo + self.chunk_len], dtype=np.int64)
                    yield torch.from_numpy(chunk)

                tail_start = offset + n_full * self.chunk_len
                if tail_start < arr.size:
                    remainder = np.asarray(arr[tail_start:], dtype=np.uint16).copy()

    def next_chunk(self) -> torch.Tensor:
        return next(self._iter)


class MixedPreTokenizedDataset(IterableDataset):
    """Rank- and worker-disjoint weighted multi-domain streaming uint16 dataset.

    Pass `shard_manifest` (a frozen JSON mapping domain -> sorted shard paths) to
    guarantee identical token streams across arms even if corpus ingestion later adds shards.
    """

    def __init__(
        self,
        tokens_root: str | Path,
        mix: str | DataMixSpec = "mix_a_marin_balanced",
        seq_len: int = 2048,
        shuffle_shards: bool = True,
        seed: int = 42,
        shard_manifest: str | Path | None = None,
        skip_batches_per_rank: int = 0,
        micro_batch_size: int = 1,
    ):
        self.tokens_root = Path(tokens_root)
        self.mix_spec = get_mix_spec(mix) if isinstance(mix, str) else mix
        self.seq_len = seq_len
        self.chunk_len = seq_len + 1
        self.shuffle_shards = shuffle_shards
        self.seed = seed
        self.shard_manifest = str(shard_manifest) if shard_manifest is not None else None
        self.skip_batches_per_rank = max(0, int(skip_batches_per_rank))
        self.micro_batch_size = max(1, int(micro_batch_size))

        self.domain_shards: dict[str, list[str]] = {}
        if shard_manifest is not None:
            manifest_data = json.loads(Path(shard_manifest).read_text(encoding="utf-8"))
            dom_map = manifest_data.get("domains", manifest_data)
            for domain in sorted(self.mix_spec.weights):
                raw_list = dom_map.get(domain, [])
                resolved: list[str] = []
                for p in raw_list:
                    pp = Path(p)
                    if not pp.is_absolute():
                        pp = self.tokens_root / pp
                    if not pp.is_file():
                        raise FileNotFoundError(
                            f"Pinned shard manifest {shard_manifest} references missing file: {pp}"
                        )
                    resolved.append(str(pp))
                if resolved:
                    self.domain_shards[domain] = resolved
            if not self.domain_shards:
                raise ValueError(
                    f"Pinned shard manifest {shard_manifest} had zero matching domains for mix {self.mix_spec.name!r}"
                )
            self.weights = self.mix_spec.normalized_weights(set(self.domain_shards.keys()))
        else:
            for domain in sorted(self.mix_spec.weights):
                d_dir = self.tokens_root / domain
                shards = sorted(glob.glob(str(d_dir / "*.npy")))
                if shards:
                    self.domain_shards[domain] = shards

            if not self.domain_shards:
                # Fallback: flat directory of *.npy shards treated as a single domain.
                flat = sorted(glob.glob(str(self.tokens_root / "*.npy")))
                if not flat:
                    raise FileNotFoundError(f"No domain or flat .npy shards found under {self.tokens_root}")
                self.domain_shards = {"default": flat}
                self.weights = {"default": 1.0}
            else:
                self.weights = self.mix_spec.normalized_weights(set(self.domain_shards.keys()))

    @property
    def total_tokens(self) -> int:
        total_bytes = 0
        for shards in self.domain_shards.values():
            for p in shards:
                total_bytes += max(0, Path(p).stat().st_size - 128)
        return total_bytes // 2

    def __iter__(self):
        domains = sorted(self.weights.keys())
        probs = [self.weights[d] for d in domains]

        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1

        # Partition shards first so we know `slot_id` for the deterministic RNG.
        partitioned: dict[str, list[str]] = {}
        slot_id = 0
        for d in domains:
            mine, slot_id = _partition_for_rank_and_worker(self.domain_shards[d])
            partitioned[d] = mine

        rng = random.Random(self.seed + slot_id * 7919)
        skip_per_domain: dict[str, int] = {d: 0 for d in domains}
        if self.skip_batches_per_rank > 0:
            worker_batches = self.skip_batches_per_rank // num_workers + (
                1 if worker_id < (self.skip_batches_per_rank % num_workers) else 0
            )
            rem_chunks = worker_batches * self.micro_batch_size
            while rem_chunks > 0:
                block = min(rem_chunks, 100_000)
                for chosen in rng.choices(domains, weights=probs, k=block):
                    skip_per_domain[chosen] += 1
                rem_chunks -= block

        streams: dict[str, _DomainShardStream] = {}
        for idx, d in enumerate(domains):
            streams[d] = _DomainShardStream(
                shards=partitioned[d],
                chunk_len=self.chunk_len,
                seed=self.seed + slot_id * 997 + idx * 31,
                shuffle=self.shuffle_shards,
                start_chunk=skip_per_domain[d],
            )

        while True:
            chosen = rng.choices(domains, weights=probs, k=1)[0]
            yield streams[chosen].next_chunk()


def make_mixed_dataloader(
    tokens_root: str | Path,
    mix: str | DataMixSpec = "mix_a_marin_balanced",
    seq_len: int = 2048,
    micro_batch_size: int = 4,
    num_workers: int = 2,
    seed: int = 42,
    shard_manifest: str | Path | None = None,
    skip_batches_per_rank: int = 0,
) -> DataLoader:
    """Create a multi-domain, rank+worker-disjoint DataLoader over uint16 .npy shards."""
    ds = MixedPreTokenizedDataset(
        tokens_root=tokens_root,
        mix=mix,
        seq_len=seq_len,
        seed=seed,
        shard_manifest=shard_manifest,
        skip_batches_per_rank=skip_batches_per_rank,
        micro_batch_size=micro_batch_size,
    )
    dom_str = ", ".join(f"{k}={v:.0%}" for k, v in sorted(ds.weights.items()))
    man_str = f" | manifest={Path(shard_manifest).name}" if shard_manifest else ""
    skip_str = f" | skip_batches={skip_batches_per_rank}" if skip_batches_per_rank > 0 else ""
    print(
        f"Mixed corpus [{ds.mix_spec.name}]: ~{ds.total_tokens / 1e9:.2f}B pool tokens | "
        f"weights=({dom_str}) | seq_len={seq_len} | micro_batch={micro_batch_size} | seed={seed}{man_str}{skip_str}",
        flush=True,
    )
    return DataLoader(
        ds,
        batch_size=micro_batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
