"""Train and verify a clean 49,152-vocab byte-level BPE tokenizer for LoopLM.

Design choices (matched to ByteDance Ouro-1.4B / SmolLM2 for fair BPB & TPP comparison):
  - Exact vocab_size = 49,152 (< 65,535 so pretokenized shards store cleanly in uint16).
  - Llama-3 / GPT-4o style regex pre-tokenizer: splits digits into 1-3 digit chunks
    (strong arithmetic/math generalization), preserves Python indentation runs,
    handles contractions, and uses ByteLevel alphabet fallback (zero <unk> tokens,
    bit-exact UTF-8 round-trip).
  - Special token IDs 0..31 match Ouro's convention (ID 0 = <|endoftext|>,
    <|im_start|>, <|im_end|>, <think>, </think>, plus pad, chat roles, tool-call,
    code/FIM, and reserved future alignment slots).
  - Exports a standard HuggingFace PreTrainedTokenizerFast directory usable
    directly with AutoTokenizer.from_pretrained(...), lm-eval, and vLLM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast

DEFAULT_VOCAB_SIZE = 49_152

# Llama-3 / GPT-4o style regex: isolates 1-3 digit numbers, contractions, words,
# punctuation, newlines, and indentation runs before ByteLevel encoding.
LLAMA3_PRETOKENIZER_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# 32 reserved special tokens at fixed IDs 0..31 (Ouro-compatible ID 0..4).
SPECIAL_TOKENS: list[str] = [
    "<|endoftext|>",            # 0  (BOS / EOS document separator, matches Ouro-1.4B)
    "<|im_start|>",             # 1  (ChatML turn start)
    "<|im_end|>",               # 2  (ChatML turn end)
    "<think>",                  # 3  (Latent / explicit reasoning start)
    "</think>",                 # 4  (Latent / explicit reasoning end)
    "<|pad|>",                  # 5  (Padding)
    "<|system|>",               # 6
    "<|user|>",                 # 7
    "<|assistant|>",            # 8
    "<|tool_call|>",            # 9
    "<|tool_response|>",        # 10
    "<file_sep>",               # 11 (Code / multi-file context)
    "<filename>",               # 12
    "<fim_prefix>",             # 13 (Fill-in-the-middle)
    "<fim_middle>",             # 14
    "<fim_suffix>",             # 15
    "<repo_name>",              # 16
    "<jupyter_start>",          # 17
    "<jupyter_text>",           # 18
    *[f"<|reserved_special_token_{i}|>" for i in range(13)],  # 19..31
]

DEFAULT_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)

# Diverse probe strings for exact round-trip & fertility auditing.
_VERIFICATION_PROBES: dict[str, str] = {
    "prose": (
        "The quick brown fox jumps over 123,456 lazy dogs! "
        "It's a well-tested benchmark—including em-dashes, quotes \"like this\", "
        "and scientific notation like 3.14159e-05."
    ),
    "math": (
        "For all $n \\ge 1$, let $S_n = \\sum_{k=1}^{n} \\frac{1}{k^2}$. "
        "Then $\\lim_{n \\to \\infty} S_n = \\frac{\\pi^2}{6} \\approx 1.6449340668$."
    ),
    "code": (
        "def fib(n: int) -> list[int]:\n"
        "    a, b = 0, 1\n"
        "    out = []\n"
        "    for _ in range(n):\n"
        "        out.append(a)\n"
        "        a, b = b, a + b\n"
        "    return out\n"
    ),
    "unicode": "Café naïve résumé — Δx → 0, ∀x ∈ ℝ, 東京, القاهرة, 🚀",
    "whitespace": "    indented\n\t\ttabs\n\n\nmultiple   spaces  ",
}


@dataclass
class TokenizerVerificationReport:
    vocab_size: int
    expected_vocab_size: int
    special_token_ids: dict[str, int]
    roundtrip_passed: bool
    failed_probes: list[str]
    special_tokens_atomic: bool
    bytes_per_token_by_probe: dict[str, float]
    overall_bytes_per_token: float
    tokenizer_json_sha256: str


def build_base_tokenizer() -> Tokenizer:
    """Create an untrained byte-level BPE Tokenizer with Llama-3 pre-tokenization."""
    tok = Tokenizer(models.BPE(byte_fallback=False))
    # NFC normalizer keeps Unicode canonical without destroying case, math, or code whitespace.
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                pattern=Regex(LLAMA3_PRETOKENIZER_REGEX),
                behavior="isolated",
                invert=False,
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    return tok


def iter_text_batches(
    texts: Iterable[str],
    batch_size: int = 1024,
    max_bytes: int | None = None,
    max_doc_chars: int = 65_536,
) -> Iterator[list[str]]:
    """Yield bounded batches of UTF-8 text up to `max_bytes` total."""
    buf: list[str] = []
    seen_bytes = 0
    for text in texts:
        if not text:
            continue
        if len(text) > max_doc_chars:
            text = text[:max_doc_chars]
        b = len(text.encode("utf-8"))
        if max_bytes is not None and seen_bytes >= max_bytes:
            break
        seen_bytes += b
        buf.append(text)
        if len(buf) >= batch_size:
            yield buf
            buf = []
    if buf:
        yield buf


def train_bpe_tokenizer(
    texts: Iterable[str],
    output_dir: str | Path,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    min_frequency: int = 2,
    max_bytes: int | None = None,
    batch_size: int = 1024,
    show_progress: bool = True,
    metadata: dict | None = None,
) -> tuple[PreTrainedTokenizerFast, TokenizerVerificationReport]:
    """Train a clean byte-level BPE tokenizer and save as HuggingFace PreTrainedTokenizerFast."""
    if vocab_size > 65_535:
        raise ValueError(f"vocab_size={vocab_size} exceeds uint16 max (65535)")
    if vocab_size < len(SPECIAL_TOKENS) + 256:
        raise ValueError(f"vocab_size={vocab_size} too small for special tokens + 256 byte alphabet")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    tok = build_base_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=show_progress,
    )

    doc_count = 0
    total_bytes = 0

    def _tracked_batches() -> Iterator[list[str]]:
        nonlocal doc_count, total_bytes
        for batch in iter_text_batches(texts, batch_size=batch_size, max_bytes=max_bytes):
            doc_count += len(batch)
            total_bytes += sum(len(t.encode("utf-8")) for t in batch)
            yield batch

    tok.train_from_iterator(_tracked_batches(), trainer=trainer)
    elapsed_s = time.perf_counter() - t0

    # Save raw tokenizer.json first, then wrap with PreTrainedTokenizerFast so
    # transformers writes clean tokenizer_config.json + special_tokens_map.json.
    tok_json_path = output_dir / "tokenizer.json"
    tok.save(str(tok_json_path))

    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        pad_token="<|pad|>",
        unk_token=None,
        clean_up_tokenization_spaces=False,
        model_max_length=65_536,
        additional_special_tokens=[
            t for t in SPECIAL_TOKENS if t not in ("<|endoftext|>", "<|pad|>")
        ],
    )
    hf_tok.chat_template = DEFAULT_CHAT_TEMPLATE
    hf_tok.save_pretrained(str(output_dir))

    # Reload from disk to guarantee serialized artifacts load cleanly.
    reloaded = PreTrainedTokenizerFast.from_pretrained(str(output_dir))
    report = verify_tokenizer(reloaded, expected_vocab_size=vocab_size, tokenizer_dir=output_dir)

    manifest = {
        "vocab_size": len(reloaded),
        "target_vocab_size": vocab_size,
        "min_frequency": min_frequency,
        "docs_seen": doc_count,
        "bytes_seen": total_bytes,
        "elapsed_seconds": round(elapsed_s, 2),
        "pretokenizer_regex": LLAMA3_PRETOKENIZER_REGEX,
        "special_tokens": SPECIAL_TOKENS,
        "verification": asdict(report),
        "extra_metadata": metadata or {},
    }
    (output_dir / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return reloaded, report


def verify_tokenizer(
    tokenizer: PreTrainedTokenizerFast,
    expected_vocab_size: int = DEFAULT_VOCAB_SIZE,
    tokenizer_dir: str | Path | None = None,
    extra_probes: dict[str, str] | None = None,
) -> TokenizerVerificationReport:
    """Verify exact vocab size, atomic special tokens, UTF-8 round-trip, and compression."""
    probes = dict(_VERIFICATION_PROBES)
    if extra_probes:
        probes.update(extra_probes)

    failed_probes: list[str] = []
    bpt: dict[str, float] = {}
    total_b = 0
    total_t = 0

    for name, text in probes.items():
        ids = tokenizer.encode(text, add_special_tokens=False)
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        # NFC normalization preserves exact equivalence on NFC strings.
        import unicodedata
        if decoded != unicodedata.normalize("NFC", text):
            failed_probes.append(name)
        nb = len(text.encode("utf-8"))
        nt = max(1, len(ids))
        bpt[name] = round(nb / nt, 4)
        total_b += nb
        total_t += nt

    special_ids: dict[str, int] = {}
    atomic_ok = True
    for expected_idx, sp in enumerate(SPECIAL_TOKENS):
        tid = tokenizer.convert_tokens_to_ids(sp)
        special_ids[sp] = int(tid)
        if tid != expected_idx:
            atomic_ok = False
        enc = tokenizer.encode(sp, add_special_tokens=False)
        if enc != [expected_idx]:
            atomic_ok = False

    # Also verify a chat + think template round-trips special tokens atomically.
    chat_sample = "<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n<think>4</think>4<|im_end|>"
    chat_ids = tokenizer.encode(chat_sample, add_special_tokens=False)
    for req_id in (1, 2, 3, 4):
        if req_id not in chat_ids:
            atomic_ok = False

    sha = ""
    if tokenizer_dir is not None:
        p = Path(tokenizer_dir) / "tokenizer.json"
        if p.is_file():
            sha = hashlib.sha256(p.read_bytes()).hexdigest()

    return TokenizerVerificationReport(
        vocab_size=len(tokenizer),
        expected_vocab_size=expected_vocab_size,
        special_token_ids=special_ids,
        roundtrip_passed=len(failed_probes) == 0,
        failed_probes=failed_probes,
        special_tokens_atomic=atomic_ok,
        bytes_per_token_by_probe=bpt,
        overall_bytes_per_token=round(total_b / max(1, total_t), 4),
        tokenizer_json_sha256=sha,
    )


def _iter_input_files(paths: list[Path], text_field: str = "text") -> Iterator[str]:
    """Stream text documents from .jsonl, .txt, or .parquet files."""
    import pyarrow.parquet as pq

    for p in paths:
        if p.suffix == ".parquet":
            pf = pq.ParquetFile(p)
            for batch in pf.iter_batches(batch_size=2048, columns=[text_field]):
                for val in batch.column(0).to_pylist():
                    if isinstance(val, str) and val:
                        yield val
        elif p.suffix == ".jsonl":
            with p.open("r", encoding="utf-8", newline="\n") as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    val = obj.get(text_field, "")
                    if isinstance(val, str) and val:
                        yield val
        else:
            with p.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.strip():
                        yield line


def main() -> None:
    parser = argparse.ArgumentParser(description="Train clean 49,152-vocab BPE tokenizer for LoopLM")
    parser.add_argument("--input", nargs="+", required=True, help="Clean .jsonl/.parquet/.txt files or directories")
    parser.add_argument("--output-dir", required=True, help="Output directory for tokenizer artifacts")
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--max-gb", type=float, default=2.0, help="Cap UTF-8 training bytes (GB)")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--compare-tokenizer", default=None, help="Optional reference HF tokenizer ID/path for fertility comparison")
    args = parser.parse_args()

    files: list[Path] = []
    for raw in args.input:
        p = Path(raw)
        if p.is_dir():
            files.extend(sorted(p.rglob("*.jsonl")))
            files.extend(sorted(p.rglob("*.parquet")))
            files.extend(sorted(p.rglob("*.txt")))
        elif p.is_file():
            files.append(p)
    if not files:
        raise FileNotFoundError(f"No input files found in {args.input}")

    tok, report = train_bpe_tokenizer(
        texts=_iter_input_files(files, text_field=args.text_field),
        output_dir=args.output_dir,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        max_bytes=int(args.max_gb * (1024**3)),
        metadata={"input_files": [str(f) for f in files[:50]], "num_input_files": len(files)},
    )
    print(json.dumps(asdict(report), indent=2))
    if not report.roundtrip_passed or not report.special_tokens_atomic:
        raise SystemExit("Tokenizer verification FAILED")

    if args.compare_tokenizer:
        from transformers import AutoTokenizer
        ref = AutoTokenizer.from_pretrained(args.compare_tokenizer)
        print(f"\n=== Fertility Comparison vs {args.compare_tokenizer} ===")
        for name, text in _VERIFICATION_PROBES.items():
            ours_n = len(tok.encode(text, add_special_tokens=False))
            ref_n = len(ref.encode(text, add_special_tokens=False))
            nb = len(text.encode("utf-8"))
            print(
                f"  {name:<12s}: ours={ours_n:3d} tok ({nb/ours_n:.2f} B/tok) | "
                f"ref={ref_n:3d} tok ({nb/ref_n:.2f} B/tok)"
            )


if __name__ == "__main__":
    main()
