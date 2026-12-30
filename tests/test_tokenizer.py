"""Unit tests for custom clean BPE tokenizer training & verification."""

from __future__ import annotations

import json
from pathlib import Path

from transformers import AutoTokenizer

from src.tokenizer.train_bpe import (
    SPECIAL_TOKENS,
    train_bpe_tokenizer,
    verify_tokenizer,
)


def _synthetic_corpus() -> list[str]:
    base_docs = [
        (
            "In mathematics, the Riemann zeta function is defined for complex s with "
            "real part greater than 1 as sum_{n=1}^{infty} 1/n^s. For s=2, this equals pi^2/6 ≈ 1.644934."
        ),
        (
            "def quicksort(arr: list[int]) -> list[int]:\n"
            "    if len(arr) <= 1:\n"
            "        return arr\n"
            "    pivot = arr[len(arr) // 2]\n"
            "    left = [x for x in arr if x < pivot]\n"
            "    mid = [x for x in arr if x == pivot]\n"
            "    right = [x for x in arr if x > pivot]\n"
            "    return quicksort(left) + mid + quicksort(right)\n"
        ),
        (
            "Loop language models reuse a shared transformer core for T recurrent steps, "
            "enabling latent iterative reasoning without expanding parameter count. "
            "Numbers like 123456789 and 2026 are split into 1-3 digit chunks."
        ),
        (
            "Multilingual & unicode check: Café résumé naïve — ∀x ∈ ℝ, Δx → 0, 東京, 🚀."
        ),
    ]
    return base_docs * 200


def test_train_bpe_roundtrip_special_tokens_and_reload(tmp_path: Path):
    out_dir = tmp_path / "tok"
    target_vocab = 1024
    tok, report = train_bpe_tokenizer(
        texts=_synthetic_corpus(),
        output_dir=out_dir,
        vocab_size=target_vocab,
        min_frequency=2,
        show_progress=False,
        metadata={"test": True},
    )

    assert report.roundtrip_passed, f"Failed probes: {report.failed_probes}"
    assert report.special_tokens_atomic
    assert report.vocab_size <= target_vocab
    assert tok.bos_token_id == 0
    assert tok.eos_token_id == 0
    assert tok.pad_token_id == SPECIAL_TOKENS.index("<|pad|>")
    assert tok.convert_tokens_to_ids("<think>") == 3
    assert tok.convert_tokens_to_ids("</think>") == 4

    # Verify numbers split cleanly into <=3 digit chunks (Llama-3 digit splitting)
    num_tokens = tok.tokenize("987654321")
    for t in num_tokens:
        digits = "".join(ch for ch in t if ch.isdigit())
        assert len(digits) <= 3, f"Digit chunk too long: {t!r} in {num_tokens}"

    # Reload via standard AutoTokenizer.from_pretrained
    reloaded = AutoTokenizer.from_pretrained(str(out_dir))
    r2 = verify_tokenizer(reloaded, expected_vocab_size=target_vocab, tokenizer_dir=out_dir)
    assert r2.roundtrip_passed
    assert r2.special_tokens_atomic
    assert r2.tokenizer_json_sha256 == report.tokenizer_json_sha256

    manifest = json.loads((out_dir / "training_manifest.json").read_text(encoding="utf-8"))
    assert manifest["extra_metadata"]["test"] is True
    assert manifest["docs_seen"] == 800

    # Chat template renders cleanly with atomic special tokens
    rendered = reloaded.apply_chat_template(
        [{"role": "user", "content": "Solve 12 + 34."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    assert "<|im_start|>user\nSolve 12 + 34.<|im_end|>\n<|im_start|>assistant\n" == rendered
