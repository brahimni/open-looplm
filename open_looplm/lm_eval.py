"""Standalone `lm-evaluation-harness` adapter for `open_looplm.LoopLM`.

Supports arbitrary recurrent depth (`num_steps`), Q-Exit adaptive halting
(`q_exit_threshold`), and Ouro §5.4.2 KV cache compression (`kv_cache_mode`),
with lazy import of `lm_eval` so core training/eval never requires it installed.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from .checkpoint import load_checkpoint_model
from .model import LoopLM

try:
    from lm_eval.api.model import LM as _LMBase
except ImportError:  # pragma: no cover - optional dependency
    class _LMBase:  # type: ignore[no-redef]
        def __init__(self) -> None:
            pass


class OpenLoopLMEval(_LMBase):
    """`lm-evaluation-harness` wrapper around `open_looplm.LoopLM`."""

    def __init__(
        self,
        model: LoopLM,
        tokenizer,
        *,
        num_steps: int | None = None,
        q_exit_threshold: float | None = None,
        kv_cache_mode: str = "full",
        batch_size: int = 8,
        max_length: int | None = None,
        max_gen_toks: int = 256,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.device = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
        self.dtype = dtype if self.device.type == "cuda" else torch.float32
        self.model = model.to(device=self.device, dtype=self.dtype).eval()
        self.tokenizer = tokenizer
        self.num_steps = num_steps or model.config.max_recurrent_steps
        self.q_exit_threshold = q_exit_threshold
        self.kv_cache_mode = kv_cache_mode
        self._batch_size = max(1, int(batch_size))
        self._max_length = max_length or model.config.max_seq_len
        self._max_gen_toks = max_gen_toks

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        tokenizer_path: str | Path,
        **kwargs,
    ) -> "OpenLoopLMEval":
        device = kwargs.get("device", "cuda")
        dtype = kwargs.get("dtype", torch.bfloat16)
        model, _ = load_checkpoint_model(checkpoint_path, device=device, dtype=dtype, use_fp8=False)
        tok = AutoTokenizer.from_pretrained(str(tokenizer_path))
        return cls(model, tok, **kwargs)

    @property
    def eot_token_id(self) -> int:
        if self.tokenizer.eos_token_id is not None:
            return int(self.tokenizer.eos_token_id)
        if self.tokenizer.bos_token_id is not None:
            return int(self.tokenizer.bos_token_id)
        return 0

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def max_gen_toks(self) -> int:
        return self._max_gen_toks

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def tok_encode(self, string: str, **kwargs) -> list[int]:
        return self.tokenizer.encode(string, add_special_tokens=False)

    def tok_decode(self, tokens: list[int], **kwargs) -> str:
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    @torch.no_grad()
    def _score_logprobs(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute log-probabilities `[B, S, V]` at the selected recurrent step (or Q-Exit)."""
        amp_on = self.device.type == "cuda" and self.dtype == torch.bfloat16
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
            out = self.model(input_ids, num_steps=self.num_steps, compute_logits=True)
        assert out.logits is not None
        if self.q_exit_threshold is None or len(out.logits) == 1:
            return F.log_softmax(out.logits[-1].float(), dim=-1)

        # Token-wise Q-Exit selection over the parallel prefill steps
        bsz, seq_len = input_ids.shape
        surv = torch.ones((bsz, seq_len), dtype=torch.float32, device=input_ids.device)
        cdf = torch.zeros_like(surv)
        exited = torch.zeros((bsz, seq_len), dtype=torch.bool, device=input_ids.device)
        chosen_logits = out.logits[-1].float().clone()
        for idx in range(len(out.logits) - 1):
            lam = out.exit_lambdas[idx].float()
            cdf = cdf + lam * surv
            surv = surv * (1.0 - lam)
            hit = (~exited) & (cdf >= self.q_exit_threshold)
            if bool(hit.any().item()):
                chosen_logits[hit] = out.logits[idx].float()[hit]
                exited = exited | hit
        return F.log_softmax(chosen_logits, dim=-1)

    @torch.no_grad()
    def loglikelihood(self, requests) -> list[tuple[float, bool]]:
        results: list[tuple[float, bool]] = []
        for req in requests:
            ctx_str, cont_str = req.args
            ctx_ids = self.tok_encode(ctx_str) if ctx_str else [self.eot_token_id]
            cont_ids = self.tok_encode(cont_str)
            if not cont_ids:
                results.append((0.0, True))
                continue

            full = (ctx_ids + cont_ids)[-(self.max_length + 1) :]
            cont_len = min(len(cont_ids), len(full) - 1)
            inp = torch.tensor([full[:-1]], dtype=torch.long, device=self.device)
            tgt = torch.tensor(full[-cont_len:], dtype=torch.long, device=self.device)

            log_probs = self._score_logprobs(inp)[0, -cont_len:]  # [cont_len, V]
            tok_ll = log_probs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            greedy = log_probs.argmax(dim=-1)
            results.append((float(tok_ll.sum().item()), bool((greedy == tgt).all().item())))
        return results

    @torch.no_grad()
    def loglikelihood_rolling(self, requests) -> list[float]:
        results: list[float] = []
        for req in requests:
            (text,) = req.args
            ids = [self.eot_token_id] + self.tok_encode(text)
            total_ll = 0.0
            for start in range(0, max(1, len(ids) - 1), self.max_length):
                end = min(len(ids), start + self.max_length + 1)
                if end - start < 2:
                    continue
                inp = torch.tensor([ids[start : end - 1]], dtype=torch.long, device=self.device)
                tgt = torch.tensor(ids[start + 1 : end], dtype=torch.long, device=self.device)
                log_probs = self._score_logprobs(inp)[0]
                total_ll += float(log_probs.gather(-1, tgt.unsqueeze(-1)).sum().item())
            results.append(total_ll)
        return results

    @torch.no_grad()
    def generate_until(self, requests) -> list[str]:
        outputs: list[str] = []
        for req in requests:
            ctx_str, gen_kwargs = req.args
            gen_kwargs = dict(gen_kwargs or {})
            until = gen_kwargs.get("until", [])
            if isinstance(until, str):
                until = [until]
            max_new = int(gen_kwargs.get("max_gen_toks", self._max_gen_toks))
            temp = float(gen_kwargs.get("temperature", 0.0))
            top_p = float(gen_kwargs.get("top_p", 1.0))

            ctx_ids = self.tok_encode(ctx_str)
            max_ctx = max(1, self.max_length - max_new)
            ctx_ids = ctx_ids[-max_ctx:] if ctx_ids else [self.eot_token_id]
            inp = torch.tensor([ctx_ids], dtype=torch.long, device=self.device)

            gen_ids, _ = self.model.generate(
                inp,
                max_new_tokens=max_new,
                num_steps=self.num_steps,
                temperature=temp,
                top_p=top_p,
                eos_token_id=self.eot_token_id,
                q_exit_threshold=self.q_exit_threshold,
                kv_cache_mode=self.kv_cache_mode,
            )
            text = self.tok_decode(gen_ids[0, len(ctx_ids) :].tolist())
            for stop in until:
                if stop and stop in text:
                    text = text.split(stop, 1)[0]
            outputs.append(text)
        return outputs
