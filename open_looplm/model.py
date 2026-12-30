"""Independent Looped Language Model architecture (`open_looplm`).

Written cleanly from the Ouro recurrent-depth Transformer specification
(Zhu et al., 2025, arXiv:2510.25741) with nanochat-style single-file modularity,
native Triton QK-RoPE / SwiGLU / cached per-tensor FP8 integration, pre-allocated
per-step & last-step KV caching, and true early-exit Q-Exit decoding.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from src.kernels.fp8 import enable_fp8
from src.kernels.rotary import apply_qk_rotary, get_cached_cos_sin, qk_rotary_ref
from src.kernels.swiglu import fused_swiglu, swiglu_ref

from .config import LoopLMConfig


@dataclass
class RecurrentOutput:
    """Per-iteration model outputs across recurrent steps `1..T`."""

    logits: list[Tensor] | None
    exit_lambdas: list[Tensor]
    hidden_states: list[Tensor] | None = None


class RMSNorm(nn.Module):
    """RMS normalization backed by PyTorch `F.rms_norm`."""

    def __init__(self, width: int, *, eps: float = 1e-6, learnable: bool = True):
        super().__init__()
        self.width = width
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width)) if learnable else None

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, (self.width,), self.weight, self.eps)


class LoopKVCache:
    """Static-shape KV buffer supporting per-step and Ouro §5.4.2 last-step decode reuse."""

    def __init__(
        self,
        *,
        n_layers: int,
        n_steps: int,
        bsz: int,
        n_heads: int,
        capacity: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self.n_layers = n_layers
        self.n_steps = n_steps
        self.capacity = capacity
        self.shared_slot = False
        self.cursor = 0
        buf_shape = (n_steps, n_layers, bsz, n_heads, capacity, head_dim)
        self.keys = torch.empty(buf_shape, device=device, dtype=dtype)
        self.vals = torch.empty(buf_shape, device=device, dtype=dtype)

    def append(self, step_i: int, layer_i: int, k_chunk: Tensor, v_chunk: Tensor) -> tuple[Tensor, Tensor]:
        width = k_chunk.shape[2]
        stop = self.cursor + width
        if stop > self.capacity:
            raise ValueError(f"KV cache capacity exceeded: {stop} > {self.capacity}")
        slot = 0 if self.shared_slot else step_i
        self.keys[slot, layer_i, :, :, self.cursor : stop] = k_chunk
        self.vals[slot, layer_i, :, :, self.cursor : stop] = v_chunk
        return self.keys[slot, layer_i, :, :, :stop], self.vals[slot, layer_i, :, :, :stop]

    def fill_remaining_steps(self, from_step: int, width: int) -> None:
        if self.shared_slot or from_step >= self.n_steps - 1:
            return
        a, b = self.cursor, self.cursor + width
        self.keys[from_step + 1 :, :, :, :, a:b] = self.keys[from_step : from_step + 1, :, :, :, a:b]
        self.vals[from_step + 1 :, :, :, :, a:b] = self.vals[from_step : from_step + 1, :, :, :, a:b]

    def shrink_to_final_step(self) -> None:
        """Ouro §5.4.2 decode compression: keep only the final prefill step's KV buffer."""
        if self.shared_slot:
            return
        self.keys = self.keys[-1:].contiguous()
        self.vals = self.vals[-1:].contiguous()
        self.n_steps = 1
        self.shared_slot = True

    def step_cursor(self, delta: int) -> None:
        self.cursor += delta


class SelfAttention(nn.Module):
    """Multi-head causal self-attention with packed QKV projection and fused RoPE."""

    def __init__(self, cfg: LoopLMConfig):
        super().__init__()
        self.n_heads = cfg.num_heads
        self.head_dim = cfg.head_dim
        self.width = cfg.hidden_size
        self.qk_norm = cfg.qk_norm
        self.norm_eps = cfg.norm_eps
        self.drop_p = cfg.dropout
        self.fused = cfg.use_fused_kernels
        self.inductor_mode = False

        self.qkv = nn.Linear(cfg.hidden_size, 3 * cfg.hidden_size, bias=False)
        self.proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)

    def forward(
        self,
        h: Tensor,
        cos: Tensor,
        sin: Tensor,
        *,
        mask: Tensor | None = None,
        cache: LoopKVCache | None = None,
        step_i: int = 0,
        layer_i: int = 0,
    ) -> Tensor:
        bsz, slen, _ = h.shape
        q, k, v = self.qkv(h).view(bsz, slen, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.fused and not self.inductor_mode:
            q, k = apply_qk_rotary(q, k, cos, sin, qk_norm=self.qk_norm, norm_eps=self.norm_eps)
        else:
            q, k = qk_rotary_ref(q, k, cos, sin, qk_norm=self.qk_norm, norm_eps=self.norm_eps)

        offset = 0
        if cache is not None:
            offset = cache.cursor
            k, v = cache.append(step_i, layer_i, k, v)

        dp = self.drop_p if self.training else 0.0
        if mask is not None:
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dp)
        elif offset == 0:
            ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dp)
        elif slen == 1:
            ctx = F.scaled_dot_product_attention(q, k, v, is_causal=False, dropout_p=dp)
        else:
            k_len = k.shape[2]
            q_idx = torch.arange(slen, device=h.device).unsqueeze(1) + offset
            k_idx = torch.arange(k_len, device=h.device).unsqueeze(0)
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=(k_idx <= q_idx), dropout_p=dp)

        return self.proj(ctx.transpose(1, 2).contiguous().view(bsz, slen, self.width))


class GatedMLP(nn.Module):
    """Packed SwiGLU feed-forward sublayer."""

    def __init__(self, cfg: LoopLMConfig):
        super().__init__()
        self.fused = cfg.use_fused_kernels
        self.inductor_mode = False
        self.gate_up = nn.Linear(cfg.hidden_size, 2 * cfg.intermediate_size, bias=False)
        self.down = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, h: Tensor) -> Tensor:
        packed = self.gate_up(h)
        mid = fused_swiglu(packed) if (self.fused and not self.inductor_mode) else swiglu_ref(packed)
        return self.down(mid)


class RecurrentBlock(nn.Module):
    """Single decoder block supporting Sandwich-Norm (Ouro) or Pre-Norm."""

    def __init__(self, cfg: LoopLMConfig):
        super().__init__()
        use_post = cfg.norm_type == "sandwich"
        self.attn_in_norm = RMSNorm(cfg.hidden_size, eps=cfg.norm_eps, learnable=cfg.norm_affine)
        self.attn = SelfAttention(cfg)
        self.attn_out_norm = (
            RMSNorm(cfg.hidden_size, eps=cfg.norm_eps, learnable=cfg.norm_affine) if use_post else None
        )
        self.mlp_in_norm = RMSNorm(cfg.hidden_size, eps=cfg.norm_eps, learnable=cfg.norm_affine)
        self.mlp = GatedMLP(cfg)
        self.mlp_out_norm = (
            RMSNorm(cfg.hidden_size, eps=cfg.norm_eps, learnable=cfg.norm_affine) if use_post else None
        )

    def forward(
        self,
        h: Tensor,
        cos: Tensor,
        sin: Tensor,
        *,
        mask: Tensor | None = None,
        cache: LoopKVCache | None = None,
        step_i: int = 0,
        layer_i: int = 0,
    ) -> Tensor:
        a = self.attn(
            self.attn_in_norm(h), cos, sin, mask=mask, cache=cache, step_i=step_i, layer_i=layer_i
        )
        if self.attn_out_norm is not None:
            a = self.attn_out_norm(a)
        h = h + a

        m = self.mlp(self.mlp_in_norm(h))
        if self.mlp_out_norm is not None:
            m = self.mlp_out_norm(m)
        return h + m


class LoopLM(nn.Module):
    """Weight-tied recurrent-depth causal language model."""

    def __init__(self, config: LoopLMConfig):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.hidden_size)
        self.prelude_blocks = nn.ModuleList([RecurrentBlock(config) for _ in range(config.prelude_layers)])
        self.trunk_blocks = nn.ModuleList([RecurrentBlock(config) for _ in range(config.num_layers)])
        self.coda_blocks = nn.ModuleList([RecurrentBlock(config) for _ in range(config.coda_layers)])
        self.out_norm = RMSNorm(config.hidden_size, eps=config.norm_eps, learnable=config.norm_affine)
        self.unembed = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.halt_head = nn.Linear(config.hidden_size, 1, bias=True)

        self.unembed.weight = self.tok_emb.weight
        self.use_grad_ckpt: bool = False
        self.ckpt_granularity: str = "layer"  # "layer" | "loop"

        self.reset_parameters()
        if config.use_fp8:
            enable_fp8(self, skip_names=("unembed", "halt_head", "lm_head", "exit_gate"))

    def reset_parameters(self) -> None:
        sigma = 0.02
        nn.init.normal_(self.tok_emb.weight, 0.0, sigma)
        nn.init.normal_(self.halt_head.weight, 0.0, sigma)
        nn.init.zeros_(self.halt_head.bias)
        for group in (self.prelude_blocks, self.trunk_blocks, self.coda_blocks):
            for blk in group:
                for param in blk.parameters():
                    if param.ndim >= 2:
                        nn.init.normal_(param, 0.0, sigma)

    def compile_trunk(self, **compile_kwargs) -> None:
        if self.use_grad_ckpt:
            return
        for mod in self.modules():
            if hasattr(mod, "inductor_mode"):
                mod.inductor_mode = True
        for group in (self.prelude_blocks, self.trunk_blocks, self.coda_blocks):
            for idx in range(len(group)):
                group[idx] = torch.compile(group[idx], **compile_kwargs)

    @staticmethod
    def _eval_group(
        h: Tensor,
        group: nn.ModuleList,
        cos: Tensor,
        sin: Tensor,
        mask: Tensor | None,
        cache: LoopKVCache | None,
        step_i: int,
        base_layer: int,
    ) -> Tensor:
        for offset, blk in enumerate(group):
            h = blk(h, cos, sin, mask=mask, cache=cache, step_i=step_i, layer_i=base_layer + offset)
        return h

    def _run_group(
        self,
        h: Tensor,
        group: nn.ModuleList,
        cos: Tensor,
        sin: Tensor,
        mask: Tensor | None,
        cache: LoopKVCache | None,
        step_i: int,
        base_layer: int,
    ) -> Tensor:
        if not group:
            return h
        ckpt_active = self.training and self.use_grad_ckpt and cache is None
        if ckpt_active and self.ckpt_granularity == "loop":
            return checkpoint(
                self._eval_group, h, group, cos, sin, mask, None, step_i, base_layer, use_reentrant=False
            )
        for offset, blk in enumerate(group):
            if ckpt_active:
                h = checkpoint(lambda x, _blk=blk: _blk(x, cos, sin, mask=mask), h, use_reentrant=False)
            else:
                h = blk(h, cos, sin, mask=mask, cache=cache, step_i=step_i, layer_i=base_layer + offset)
        return h

    def forward(
        self,
        input_ids: Tensor,
        *,
        num_steps: int | None = None,
        attention_mask: Tensor | None = None,
        compute_logits: bool = True,
        kv_cache: LoopKVCache | None = None,
    ) -> RecurrentOutput:
        t_total = self.config.max_recurrent_steps if num_steps is None else num_steps
        _, slen = input_ids.shape
        pos0 = kv_cache.cursor if kv_cache is not None else 0

        cos_tab, sin_tab = get_cached_cos_sin(
            pos0 + slen, self.config.head_dim, self.config.rope_base, input_ids.device
        )
        cos = cos_tab[pos0 : pos0 + slen]
        sin = sin_tab[pos0 : pos0 + slen]

        h = self.tok_emb(input_ids)
        h = self._run_group(h, self.prelude_blocks, cos, sin, attention_mask, kv_cache, 0, 0)

        logits_seq: list[Tensor] | None = [] if compute_logits else None
        hidden_seq: list[Tensor] | None = [] if not compute_logits else None
        hazard_seq: list[Tensor] = []

        bptt_k = self.config.bptt_steps
        freeze_before = (
            t_total - bptt_k if (self.training and bptt_k is not None and 0 < bptt_k < t_total) else 0
        )
        trunk_base = len(self.prelude_blocks)
        coda_base = trunk_base + len(self.trunk_blocks)

        for t in range(t_total):
            if t < freeze_before:
                with torch.no_grad():
                    h = self._run_group(h, self.trunk_blocks, cos, sin, attention_mask, kv_cache, t, trunk_base)
                h = h.detach()
            else:
                h = self._run_group(h, self.trunk_blocks, cos, sin, attention_mask, kv_cache, t, trunk_base)

            h_read = (
                self._run_group(h, self.coda_blocks, cos, sin, attention_mask, kv_cache, t, coda_base)
                if self.coda_blocks
                else h
            )
            normed = self.out_norm(h_read)
            hazard_seq.append(torch.sigmoid(self.halt_head(h_read)).squeeze(-1))
            if compute_logits:
                assert logits_seq is not None
                logits_seq.append(self.unembed(normed))
            else:
                assert hidden_seq is not None
                hidden_seq.append(normed)

        if kv_cache is not None:
            kv_cache.step_cursor(slen)

        return RecurrentOutput(logits=logits_seq, exit_lambdas=hazard_seq, hidden_states=hidden_seq)

    @torch.no_grad()
    def _step_decode_q_exit(
        self,
        tok: Tensor,
        *,
        t_total: int,
        cache: LoopKVCache,
        q_thresh: float,
    ) -> tuple[Tensor, Tensor]:
        bsz = tok.shape[0]
        pos = cache.cursor
        cos_tab, sin_tab = get_cached_cos_sin(pos + 1, self.config.head_dim, self.config.rope_base, tok.device)
        cos, sin = cos_tab[pos : pos + 1], sin_tab[pos : pos + 1]

        h = self.tok_emb(tok)
        h = self._run_group(h, self.prelude_blocks, cos, sin, None, cache, 0, 0)
        trunk_base = len(self.prelude_blocks)
        coda_base = trunk_base + len(self.trunk_blocks)

        surv = torch.ones(bsz, device=tok.device, dtype=torch.float32)
        cdf = torch.zeros(bsz, device=tok.device, dtype=torch.float32)
        done = torch.zeros(bsz, device=tok.device, dtype=torch.bool)
        chosen_t = torch.full((bsz,), t_total, device=tok.device, dtype=torch.long)
        picked_h = torch.empty((bsz, self.config.hidden_size), device=h.device, dtype=h.dtype)

        ran_t = t_total - 1
        for t in range(t_total):
            h = self._run_group(h, self.trunk_blocks, cos, sin, None, cache, t, trunk_base)
            h_read = (
                self._run_group(h, self.coda_blocks, cos, sin, None, cache, t, coda_base)
                if self.coda_blocks
                else h
            )
            lam = torch.sigmoid(self.halt_head(h_read)).view(bsz).float()
            if t < t_total - 1:
                cdf = cdf + lam * surv
                surv = surv * (1.0 - lam)
                hit = (~done) & (cdf >= q_thresh)
            else:
                hit = ~done

            if bool(hit.any().item()):
                picked_h[hit] = h_read[hit, 0]
                chosen_t[hit] = t + 1
                done = done | hit
            ran_t = t
            if bool(done.all().item()):
                break

        if ran_t < t_total - 1:
            cache.fill_remaining_steps(ran_t, 1)
        cache.step_cursor(1)
        return self.unembed(self.out_norm(picked_h)), chosen_t

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: Tensor,
        *,
        max_new_tokens: int = 128,
        num_steps: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        eos_token_id: int | None = None,
        q_exit_threshold: float | None = None,
        kv_cache_mode: str = "full",
    ) -> tuple[Tensor, Tensor]:
        if kv_cache_mode not in ("full", "last_step"):
            raise ValueError(f"Unsupported kv_cache_mode={kv_cache_mode!r}")
        was_train = self.training
        self.eval()
        try:
            t_total = self.config.max_recurrent_steps if num_steps is None else num_steps
            bsz, p_len = prompt_ids.shape
            n_layers = len(self.prelude_blocks) + len(self.trunk_blocks) + len(self.coda_blocks)
            cache = LoopKVCache(
                n_layers=n_layers,
                n_steps=t_total,
                bsz=bsz,
                n_heads=self.config.num_heads,
                capacity=p_len + max_new_tokens,
                head_dim=self.config.head_dim,
                device=prompt_ids.device,
                dtype=self.tok_emb.weight.dtype,
            )

            prefill = self.forward(prompt_ids, num_steps=t_total, compute_logits=True, kv_cache=cache)
            assert prefill.logits is not None
            if kv_cache_mode == "last_step":
                cache.shrink_to_final_step()

            def _pick_prefill() -> tuple[Tensor, Tensor]:
                if q_exit_threshold is None or t_total == 1:
                    return prefill.logits[-1][:, -1, :], torch.full((bsz,), t_total, device=prompt_ids.device, dtype=torch.long)
                surv = torch.ones(bsz, device=prompt_ids.device, dtype=torch.float32)
                cdf = torch.zeros_like(surv)
                done = torch.zeros(bsz, device=prompt_ids.device, dtype=torch.bool)
                chosen = torch.full((bsz,), t_total, device=prompt_ids.device, dtype=torch.long)
                sel = prefill.logits[-1][:, -1, :].clone()
                for idx in range(t_total - 1):
                    lam = prefill.exit_lambdas[idx][:, -1].float()
                    cdf = cdf + lam * surv
                    surv = surv * (1.0 - lam)
                    hit = (~done) & (cdf >= q_exit_threshold)
                    if bool(hit.any().item()):
                        sel[hit] = prefill.logits[idx][hit, -1, :]
                        chosen[hit] = idx + 1
                        done = done | hit
                return sel, chosen

            def _draw(logits_row: Tensor) -> Tensor:
                if temperature <= 0.0:
                    return logits_row.argmax(dim=-1, keepdim=True)
                scaled = logits_row.float() / temperature
                if 0.0 < top_p < 1.0:
                    vals, order = torch.sort(scaled, descending=True, dim=-1)
                    cum = torch.cumsum(F.softmax(vals, dim=-1), dim=-1)
                    drop = cum > top_p
                    drop[..., 1:] = drop[..., :-1].clone()
                    drop[..., 0] = False
                    vals = vals.masked_fill(drop, float("-inf"))
                    return order.gather(-1, torch.multinomial(F.softmax(vals, dim=-1), num_samples=1))
                return torch.multinomial(F.softmax(scaled, dim=-1), num_samples=1)

            seq = prompt_ids
            depths: list[Tensor] = []
            eos_done = torch.zeros(bsz, device=prompt_ids.device, dtype=torch.bool)
            step_logits, chosen = _pick_prefill()

            for idx in range(max_new_tokens):
                if idx > 0:
                    if q_exit_threshold is not None and t_total > 1:
                        step_logits, chosen = self._step_decode_q_exit(
                            nxt, t_total=t_total, cache=cache, q_thresh=q_exit_threshold
                        )
                    else:
                        step_out = self.forward(nxt, num_steps=t_total, compute_logits=True, kv_cache=cache)
                        assert step_out.logits is not None
                        step_logits = step_out.logits[-1][:, -1, :]
                        chosen = torch.full((bsz,), t_total, device=prompt_ids.device, dtype=torch.long)
                depths.append(chosen)
                nxt = _draw(step_logits)
                if eos_token_id is not None:
                    nxt = torch.where(eos_done.unsqueeze(1), torch.full_like(nxt, eos_token_id), nxt)
                    eos_done = eos_done | (nxt.squeeze(1) == eos_token_id)
                seq = torch.cat((seq, nxt), dim=1)
                if eos_token_id is not None and bool(eos_done.all().item()):
                    break

            depth_tensor = (
                torch.stack(depths, dim=1)
                if depths
                else torch.empty((bsz, 0), device=prompt_ids.device, dtype=torch.long)
            )
            return seq, depth_tensor
        finally:
            if was_train:
                self.train()
