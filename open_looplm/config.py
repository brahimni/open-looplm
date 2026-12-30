"""Model configuration, architecture presets, and exact FLOP/parameter accounting."""

from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass
class LoopLMConfig:
    """Configuration for a weight-tied recurrent Transformer (LoopLM)."""

    vocab_size: int = 49_152
    hidden_size: int = 640
    num_layers: int = 12
    num_heads: int = 5
    intermediate_size: int = 1664
    max_seq_len: int = 2048
    max_recurrent_steps: int = 4
    rope_base: float = 10_000.0
    norm_eps: float = 1e-6
    dropout: float = 0.0
    beta_kl: float = 0.10

    # Architectural & kernel switches
    norm_type: str = "sandwich"         # "sandwich" | "pre"
    norm_affine: bool = True            # Learnable RMSNorm scale parameters
    qk_norm: bool = False               # Per-head Q/K RMSNorm before RoPE
    use_fused_kernels: bool = True      # Triton QK-RoPE + Triton SwiGLU
    use_fp8: bool = False               # Cached per-tensor FP8 hidden linears
    prelude_layers: int = 0             # Non-looped layers before shared trunk
    coda_layers: int = 0                # Non-looped layers after shared trunk
    bptt_steps: int | None = None       # Truncated BPTT over last k loops (None = full)

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by num_heads ({self.num_heads})"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")
        if self.norm_type not in ("sandwich", "pre"):
            raise ValueError(f"Unsupported norm_type={self.norm_type!r}; expected 'sandwich' or 'pre'")
        if self.max_recurrent_steps < 1:
            raise ValueError("max_recurrent_steps must be >= 1")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    def _block_params(self) -> int:
        attn = 4 * self.hidden_size * self.hidden_size
        ffn = 3 * self.hidden_size * self.intermediate_size
        if not self.norm_affine:
            norms = 0
        elif self.norm_type == "sandwich":
            norms = 4 * self.hidden_size
        else:
            norms = 2 * self.hidden_size
        return attn + ffn + norms

    def non_embedding_parameters(self) -> int:
        """Exact unique non-embedding parameters (prelude + trunk + coda + final_norm + exit_gate)."""
        total_blocks = self.prelude_layers + self.num_layers + self.coda_layers
        final_norm = self.hidden_size if self.norm_affine else 0
        gate = self.hidden_size + 1
        return total_blocks * self._block_params() + final_norm + gate

    def num_parameters(self) -> int:
        """Unique total parameters (tied input embedding and LM head)."""
        return self.vocab_size * self.hidden_size + self.non_embedding_parameters()

    def effective_non_emb_parameters(self, num_steps: int | None = None) -> int:
        """Effective non-embedding parameters executed over `num_steps` loops (Chinchilla axis)."""
        t = self.max_recurrent_steps if num_steps is None else num_steps
        bp = self._block_params()
        return (self.prelude_layers + self.coda_layers) * bp + t * self.num_layers * bp

    def effective_parameters(self, num_steps: int | None = None) -> int:
        """Effective linear-matmul parameters executed per token in Stage I (includes T * lm_head for MFU)."""
        t = self.max_recurrent_steps if num_steps is None else num_steps
        return self.effective_non_emb_parameters(t) + t * (self.vocab_size * self.hidden_size)

    def training_linear_flops_per_token(self, num_steps: int | None = None) -> float:
        """Stage-I linear FLOPs per token accounting for optional truncated BPTT."""
        t = self.max_recurrent_steps if num_steps is None else num_steps
        n_hw = self.effective_parameters(t)
        bwd_frac = min(self.bptt_steps, t) / max(1, t) if self.bptt_steps is not None else 1.0
        return 6.0 * n_hw * ((1.0 + 2.0 * bwd_frac) / 3.0)

    @classmethod
    def from_dict(cls, data: dict) -> "LoopLMConfig":
        """Construct config from a checkpoint dict, ignoring extra legacy fields cleanly."""
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)

    # ── Canonical scaling presets ─────────────────────────────────────────────

    @classmethod
    def _build_preset(cls, defaults: dict, overrides: dict) -> "LoopLMConfig":
        merged = dict(defaults)
        merged.update(overrides)
        return cls(**merged)

    @classmethod
    def small(cls, **kwargs) -> "LoopLMConfig":
        return cls._build_preset(dict(
            vocab_size=49_152, hidden_size=768, num_layers=6, num_heads=12,
            intermediate_size=2048, max_seq_len=2048, max_recurrent_steps=4,
            beta_kl=0.1,
        ), kwargs)

    @classmethod
    def looplm_60m_core(cls, **kwargs) -> "LoopLMConfig":
        """58.03M non-emb / 89.49M total / 232.12M N_eff_non_emb (T=4), head_dim=128."""
        return cls._build_preset(dict(
            vocab_size=49_152, hidden_size=640, num_layers=12, num_heads=5,
            intermediate_size=1664, max_seq_len=2048, max_recurrent_steps=4,
            beta_kl=0.10,
        ), kwargs)

    @classmethod
    def looplm_220m_core(cls, **kwargs) -> "LoopLMConfig":
        """199.30M non-emb / 249.63M total / 797.18M N_eff_non_emb (T=4), head_dim=128."""
        return cls._build_preset(dict(
            vocab_size=49_152, hidden_size=1024, num_layers=16, num_heads=8,
            intermediate_size=2688, max_seq_len=2048, max_recurrent_steps=4,
            beta_kl=0.10,
        ), kwargs)

    @classmethod
    def looplm_145m(cls, **kwargs) -> "LoopLMConfig":
        return cls._build_preset(dict(
            vocab_size=49_152, hidden_size=768, num_layers=16, num_heads=12,
            intermediate_size=1920, max_seq_len=2048, max_recurrent_steps=4,
            beta_kl=0.10,
        ), kwargs)

    @classmethod
    def looplm_500m(cls, **kwargs) -> "LoopLMConfig":
        return cls._build_preset(dict(
            vocab_size=49_152, hidden_size=1280, num_layers=24, num_heads=10,
            intermediate_size=3072, max_seq_len=2048, max_recurrent_steps=4,
            beta_kl=0.10,
        ), kwargs)

    @classmethod
    def looplm_1b(cls, **kwargs) -> "LoopLMConfig":
        """936.03M non-emb / 1024.11M total / 3744.10M N_eff_non_emb (T=4), head_dim=128."""
        return cls._build_preset(dict(
            vocab_size=49_152, hidden_size=1792, num_layers=24, num_heads=14,
            intermediate_size=4864, max_seq_len=2048, max_recurrent_steps=4,
            beta_kl=0.10,
        ), kwargs)

    @classmethod
    def ouro_1_4b(cls, **kwargs) -> "LoopLMConfig":
        return cls._build_preset(dict(
            vocab_size=49_152, hidden_size=2048, num_layers=24, num_heads=16,
            intermediate_size=5504, max_seq_len=4096, max_recurrent_steps=4,
            beta_kl=0.1,
        ), kwargs)

    @classmethod
    def ouro_2_6b(cls, **kwargs) -> "LoopLMConfig":
        return cls._build_preset(dict(
            vocab_size=49_152, hidden_size=2048, num_layers=48, num_heads=16,
            intermediate_size=5504, max_seq_len=4096, max_recurrent_steps=4,
            beta_kl=0.1,
        ), kwargs)


PRESETS = {
    "small": LoopLMConfig.small,
    "60m_core": LoopLMConfig.looplm_60m_core,
    "220m_core": LoopLMConfig.looplm_220m_core,
    "145m": LoopLMConfig.looplm_145m,
    "500m": LoopLMConfig.looplm_500m,
    "1b": LoopLMConfig.looplm_1b,
    "ouro_1_4b": LoopLMConfig.ouro_1_4b,
    "ouro_2_6b": LoopLMConfig.ouro_2_6b,
}
