"""Fused Triton kernels and FP8 primitives for high-MFU LoopLM pretraining."""

from __future__ import annotations

from src.kernels.adamw import fused_master_adamw_step
from src.kernels.fp8 import FP8Linear, enable_fp8, fp8_linear
from src.kernels.looplm_ce import (
    WeightedChunkedLoopCE,
    chunked_token_nll,
    exit_pmf_from_hazards,
)
from src.kernels.rotary import apply_qk_rotary, apply_rotary
from src.kernels.swiglu import fused_swiglu, swiglu_ref

__all__ = [
    "FP8Linear",
    "WeightedChunkedLoopCE",
    "apply_qk_rotary",
    "apply_rotary",
    "chunked_token_nll",
    "enable_fp8",
    "exit_pmf_from_hazards",
    "fp8_linear",
    "fused_master_adamw_step",
    "fused_swiglu",
    "swiglu_ref",
]
