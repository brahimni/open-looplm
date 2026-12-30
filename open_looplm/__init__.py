"""Standalone, Apache-2.0 Looped Language Model (`open_looplm`) core package.

Implements the Ouro / LoopLM recurrent-depth Transformer (Zhu et al., 2025,
arXiv:2510.25741) with Triton/FP8 kernels, split-projection FastMuon, pinned
manifest data loading, and compact milestone checkpointing.
"""

from .checkpoint import load_checkpoint_model, remap_state_dict
from .config import PRESETS, LoopLMConfig
from .lm_eval import OpenLoopLMEval
from .loss import (
    Stage1Metrics,
    Stage2Metrics,
    hazards_to_exit_pmf,
    stage1_loss,
    stage1_loss_fused,
    stage2_gate_loss,
    stage2_gate_loss_fused,
)
from .model import LoopKVCache, LoopLM, RMSNorm, RecurrentOutput
from .trainer import (
    GateStepResult,
    GateTrainConfig,
    GateTrainer,
    LoopTrainer,
    StepResult,
    TrainConfig,
    lr_factor,
)

__all__ = [
    "GateStepResult",
    "GateTrainConfig",
    "GateTrainer",
    "LoopKVCache",
    "LoopLM",
    "LoopLMConfig",
    "LoopTrainer",
    "OpenLoopLMEval",
    "PRESETS",
    "RMSNorm",
    "RecurrentOutput",
    "Stage1Metrics",
    "Stage2Metrics",
    "StepResult",
    "TrainConfig",
    "hazards_to_exit_pmf",
    "load_checkpoint_model",
    "lr_factor",
    "remap_state_dict",
    "stage1_loss",
    "stage1_loss_fused",
    "stage2_gate_loss",
    "stage2_gate_loss_fused",
]
