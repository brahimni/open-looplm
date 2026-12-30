"""Checkpoint serialization and pure key-remapping loader for `open_looplm`."""

from __future__ import annotations

import re
from pathlib import Path

import torch

from .config import LoopLMConfig

_STACK_MAP = {"prelude": "prelude_blocks", "layers": "trunk_blocks", "coda": "coda_blocks"}
_LEAF_MAP = {
    "pre_attn_norm.weight": "attn_in_norm.weight",
    "post_attn_norm.weight": "attn_out_norm.weight",
    "pre_ffn_norm.weight": "mlp_in_norm.weight",
    "post_ffn_norm.weight": "mlp_out_norm.weight",
    "attn.qkv_proj.weight": "attn.qkv.weight",
    "attn.o_proj.weight": "attn.proj.weight",
    "ffn.w_gate_up.weight": "mlp.gate_up.weight",
    "ffn.w_down.weight": "mlp.down.weight",
}
_TOP_MAP = {
    "embed.weight": "tok_emb.weight",
    "lm_head.weight": "unembed.weight",
    "final_norm.weight": "out_norm.weight",
    "exit_gate.weight": "halt_head.weight",
    "exit_gate.bias": "halt_head.bias",
}
_BLOCK_RE = re.compile(r"^(prelude|layers|coda)\.(\d+)\.(.+)$")


def _strip_wrappers(key: str) -> str:
    for prefix in ("module.", "_orig_mod."):
        while prefix in key:
            key = key.replace(prefix, "")
    return key


def remap_state_dict(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normalize either native `open_looplm` or historical LoopLM checkpoint state dicts."""
    clean = {_strip_wrappers(k): v for k, v in raw_sd.items()}
    # Fast path for native v2 checkpoints
    if "tok_emb.weight" in clean:
        return clean

    out: dict[str, torch.Tensor] = {}
    consumed: set[str] = set()

    # Pack unfused Q/K/V and Gate/Up triplets if present
    for k in list(clean):
        if k.endswith(".attn.q_proj.weight"):
            base = k[: -len("q_proj.weight")]
            kk, vk = base + "k_proj.weight", base + "v_proj.weight"
            if kk in clean and vk in clean:
                clean[base + "qkv_proj.weight"] = torch.cat((clean[k], clean[kk], clean[vk]), dim=0)
                consumed.update({k, kk, vk})
        elif k.endswith(".ffn.w_gate.weight"):
            base = k[: -len("w_gate.weight")]
            uk = base + "w_up.weight"
            if uk in clean:
                clean[base + "w_gate_up.weight"] = torch.cat((clean[k], clean[uk]), dim=0)
                consumed.update({k, uk})

    for k, v in clean.items():
        if k in consumed or k.startswith(("q_head.", "moe_layer.", "rope.")):
            continue
        if k in _TOP_MAP:
            out[_TOP_MAP[k]] = v
            continue
        m = _BLOCK_RE.match(k)
        if m:
            stack, idx, leaf = m.groups()
            mapped_leaf = _LEAF_MAP.get(leaf, leaf)
            out[f"{_STACK_MAP[stack]}.{idx}.{mapped_leaf}"] = v
            continue
        out[k] = v
    return out


def load_checkpoint_model(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    use_fp8: bool | None = None,
):
    """Instantiate `open_looplm.LoopLM` from native or historical checkpoint files."""
    from .model import LoopLM

    blob = torch.load(path, map_location="cpu", weights_only=False)
    arch_dict = dict(blob["arch"] if "arch" in blob else blob["model_config"])
    if use_fp8 is not None:
        arch_dict["use_fp8"] = bool(use_fp8)
    arch = LoopLMConfig.from_dict(arch_dict)
    model = LoopLM(arch)

    raw_weights = blob["weights"] if "weights" in blob else blob["model_state_dict"]
    model.load_state_dict(remap_state_dict(raw_weights), strict=True)

    target_dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    model = model.to(device=target_dev, dtype=dtype) if dtype is not None else model.to(device=target_dev)
    model.eval()
    return model, blob
