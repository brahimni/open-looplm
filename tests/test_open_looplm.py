"""Standalone unit tests for `open_looplm` (model, losses, KV cache, trainer, eval, CLIs, recipes)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from open_looplm import (
    PRESETS,
    GateTrainConfig,
    GateTrainer,
    LoopKVCache,
    LoopLM,
    LoopLMConfig,
    LoopTrainer,
    OpenLoopLMEval,
    TrainConfig,
    hazards_to_exit_pmf,
    load_checkpoint_model,
    lr_factor,
    remap_state_dict,
    stage1_loss,
    stage1_loss_fused,
    stage2_gate_loss,
    stage2_gate_loss_fused,
)


def _tiny_cfg(**kwargs) -> LoopLMConfig:
    defaults = dict(
        vocab_size=257,
        hidden_size=64,
        num_layers=2,
        num_heads=4,
        intermediate_size=128,
        max_seq_len=64,
        max_recurrent_steps=4,
        use_fused_kernels=False,
    )
    defaults.update(kwargs)
    return LoopLMConfig(**defaults)


@pytest.mark.parametrize("preset", ["60m_core", "220m_core", "1b"])
def test_preset_exact_param_and_flop_accounting(preset: str):
    cfg = PRESETS[preset]()
    assert cfg.effective_non_emb_parameters(1) == cfg.num_layers * cfg._block_params()
    assert cfg.effective_non_emb_parameters(4) == 4 * cfg.num_layers * cfg._block_params()
    assert cfg.effective_parameters(4) == cfg.effective_non_emb_parameters(4) + 4 * cfg.vocab_size * cfg.hidden_size
    assert cfg.training_linear_flops_per_token(4) == pytest.approx(6.0 * cfg.effective_parameters(4))
    if preset == "60m_core":
        m = LoopLM(cfg)
        unique = {id(p): p.numel() for p in m.parameters()}
        assert sum(unique.values()) == cfg.num_parameters()


def test_remap_historical_unfused_state_dict():
    cfg = _tiny_cfg()
    model = LoopLM(cfg)
    raw = {}
    for k, v in model.state_dict().items():
        if k == "tok_emb.weight":
            raw["module.embed.weight"] = v
        elif k == "unembed.weight":
            raw["module.lm_head.weight"] = v
        elif k == "out_norm.weight":
            raw["module.final_norm.weight"] = v
        elif k == "halt_head.weight":
            raw["module.exit_gate.weight"] = v
        elif k == "halt_head.bias":
            raw["module.exit_gate.bias"] = v
        elif k.startswith("trunk_blocks."):
            parts = k.split(".", 2)
            idx, leaf = parts[1], parts[2]
            if leaf == "attn.qkv.weight":
                q, kk, vv = v.chunk(3, dim=0)
                raw[f"layers.{idx}.attn.q_proj.weight"] = q
                raw[f"layers.{idx}.attn.k_proj.weight"] = kk
                raw[f"layers.{idx}.attn.v_proj.weight"] = vv
            elif leaf == "mlp.gate_up.weight":
                g, u = v.chunk(2, dim=0)
                raw[f"layers.{idx}.ffn.w_gate.weight"] = g
                raw[f"layers.{idx}.ffn.w_up.weight"] = u
            else:
                inv = {
                    "attn_in_norm.weight": "pre_attn_norm.weight",
                    "attn_out_norm.weight": "post_attn_norm.weight",
                    "mlp_in_norm.weight": "pre_ffn_norm.weight",
                    "mlp_out_norm.weight": "post_ffn_norm.weight",
                    "attn.proj.weight": "attn.o_proj.weight",
                    "mlp.down.weight": "ffn.w_down.weight",
                }[leaf]
                raw[f"layers.{idx}.{inv}"] = v
    raw["q_head.weight"] = torch.zeros(2, cfg.hidden_size)
    raw["rope.cos_cached"] = torch.zeros(8, cfg.head_dim // 2)

    m2 = LoopLM(cfg)
    m2.load_state_dict(remap_state_dict(raw), strict=True)
    for k, v in model.state_dict().items():
        torch.testing.assert_close(m2.state_dict()[k], v)


def test_exit_distribution_and_stage2_gate_trainer():
    torch.manual_seed(11)
    cfg = _tiny_cfg()
    model = LoopLM(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (2, 17))
    x, y = tokens[:, :-1], tokens[:, 1:]

    out_e = model(x, compute_logits=True)
    out_f = model(x, compute_logits=False)
    probs = hazards_to_exit_pmf(out_e.exit_lambdas)
    torch.testing.assert_close(probs.sum(dim=0), torch.ones(2, 16), atol=1e-5, rtol=1e-5)

    l1_e, _ = stage1_loss(out_e.logits, out_e.exit_lambdas, y)
    l1_f, _ = stage1_loss_fused(out_f.hidden_states, model.unembed.weight, out_f.exit_lambdas, y, chunk_size=16)
    torch.testing.assert_close(l1_f, l1_e, atol=1e-4, rtol=1e-4)

    l2_e, _ = stage2_gate_loss(out_e.logits, out_e.exit_lambdas, y)
    l2_f, _ = stage2_gate_loss_fused(out_f.hidden_states, model.unembed.weight, out_f.exit_lambdas, y, chunk_size=16)
    torch.testing.assert_close(l2_f, l2_e, atol=1e-5, rtol=1e-5)

    gt = GateTrainer(
        cfg,
        GateTrainConfig(lr=1e-3, warmup_steps=0, lr_schedule="constant", grad_accum_steps=2, device="cpu"),
    )
    emb0 = gt.core.tok_emb.weight.detach().clone()
    gate0 = gt.core.halt_head.weight.detach().clone()
    assert gt.micro_step(tokens).stepped is False
    assert gt.micro_step(tokens).stepped is True
    assert gt.step == 1
    torch.testing.assert_close(gt.core.tok_emb.weight, emb0)
    assert not torch.allclose(gt.core.halt_head.weight, gate0)


def test_kv_cache_and_generate_modes():
    torch.manual_seed(99)
    cfg = _tiny_cfg(prelude_layers=1, coda_layers=1)
    model = LoopLM(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 18))

    with torch.no_grad():
        full_out = model(tokens, num_steps=4, compute_logits=True)
        cache = LoopKVCache(
            n_layers=len(model.prelude_blocks) + len(model.trunk_blocks) + len(model.coda_blocks),
            n_steps=4, bsz=2, n_heads=cfg.num_heads, capacity=32,
            head_dim=cfg.head_dim, device=tokens.device, dtype=model.tok_emb.weight.dtype,
        )
        prefill = model(tokens[:, :10], num_steps=4, compute_logits=True, kv_cache=cache)
        for t in range(4):
            torch.testing.assert_close(prefill.logits[t], full_out.logits[t][:, :10], atol=1e-4, rtol=1e-4)
        for pos in range(10, 18):
            step_out = model(tokens[:, pos : pos + 1], num_steps=4, compute_logits=True, kv_cache=cache)
            for t in range(4):
                torch.testing.assert_close(step_out.logits[t][:, 0], full_out.logits[t][:, pos], atol=1e-4, rtol=1e-4)

    prompt = tokens[:, :6]
    gen_full, steps_full = model.generate(prompt, max_new_tokens=5, temperature=0.0, kv_cache_mode="full")
    gen_last, steps_last = model.generate(prompt, max_new_tokens=5, temperature=0.0, kv_cache_mode="last_step")
    gen_q1, steps_q1 = model.generate(prompt, max_new_tokens=4, temperature=0.0, q_exit_threshold=0.01)
    gen_q4, steps_q4 = model.generate(prompt, max_new_tokens=5, temperature=0.0, q_exit_threshold=1.01)

    assert gen_full.shape == (2, 11) and gen_last.shape == (2, 11)
    assert bool((steps_full == 4).all()) and bool((steps_last == 4).all())
    assert gen_q1.shape == (2, 10) and bool((steps_q1 == 1).all())
    torch.testing.assert_close(gen_q4, gen_full)
    assert bool((steps_q4 == 4).all())


def test_lr_schedules_and_checkpoint_roundtrip(tmp_path: Path):
    assert lr_factor(0, schedule="wsd", total_steps=100, warmup=10, cooldown=20) == pytest.approx(0.1)
    assert lr_factor(9, schedule="wsd", total_steps=100, warmup=10, cooldown=20) == pytest.approx(1.0)
    assert lr_factor(79, schedule="wsd", total_steps=100, warmup=10, cooldown=20) == pytest.approx(1.0)
    assert lr_factor(85, schedule="wsd", total_steps=100, warmup=10, cooldown=20) == pytest.approx(0.55)
    assert lr_factor(100, schedule="wsd", total_steps=100, warmup=10, cooldown=20) == pytest.approx(0.1)
    assert lr_factor(100, schedule="wsd_cosine", total_steps=100, warmup=10, cooldown=20) == pytest.approx(0.1)

    cfg = _tiny_cfg()
    tr_b = LoopTrainer(
        cfg,
        TrainConfig(
            max_steps=100, warmup_steps=10, decay_steps=20, beta_kl=0.10, beta_kl_final=0.05,
            bf16_params=False, use_amp=False, use_fused_ce=False, device="cpu",
        ),
    )
    tr_b.step = 0
    assert tr_b.active_beta_kl == pytest.approx(0.10)
    tr_b.step = 79
    assert tr_b.active_beta_kl == pytest.approx(0.10)
    tr_b.step = 90
    assert tr_b.active_beta_kl == pytest.approx(0.075)
    tr_b.step = 100
    assert tr_b.active_beta_kl == pytest.approx(0.05)
    ckpt_dir = tmp_path / "run" / "checkpoints"
    tr = LoopTrainer(
        cfg,
        TrainConfig(
            lr=5e-4, optimizer="muon", lr_schedule="wsd", warmup_steps=2, max_steps=10,
            grad_accum_steps=1, loop_curriculum_steps=2, loop_curriculum_t=2,
            bf16_params=False, use_amp=False, use_fused_ce=False,
            out_ckpt_dir=str(ckpt_dir), keep_last_k=2, milestone_steps=[1, 3],
            eval_only_milestones=True, device="cpu",
        ),
    )
    b = torch.randint(0, cfg.vocab_size, (2, 17))
    tr.micro_step(b)
    tr.save_checkpoint()
    ms1 = tr.save_milestone_snapshot()
    tr.micro_step(b)
    tr.save_checkpoint()
    tr.micro_step(b)
    ckpt3 = tr.save_checkpoint()
    ms3 = tr.save_milestone_snapshot()

    assert [p.name for p in sorted(ckpt_dir.glob("ckpt_*.pt"))] == ["ckpt_0000002.pt", "ckpt_0000003.pt"]
    assert ms1.exists() and ms3.exists()

    tr2 = LoopTrainer(
        cfg,
        TrainConfig(
            lr=5e-4, optimizer="muon", lr_schedule="wsd", warmup_steps=2, max_steps=10,
            grad_accum_steps=1, loop_curriculum_steps=2, loop_curriculum_t=2,
            bf16_params=False, use_amp=False, use_fused_ce=False,
            out_ckpt_dir=str(ckpt_dir), device="cpu",
        ),
    )
    assert tr2.resume_from(ckpt3) == 3
    assert tr2.tokens_seen == tr.tokens_seen
    assert tr2.cum_flops == pytest.approx(tr.cum_flops)
    torch.testing.assert_close(
        tr2.micro_step(b).metrics.total_loss, tr.micro_step(b).metrics.total_loss, atol=1e-6, rtol=1e-6
    )

    m_ms, meta = load_checkpoint_model(ms3, device="cpu", dtype=torch.float32)
    assert meta["weights_only"] is True and meta["step"] == 3
    assert len(m_ms(b[:, :-1], compute_logits=True).logits) == 4

    # Verify qk_norm + beta_kl_final end-to-end training & generation
    cfg_qk = _tiny_cfg(qk_norm=True)
    tr_qk = LoopTrainer(
        cfg_qk,
        TrainConfig(
            max_steps=4, warmup_steps=1, decay_steps=2, beta_kl=0.10, beta_kl_final=0.05,
            grad_accum_steps=1, bf16_params=False, use_amp=False, use_fused_ce=False, device="cpu",
        ),
    )
    for _ in range(4):
        assert tr_qk.micro_step(b).stepped is True
    assert tr_qk.active_beta_kl == pytest.approx(0.05)
    g_qk, _ = tr_qk.core.eval().generate(b[:, :6], max_new_tokens=3, temperature=0.0, kv_cache_mode="last_step")
    assert g_qk.shape == (2, 9)


def test_eval_wrapper_clis_and_registry(tmp_path: Path):
    class _DummyTok:
        bos_token_id = 1
        eos_token_id = 2

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [3 + (ord(c) % 200) for c in s]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(chr(65 + (i % 26)) for i in ids)

    cfg = _tiny_cfg()
    model = LoopLM(cfg).eval()
    w = OpenLoopLMEval(
        model, _DummyTok(), num_steps=4, q_exit_threshold=0.5, kv_cache_mode="last_step",
        device="cpu", dtype=torch.float32,
    )
    assert len(w.loglikelihood([SimpleNamespace(args=("hi", " there"))])) == 1
    assert len(w.loglikelihood_rolling([SimpleNamespace(args=("hello world",))])) == 1
    assert len(w.generate_until([SimpleNamespace(args=("hi", {"max_gen_toks": 4, "until": ["Z"]}))])) == 1

    from experiments.registry import EXPERIMENTS
    from open_looplm.cli_eval import parse_args as p_eval
    from open_looplm.cli_gate import parse_args as p_gate
    from open_looplm.cli_train import _collect_provenance, parse_args as p_train

    assert p_gate(["--base-checkpoint", "a.pt", "--tokens-dir", "/tmp/t", "--output-dir", "/tmp/o"]).k == 50.0
    assert p_eval(["--checkpoint", "a.pt", "--tokenizer-dir", "/tmp/tok"]).window_mode == "truncate"

    assert len(EXPERIMENTS) >= 10
    for exp_id, spec in EXPERIMENTS.items():
        parsed = p_train(spec.to_cli_args()[3:])
        assert parsed.exp_id == exp_id and parsed.preset == spec.preset
        built = PRESETS[parsed.preset](
            vocab_size=parsed.vocab_size,
            max_seq_len=parsed.seq_len,
            max_recurrent_steps=parsed.num_steps,
            beta_kl=parsed.beta_kl,
            norm_type=parsed.norm_type,
            qk_norm=parsed.qk_norm,
            use_fp8=parsed.use_fp8,
        )
        assert built.max_recurrent_steps == spec.num_steps and built.vocab_size == 49_152
        assert built.qk_norm == spec.qk_norm
        assert parsed.beta_kl_final == spec.beta_kl_final

    dummy_m = tmp_path / "manifest.json"
    dummy_m.write_text('{"shards": []}')
    prov = _collect_provenance(str(dummy_m), None)
    assert len(prov["git_sha"]) >= 7 and len(prov["shard_manifest_sha256"]) == 64
