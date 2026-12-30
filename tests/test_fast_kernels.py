"""CPU and GPU numerical parity tests for fast LoopLM kernels, FP8, and optimizers."""

from __future__ import annotations

import pytest
import torch

from open_looplm import (
    LoopLM,
    LoopLMConfig,
    LoopTrainer,
    TrainConfig,
    stage1_loss,
    stage1_loss_fused,
    stage2_gate_loss,
    stage2_gate_loss_fused,
)
from src.kernels.fp8 import FP8Linear
from src.kernels.rotary import apply_qk_rotary, get_cached_cos_sin, qk_rotary_ref
from src.kernels.swiglu import fused_swiglu, swiglu_ref


def _devices() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))
    return devs


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_weighted_chunked_ce_parity(device: torch.device, dtype: torch.dtype):
    if device.type == "cpu" and dtype == torch.bfloat16:
        pytest.skip("CPU parity checked in fp32")
    torch.manual_seed(0)
    B, S, H, V, T = 2, 16, 64, 256, 4
    w_ref = torch.randn(V, H, device=device, dtype=dtype, requires_grad=True)
    h_refs = [torch.randn(B, S, H, device=device, dtype=dtype, requires_grad=True) for _ in range(T)]
    lam_refs = [torch.rand(B, S, device=device, dtype=torch.float32).clamp(0.1, 0.9).requires_grad_(True) for _ in range(T)]
    targets = torch.randint(0, V, (B, S), device=device)
    targets[0, -3:] = -100

    logits_ref = [h @ w_ref.t() for h in h_refs]
    loss_ref, m_ref = stage1_loss(logits_ref, lam_refs, targets, beta_kl=0.15)
    loss_ref.backward()

    w_f = w_ref.detach().clone().requires_grad_(True)
    h_fs = [h.detach().clone().requires_grad_(True) for h in h_refs]
    lam_fs = [l.detach().clone().requires_grad_(True) for l in lam_refs]
    loss_f, m_f = stage1_loss_fused(h_fs, w_f, lam_fs, targets, beta_kl=0.15, chunk_size=7)
    loss_f.backward()

    atol, rtol = (1e-4, 1e-4) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(loss_f.float(), loss_ref.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(m_f.lm_nll.float(), m_ref.lm_nll.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(m_f.exit_entropy.float(), m_ref.exit_entropy.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(m_f.expected_depth.float(), m_ref.expected_depth.float(), atol=atol, rtol=rtol)
    for t in range(T):
        torch.testing.assert_close(m_f.step_nlls[t].float(), m_ref.step_nlls[t].float(), atol=atol, rtol=rtol)
        torch.testing.assert_close(h_fs[t].grad.float(), h_refs[t].grad.float(), atol=atol, rtol=rtol)
        if t < T - 1:
            torch.testing.assert_close(lam_fs[t].grad.float(), lam_refs[t].grad.float(), atol=atol, rtol=rtol)
        else:
            assert lam_fs[t].grad is None or float(lam_fs[t].grad.abs().max()) == 0.0
    torch.testing.assert_close(w_f.grad.float(), w_ref.grad.float(), atol=atol, rtol=rtol)


@pytest.mark.parametrize("device", _devices())
def test_adaptive_gate_loss_fused_parity(device: torch.device):
    torch.manual_seed(1)
    B, S, H, V, T = 2, 12, 32, 128, 4
    w = torch.randn(V, H, device=device)
    hs = [torch.randn(B, S, H, device=device) for _ in range(T)]
    lams_ref = [torch.rand(B, S, device=device).clamp(0.1, 0.9).requires_grad_(True) for _ in range(T)]
    lams_f = [l.detach().clone().requires_grad_(True) for l in lams_ref]
    targets = torch.randint(0, V, (B, S), device=device)
    targets[1, -2:] = -100

    loss_ref, _ = stage2_gate_loss([h @ w.t() for h in hs], lams_ref, targets)
    loss_ref.backward()

    loss_f, _ = stage2_gate_loss_fused(hs, w, lams_f, targets, chunk_size=5)
    loss_f.backward()

    torch.testing.assert_close(loss_f, loss_ref, atol=1e-4, rtol=1e-4)
    for t in range(1, T):
        torch.testing.assert_close(lams_f[t].grad, lams_ref[t].grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("qk_norm", [False, True])
def test_qk_rotary_parity(device: torch.device, qk_norm: bool):
    torch.manual_seed(2)
    B, H, S, D = 2, 8, 33, 64
    cos, sin = get_cached_cos_sin(S, D, 10_000.0, device)

    q_ref = torch.randn(B, S, H, D, device=device).transpose(1, 2).detach().requires_grad_(True)
    k_ref = torch.randn(B, S, H, D, device=device).transpose(1, 2).detach().requires_grad_(True)
    q_f = q_ref.detach().clone().requires_grad_(True)
    k_f = k_ref.detach().clone().requires_grad_(True)

    oq_r, ok_r = qk_rotary_ref(q_ref, k_ref, cos, sin, qk_norm=qk_norm)
    oq_f, ok_f = apply_qk_rotary(q_f, k_f, cos, sin, qk_norm=qk_norm)

    dq = torch.randn_like(oq_r)
    dk = torch.randn_like(ok_r)
    (oq_r * dq + ok_r * dk).sum().backward()
    (oq_f * dq + ok_f * dk).sum().backward()

    torch.testing.assert_close(oq_f, oq_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ok_f, ok_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(q_f.grad, q_ref.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(k_f.grad, k_ref.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", _devices())
def test_fused_swiglu_parity(device: torch.device):
    torch.manual_seed(3)
    x_ref = torch.randn(2, 19, 256, device=device, requires_grad=True)
    x_f = x_ref.detach().clone().requires_grad_(True)
    y_ref = swiglu_ref(x_ref)
    y_f = fused_swiglu(x_f)
    dy = torch.randn_like(y_ref)
    (y_ref * dy).sum().backward()
    (y_f * dy).sum().backward()
    torch.testing.assert_close(y_f, y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x_f.grad, x_ref.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", _devices())
def test_full_model_fused_vs_eager_parity(device: torch.device):
    torch.manual_seed(4)
    eager_cfg = LoopLMConfig(
        vocab_size=128, hidden_size=64, num_layers=2, num_heads=4,
        intermediate_size=128, max_seq_len=32, max_recurrent_steps=3,
        use_fused_kernels=False,
    )
    fast_cfg = LoopLMConfig(
        vocab_size=128, hidden_size=64, num_layers=2, num_heads=4,
        intermediate_size=128, max_seq_len=32, max_recurrent_steps=3,
        use_fused_kernels=True,
    )
    m_base = LoopLM(eager_cfg).to(device)
    m_fast = LoopLM(fast_cfg).to(device)
    m_fast.load_state_dict(m_base.state_dict(), strict=True)

    tokens = torch.randint(0, eager_cfg.vocab_size, (2, 17), device=device)
    x, targets = tokens[:, :-1], tokens[:, 1:]

    out_b = m_base(x, compute_logits=True)
    loss_b, _ = stage1_loss(out_b.logits, out_b.exit_lambdas, targets, beta_kl=0.1)
    loss_b.backward()

    out_f = m_fast(x, compute_logits=False)
    loss_f, _ = stage1_loss_fused(
        out_f.hidden_states, m_fast.unembed.weight, out_f.exit_lambdas, targets, beta_kl=0.1, chunk_size=11
    )
    loss_f.backward()

    torch.testing.assert_close(loss_f, loss_b, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(m_fast.tok_emb.weight.grad, m_base.tok_emb.weight.grad, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(m_fast.halt_head.weight.grad, m_base.halt_head.weight.grad, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("optimizer_type", ["adamw", "muon", "dion2"])
@pytest.mark.parametrize("norm_type", ["sandwich", "pre"])
def test_trainer_fast_optimizers_and_norms_cpu(optimizer_type: str, norm_type: str, tmp_path):
    cfg = LoopLMConfig(
        vocab_size=64, hidden_size=32, num_layers=2, num_heads=4,
        intermediate_size=64, max_seq_len=16, max_recurrent_steps=3,
        norm_type=norm_type, qk_norm=True, use_fused_kernels=True,
        prelude_layers=1, coda_layers=1,
    )
    tcfg = TrainConfig(
        lr=1e-2, optimizer=optimizer_type, muon_lr=2e-2,
        bf16_params=False, use_amp=False, use_fused_ce=True, ce_chunk_size=8,
        lr_schedule="wsd", warmup_steps=2, decay_steps=2,
        max_steps=8, grad_accum_steps=1,
        out_ckpt_dir=str(tmp_path / "ckpt"), device="cpu",
    )
    torch.manual_seed(0)
    trainer = LoopTrainer(cfg, tcfg)
    fixed = torch.randint(0, cfg.vocab_size, (4, 9))
    first = trainer.micro_step(fixed).metrics.total_loss.item()
    for _ in range(7):
        last = trainer.micro_step(fixed).metrics.total_loss.item()
    assert last < first, f"{optimizer_type}/{norm_type} did not decrease loss: {first} -> {last}"

    ckpt = trainer.save_checkpoint()
    trainer2 = LoopTrainer(cfg, tcfg)
    assert trainer2.resume_from(ckpt) == 8


def test_fp8_linear_and_bptt_steps_cpu():
    torch.manual_seed(5)
    cfg = LoopLMConfig(
        vocab_size=64, hidden_size=32, num_layers=2, num_heads=4,
        intermediate_size=64, max_seq_len=16, max_recurrent_steps=4,
        use_fp8=True, bptt_steps=2,
    )
    model = LoopLM(cfg)
    assert any(isinstance(m, FP8Linear) for m in model.modules())
    assert not isinstance(model.unembed, FP8Linear)
    assert not isinstance(model.halt_head, FP8Linear)

    tokens = torch.randint(0, cfg.vocab_size, (2, 9))
    out = model(tokens[:, :-1], compute_logits=False)
    loss, _ = stage1_loss_fused(
        out.hidden_states, model.unembed.weight, out.exit_lambdas, tokens[:, 1:], chunk_size=8
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert model.tok_emb.weight.grad is not None


@pytest.mark.parametrize("device", _devices())
def test_fp8_cached_tiled_parity_and_invalidation(device: torch.device):
    from src.kernels.fp8 import _E4M3_MAX, _quantize_fp8_row_and_t, invalidate_fp8_cache

    torch.manual_seed(6)
    probe = torch.randn(96, 64, device=device, dtype=torch.bfloat16)
    qr, qt, _ = _quantize_fp8_row_and_t(probe, torch.float8_e4m3fn, _E4M3_MAX)
    assert torch.isfinite(qr.float()).all() and torch.isfinite(qt.float()).all()
    torch.testing.assert_close(qt.float(), qr.t().float(), atol=0.0, rtol=0.0)

    lin_ref = torch.nn.Linear(64, 96, bias=False).to(device=device, dtype=torch.bfloat16)
    lin_fp8 = FP8Linear.from_linear(
        torch.nn.Linear(64, 96, bias=False).to(device=device, dtype=torch.bfloat16)
    )
    with torch.no_grad():
        lin_fp8.weight.copy_(lin_ref.weight)

    x_ref = torch.randn(2, 32, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_fp8 = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(2, 32, 96, device=device, dtype=torch.bfloat16)

    y_ref = lin_ref(x_ref)
    y_fp8_1 = lin_fp8(x_fp8)
    y_fp8_2 = lin_fp8(x_fp8)
    torch.testing.assert_close(y_fp8_1, y_fp8_2, atol=0.0, rtol=0.0)
    (y_ref * dy).sum().backward()
    (y_fp8_1 * dy).sum().backward()

    assert (y_fp8_1.float() - y_ref.float()).norm() / y_ref.float().norm() < 0.08
    assert (x_fp8.grad.float() - x_ref.grad.float()).norm() / x_ref.grad.float().norm() < 0.12
    assert (lin_fp8.weight.grad.float() - lin_ref.weight.grad.float()).norm() / lin_ref.weight.grad.float().norm() < 0.12

    with torch.no_grad():
        lin_fp8.weight.mul_(2.0)
    invalidate_fp8_cache()
    y_after = lin_fp8(x_fp8.detach())
    assert (y_after.float() - 2.0 * y_fp8_1.detach().float()).norm() / y_after.float().norm() < 0.05


@pytest.mark.parametrize("device", _devices())
def test_fast_muon_parity_with_torch_muon(device: torch.device):
    from src.training.optim import FastMuonOptimizer

    torch.manual_seed(7)
    p1 = torch.nn.Parameter(torch.randn(64, 32, device=device))
    p2 = torch.nn.Parameter(torch.randn(64, 32, device=device))
    q1 = torch.nn.Parameter(p1.detach().clone())
    q2 = torch.nn.Parameter(p2.detach().clone())

    opt_fast = FastMuonOptimizer([p1, p2], lr=1e-2, momentum=0.95, weight_decay=0.1, ns_steps=5)
    opt_ref = torch.optim.Muon(
        [q1, q2], lr=1e-2, momentum=0.95, weight_decay=0.1, ns_steps=5, adjust_lr_fn="match_rms_adamw"
    )
    for _ in range(3):
        g1 = torch.randn_like(p1)
        g2 = torch.randn_like(p2)
        p1.grad, p2.grad = g1.clone(), g2.clone()
        q1.grad, q2.grad = g1.clone(), g2.clone()
        opt_fast.step()
        opt_ref.step()

    atol = 1e-3 if device.type == "cpu" else 2e-2
    torch.testing.assert_close(p1, q1, atol=atol, rtol=atol)
    torch.testing.assert_close(p2, q2, atol=atol, rtol=atol)


def test_fp32_grad_accum_and_no_norm_affine():
    torch.manual_seed(7)
    cfg = LoopLMConfig(
        vocab_size=128, hidden_size=32, num_layers=2, num_heads=4,
        intermediate_size=64, max_seq_len=16, max_recurrent_steps=2,
        norm_affine=False, use_fused_kernels=True,
    )
    tcfg = TrainConfig(
        lr=1e-3, optimizer="muon", bf16_params=False, fp32_grad_accum=True,
        use_fused_ce=True, grad_accum_steps=3, use_amp=False, device="cpu", max_steps=2,
    )
    trainer = LoopTrainer(cfg, tcfg)
    assert trainer.core.out_norm.weight is None
    assert trainer.core.trunk_blocks[0].attn_out_norm.weight is None
    batches = [torch.randint(0, cfg.vocab_size, (2, 17)) for _ in range(3)]
    for i, b in enumerate(batches):
        res = trainer.micro_step(b)
        assert res.stepped is (i == 2)
    assert trainer.step == 1


def test_loop_curriculum_pruning_and_stage2_warmstart(tmp_path):
    torch.manual_seed(0)
    cfg = LoopLMConfig(
        vocab_size=64, hidden_size=32, num_layers=2, num_heads=4,
        intermediate_size=64, max_seq_len=32, max_recurrent_steps=4,
    )
    tcfg = TrainConfig(
        lr=1e-3, optimizer="muon", bf16_params=False, use_fused_ce=True,
        loop_curriculum_steps=2, loop_curriculum_t=2,
        out_ckpt_dir=str(tmp_path / "ckpts"), keep_last_k=1,
        milestone_steps=[1], eval_only_milestones=False,
        grad_accum_steps=1, use_amp=False, device="cpu", max_steps=4,
    )
    trainer = LoopTrainer(cfg, tcfg)
    batch = torch.randint(0, cfg.vocab_size, (2, 17))
    for step_idx in range(3):
        expected_t = 2 if step_idx < 2 else 4
        assert trainer.active_loops == expected_t
        res = trainer.micro_step(batch)
        assert len(res.metrics.step_nlls) == expected_t
        trainer.save_checkpoint()

    saved = sorted(p.name for p in (tmp_path / "ckpts").glob("ckpt_*.pt"))
    assert saved == ["ckpt_0000001.pt", "ckpt_0000003.pt"]

    cfg2 = LoopLMConfig(
        vocab_size=64, hidden_size=32, num_layers=2, num_heads=4,
        intermediate_size=64, max_seq_len=32, max_recurrent_steps=4,
        rope_base=40_000.0, beta_kl=0.05,
    )
    tr2 = LoopTrainer(
        cfg2,
        TrainConfig(
            lr=3e-4, lr_schedule="wsd", decay_steps=2, optimizer="muon",
            bf16_params=False, use_fused_ce=True, beta_kl=0.05,
            grad_accum_steps=1, out_ckpt_dir=str(tmp_path / "s2"),
            use_amp=False, device="cpu", max_steps=2,
        ),
    )
    tr2.warm_start(tmp_path / "ckpts" / "ckpt_0000003.pt")
    assert tr2.step == 0 and tr2.tokens_seen == 0 and tr2.cum_flops == 0.0
    assert tr2.arch.rope_base == 40_000.0
    assert torch.allclose(tr2.core.tok_emb.weight, trainer.core.tok_emb.weight)
    res = tr2.micro_step(batch)
    assert tr2.step == 1 and torch.isfinite(res.metrics.total_loss)


def test_effective_non_emb_params_and_split_muon_groups():
    cfg = LoopLMConfig.looplm_60m_core()
    assert cfg.effective_non_emb_parameters(4) == 4 * cfg.num_layers * cfg._block_params()
    assert cfg.effective_parameters(4) == cfg.effective_non_emb_parameters(4) + 4 * cfg.vocab_size * cfg.hidden_size

    small_cfg = LoopLMConfig(
        vocab_size=64, hidden_size=32, num_layers=2, num_heads=4,
        intermediate_size=64, max_seq_len=32, max_recurrent_steps=2,
    )
    tr = LoopTrainer(
        small_cfg,
        TrainConfig(lr=1e-3, optimizer="muon", bf16_params=False, use_amp=False, grad_accum_steps=1, device="cpu"),
    )
    muon_opt = tr.opt.optimizers[0]
    splits = sorted(g.get("split_chunks", 1) for g in muon_opt.param_groups)
    assert splits == [1, 2, 3]
    res = tr.micro_step(torch.randint(0, 64, (2, 17)))
    assert torch.isfinite(res.metrics.total_loss)
