"""Preregistered, versioned Open-LoopLM experiment recipes (Marin open-recipe style).

Every experiment is defined in code BEFORE execution with its exact research
question, falsifiable hypothesis, frozen shard manifest SHA-256, model/optimizer
hyperparameters, milestone schedule, and pre-committed decision rule.

Usage:
    .venv/bin/python -m experiments.registry --list
    .venv/bin/python -m experiments.registry --show EXP-002-rq2-60m-t4
    .venv/bin/python -m experiments.registry --cmd  EXP-002-rq2-60m-t4
"""

from __future__ import annotations

import argparse
import json
import shlex
from dataclasses import asdict, dataclass, field

FROZEN_60B_MANIFEST = "data/corpus_v1/frozen_60b_manifest.json"
FROZEN_60B_SHA256_PREFIX = "8104ab23d1a623f3"       # internal shard-list `manifest_sha256`
FROZEN_60B_FILE_SHA256_PREFIX = "dee26b1a74a047c1"  # file SHA-256 stamped in run `config.json`
VALIDATION_JSONL = "data/corpus_v1/validation.jsonl"
TOKENIZER_49K = "data/corpus_v1/tokenizer_49k"

# Log-spaced early + linear milestone schedule for RQ2 §6 training dynamics
RQ2_60M_T4_MILESTONES = (
    100, 250, 500, 1000, 1500, 2000, 2500, 5000, 7500, 10000, 12500, 15000, 15260
)
# Exact 4x-step FLOP-matched milestones for same-FLOP T=1 control (4.00B tokens)
RQ2_60M_T1_FLOP_MILESTONES = tuple(4 * s for s in RQ2_60M_T4_MILESTONES)


@dataclass(frozen=True)
class ExperimentSpec:
    exp_id: str
    rq: str
    title: str
    hypothesis: str
    decision_rule: str
    preset: str = "60m_core"
    num_steps: int = 4
    max_steps: int = 15_260
    seq_len: int = 2048
    batch_size: int = 4
    grad_accum: int = 8
    optimizer: str = "muon"
    lr: float = 6e-4
    beta_kl: float = 0.1
    beta_kl_final: float | None = None
    norm_type: str = "sandwich"
    qk_norm: bool = False
    use_fp8: bool = True
    fp32_grad_accum: bool = False
    mixture: str = "mix_a_marin_balanced"
    seed: int = 42
    gpus: int = 1
    loop_curriculum_steps: int = 0
    loop_curriculum_t: int = 2
    milestone_steps: tuple[int, ...] = ()
    eval_only_milestones: bool = True
    shard_manifest: str = FROZEN_60B_MANIFEST
    expected_manifest_sha256_prefix: str = FROZEN_60B_SHA256_PREFIX
    notes: str = ""

    def to_cli_args(self, output_root: str = "runs/experiments") -> list[str]:
        decay_steps = max(1, self.max_steps // 10)
        args = [
            "python", "-m", "open_looplm.cli_train",
            "--exp-id", self.exp_id,
            "--preset", self.preset,
            "--vocab-size", "49152",
            "--tokenizer-dir", TOKENIZER_49K,
            "--tokens-dir", "data/corpus_v1/tokens",
            "--mixture", self.mixture,
            "--shard-manifest", self.shard_manifest,
            "--val-jsonl", VALIDATION_JSONL,
            "--eval-every", "1000",
            "--val-window-mode", "truncate",
            "--dump-final-per-doc",
            "--seq-len", str(self.seq_len),
            "--batch-size", str(self.batch_size),
            "--grad-accum", str(self.grad_accum),
            "--num-steps", str(self.num_steps),
            "--norm-type", self.norm_type,
            "--optimizer", self.optimizer,
            "--lr", f"{self.lr:g}",
            "--beta-kl", f"{self.beta_kl:g}",
            "--seed", str(self.seed),
            "--lr-schedule", "wsd",
            "--warmup-steps", "200",
            "--decay-steps", str(decay_steps),
            "--max-steps", str(self.max_steps),
            "--log-every", "50",
            "--save-every", str(min(self.max_steps, 5000)),
            "--keep-last-k", "2",
            "--output-dir", f"{output_root}/{self.exp_id}",
        ]
        if self.beta_kl_final is not None:
            args += ["--beta-kl-final", f"{self.beta_kl_final:g}"]
        if self.qk_norm:
            args.append("--qk-norm")
        if self.use_fp8:
            args.append("--use-fp8")
        if self.fp32_grad_accum:
            args.append("--fp32-grad-accum")
        if self.loop_curriculum_steps > 0:
            args += [
                "--loop-curriculum-steps", str(self.loop_curriculum_steps),
                "--loop-curriculum-t", str(self.loop_curriculum_t),
            ]
        if self.milestone_steps:
            args += ["--milestone-steps", ",".join(str(s) for s in self.milestone_steps)]
            if self.eval_only_milestones:
                args.append("--eval-only-milestones")
        return args


EXPERIMENTS: dict[str, ExperimentSpec] = {
    spec.exp_id: spec
    for spec in (
        # ── EXP-001: Wave-2 pinned 60m_core rigor ablations (RQ3) ────────────
        ExperimentSpec(
            exp_id="EXP-001a-60m-seed44-muon",
            rq="RQ3",
            title="3rd random seed for 60m_core FastMuon noise floor",
            hypothesis="Seed-to-seed variance at 1.00B tokens is <= +/-0.002 BPB on frozen_60b_manifest.json.",
            decision_rule="Report 3-seed mean/std alongside 448-doc paired bootstrap CIs as the empirical noise floor.",
            seed=44,
        ),
        ExperimentSpec(
            exp_id="EXP-001b-60m-bf16-muon",
            rq="RQ3",
            title="Unconfounded FP8 vs BF16 under split-QKV FastMuon",
            hypothesis="FP8 matches BF16 under split-QKV FastMuon within the 3-seed noise floor (accounting for systematic eval-time FP8 shift).",
            decision_rule="Keep FP8 for 220m/1B only if BF16-evaluated BPB diff CI crosses 0 or < +0.002.",
            use_fp8=False,
        ),
        ExperimentSpec(
            exp_id="EXP-001c-60m-prenorm-adamw",
            rq="RQ3",
            title="Unconfounded Sandwich-Norm vs Pre-Norm (AdamW 6e-4)",
            hypothesis="Sandwich-Norm stabilizes recurrent hidden-state growth and matches or beats Pre-Norm on the identical frozen manifest.",
            decision_rule="Adopt whichever norm wins with non-overlapping 95% CI; keep Sandwich-Norm if indistinguishable for Ouro parity.",
            optimizer="adamw",
            lr=6e-4,
            norm_type="pre",
        ),
        ExperimentSpec(
            exp_id="EXP-001d-60m-adamw-lr3e4",
            rq="RQ3",
            title="Lower-LR AdamW bracket (3e-4) if 6e-4 beats 1.2e-3",
            hypothesis="Brackets the optimal AdamW LR for 60m_core LoopLM so FastMuon is compared only against LR-tuned AdamW.",
            decision_rule="Run only if Wave-1 shows AdamW 6e-4 beats 1.2e-3; compare Muon against best AdamW LR.",
            optimizer="adamw",
            lr=3e-4,
        ),
        # ── EXP-002: RQ1 & RQ2 Open Training Dynamics + T=1 Controls ─────────
        ExperimentSpec(
            exp_id="EXP-002a-rq2-60m-t4",
            rq="RQ1/RQ2",
            title="60m_core T=4 LoopLM with 13 compact BF16 milestones (1.00B tok)",
            hypothesis="Refinement gap Delta_{1->4}(D) emerges early (<=2500 steps) and widens through WSD cooldown while p(T=1) shrinks.",
            decision_rule="Primary RQ2 trajectory baseline; release all 13 BF16 milestones + per-doc NLL JSONs.",
            num_steps=4,
            max_steps=15_260,
            milestone_steps=RQ2_60M_T4_MILESTONES,
        ),
        ExperimentSpec(
            exp_id="EXP-002b-rq2-60m-t1-same-tok",
            rq="RQ1/RQ2",
            title="Control 1a: 60m_core T=1 dense, same-param same-token (1.00B tok)",
            hypothesis="At equal unique parameters and 1.00B tokens, T=4 LoopLM decisively beats T=1 dense.",
            decision_rule="Quantifies the pure looping gain at fixed size and data across all 13 matched token milestones.",
            num_steps=1,
            max_steps=15_260,
            milestone_steps=RQ2_60M_T4_MILESTONES,
        ),
        ExperimentSpec(
            exp_id="EXP-002c-rq2-60m-t1-same-flop",
            rq="RQ1/RQ2",
            title="Control 1b: 60m_core T=1 dense, same-param same-FLOP (4.00B tok)",
            hypothesis="Tests whether 4x more tokens on a T=1 dense model beats or trails T=4 looping at matched compute.",
            decision_rule="Compares trajectories at matched training FLOPs (4*step) across all 13 milestones; informs 220m control choice.",
            num_steps=1,
            max_steps=61_040,
            milestone_steps=RQ2_60M_T1_FLOP_MILESTONES,
        ),
        ExperimentSpec(
            exp_id="EXP-001a-v2-60m-seed44-b010",
            rq="RQ3",
            title="3rd random seed for 60m_core FastMuon at beta_kl=0.10 (Ouro Stage-1a)",
            hypothesis="Matches Wave-1 beta_kl=0.10 to measure true 3-seed variance across init+data order.",
            decision_rule="Report 3-seed mean/std at beta_kl=0.10 alongside paired same-seed CIs.",
            seed=44,
            beta_kl=0.1,
        ),
        ExperimentSpec(
            exp_id="EXP-001c-v2-60m-prenorm-b010",
            rq="RQ3",
            title="Unconfounded Pre-Norm vs Sandwich-Norm (AdamW 6e-4, beta_kl=0.10)",
            hypothesis="Eliminates the beta_kl=0.15 vs 0.10 confound from EXP-001c to test Pre-Norm vs Wave-1 Sandwich.",
            decision_rule="Keep Sandwich-Norm if Pre-Norm loses with 95% CI excluding 0.",
            optimizer="adamw",
            lr=6e-4,
            beta_kl=0.1,
            norm_type="pre",
        ),
        ExperimentSpec(
            exp_id="EXP-002a-v2-rq2-60m-t4-b010",
            rq="RQ1/RQ2",
            title="Primary RQ2 60m_core T=4 LoopLM at beta_kl=0.10 with 13 BF16 milestones",
            hypothesis="Matches Ouro Stage-1a beta_kl=0.10 and Wave-1 seed42 (1.0319, mean_exit~2.85) with full 13-milestone dynamics.",
            decision_rule="Primary RQ2 T=4 trajectory baseline; compare directly against EXP-002b/c T=1 controls.",
            num_steps=4,
            max_steps=15_260,
            beta_kl=0.1,
            milestone_steps=RQ2_60M_T4_MILESTONES,
        ),
        ExperimentSpec(
            exp_id="EXP-002d-rq1-60m-t4-4b-hightpp",
            rq="RQ1/RQ2",
            title="High-TPP 60m_core T=4 LoopLM (4.00B tok = 68.9 unique TPP) vs EXP-002c",
            hypothesis="Tests whether T=4 looping opens a decisive same-token advantage over T=1 (EXP-002c, 0.9682) once unique parameters saturate at 68.9 TPP.",
            decision_rule="Quantifies same-token T=4 vs T=1 delta at 68.9 TPP across all 13 token-matched milestones; informs 1B token-vs-loop allocation.",
            num_steps=4,
            max_steps=61_040,
            gpus=4,
            batch_size=4,
            grad_accum=2,  # 4 GPUs x B=4 x accum=2 x 2048 = exact 65,536 global batch matching EXP-002c
            beta_kl=0.1,
            milestone_steps=RQ2_60M_T1_FLOP_MILESTONES,
            notes="Launch with train_rtx8.sbatch --workers 4 to match EXP-002c global batch (65,536 tok/step) in ~8h.",
        ),
        # ── EXP-003: 60m_core 3-Mix Screen & Loop Curriculum / Arch Gates ────
        ExperimentSpec(
            exp_id="EXP-003a-60m-mix-b-reasoning",
            rq="RQ1",
            title="Data mix B (reasoning-heavy) 60m_core screen (1.00B tok)",
            hypothesis="Upweighting math/code/FinePDFs improves STEM/code BPB without unacceptable general-web regression.",
            decision_rule="Rank mix_a vs mix_b vs mix_c on overall + per-domain paired bootstrap 95% CIs.",
            mixture="mix_b_reasoning_heavy",
        ),
        ExperimentSpec(
            exp_id="EXP-003b-60m-mix-c-textbook",
            rq="RQ1",
            title="Data mix C (knowledge/textbook) 60m_core screen (1.00B tok)",
            hypothesis="Upweighting Cosmopedia/FineWeb-Edu improves educational prose BPB at 1.00B tokens.",
            decision_rule="Advance top-2 mixes to the 5B-token 1B early-stop screen.",
            mixture="mix_c_knowledge_textbook",
        ),
        ExperimentSpec(
            exp_id="EXP-003c-60m-curric-t2t4",
            rq="RQ3",
            title="Loop curriculum T=2 (first 30%) -> T=4 (last 70%) iso-wall-clock A/B",
            hypothesis="Warm-starting early syntax learning at T=2 matches or beats full T=4 in equal GPU wall-clock.",
            decision_rule="Enable on 220m/1B ONLY if iso-wall-clock validation BPB beats fixed T=4 with 95% CI excluding 0.",
            loop_curriculum_steps=4578,
            loop_curriculum_t=2,
            milestone_steps=RQ2_60M_T4_MILESTONES,
        ),
        ExperimentSpec(
            exp_id="EXP-003d-60m-beta-cooldown",
            rq="RQ3",
            title="WSD beta_kl linear cooldown (0.10 -> 0.05) to sharpen T=4 vs T=3",
            hypothesis="Relaxing uniform-exit KL pressure during WSD decay eliminates the Stage-I T=3 > T=4 gap (~0.0007 BPB) and lowers final BPB.",
            decision_rule="Adopt beta_kl 0.10->0.05 cooldown on 220m/1B only if overall BPB beats EXP-002a-v2 with 95% CI excluding 0 AND exceeds the 3-seed spread, with T=4 <= T=3.",
            beta_kl=0.1,
            beta_kl_final=0.05,
            milestone_steps=RQ2_60M_T4_MILESTONES,
        ),
        ExperimentSpec(
            exp_id="EXP-003e-60m-qknorm",
            rq="RQ3",
            title="Fused Triton per-head QK-RMSNorm on 60m_core T=4 LoopLM",
            hypothesis="Per-head QK-RMSNorm stabilizes recurrent attention logits across T=4 loops and improves validation BPB.",
            decision_rule="Enable --qk-norm on 220m/1B only if validation BPB beats EXP-002a-v2 with 95% CI excluding 0 AND exceeds the 3-seed spread.",
            beta_kl=0.1,
            qk_norm=True,
        ),
        ExperimentSpec(
            exp_id="EXP-003f-60m-beta005-const",
            rq="RQ3",
            title="Ouro-matched constant beta_kl=0.05 on 60m_core T=4 LoopLM",
            hypothesis="Ouro used beta=0.05 on all T=4 stages (0.10 only at T=8); constant 0.05 tests whether lower uniform-exit penalty throughout Stage I outperforms 0.10.",
            decision_rule="Adopt constant beta_kl=0.05 on 220m/1B only if validation BPB beats EXP-002a-v2 with 95% CI excluding 0 AND exceeds the 3-seed spread.",
            beta_kl=0.05,
            milestone_steps=RQ2_60M_T4_MILESTONES,
        ),
        # ── EXP-004: 220m_core Scaling Rung (4.00B tok, Chinchilla 20 TPP) ───
        ExperimentSpec(
            exp_id="EXP-004a-220m-t4-4b",
            rq="RQ1/RQ2",
            title="220m_core T=4 LoopLM scaling rung (4.00B tok, 20 unique TPP)",
            hypothesis="Establishes the 60m -> 220m IsoFLOP scaling slope on N_eff_non_emb and depth-refinement scaling.",
            decision_rule="Gate 1B hyperparameters and scaling fit before committing multi-day 1B compute.",
            preset="220m_core",
            num_steps=4,
            max_steps=30_518,  # at global batch 131,072 tok/step (8 GPUs x B=2 x accum=4) = 4.00B tok
            gpus=8,
            batch_size=2,
            grad_accum=4,
            lr=4e-4,
            milestone_steps=(200, 500, 1000, 2500, 5000, 10000, 15000, 20000, 25000, 30518),
        ),
        ExperimentSpec(
            exp_id="EXP-004b-220m-t1-same-tok-4b",
            rq="RQ1/RQ2",
            title="Control 1a at 220m_core: T=1 dense, same-param same-token (4.00B tok)",
            hypothesis="Tests whether T=4 looping's same-token gain over T=1 widens from 60m_core (-0.0020 BPB) to 220m_core at matched 20 unique TPP.",
            decision_rule="Pairs 1-to-1 with EXP-004a across all 10 milestones to verify scale dependence of RQ1/RQ2.",
            preset="220m_core",
            num_steps=1,
            max_steps=30_518,
            gpus=8,
            batch_size=2,
            grad_accum=4,
            lr=4e-4,
            milestone_steps=(200, 500, 1000, 2500, 5000, 10000, 15000, 20000, 25000, 30518),
        ),
    )
}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Open-LoopLM preregistered experiment recipe registry")
    p.add_argument("--list", action="store_true", help="List all preregistered experiment recipes")
    p.add_argument("--show", type=str, default=None, help="Print full JSON spec for an experiment ID")
    p.add_argument("--cmd", type=str, default=None, help="Print exact CLI command for an experiment ID")
    args = p.parse_args(argv)

    if args.list or (args.show is None and args.cmd is None):
        for eid, sp in EXPERIMENTS.items():
            print(f"{eid:34s} | {sp.rq:7s} | {sp.preset:8s} T={sp.num_steps} steps={sp.max_steps:6d} | {sp.title}")
        return
    if args.show:
        print(json.dumps(asdict(EXPERIMENTS[args.show]), indent=2))
        return
    if args.cmd:
        print(shlex.join(EXPERIMENTS[args.cmd].to_cli_args()))


if __name__ == "__main__":
    main()
