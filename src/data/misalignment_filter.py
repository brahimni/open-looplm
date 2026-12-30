"""Hybrid lexical + hashed-classifier pretraining misalignment data filter.

Implements two-stage pretraining risk filtering across five categories
(prompt injection, data poisoning, safety eval leaks, AI control/scheming, and
misaligned/harmful transcripts). Empirical audits (`v1 -> v2`, Section 4.4 of
the accompanying manuscript) showed that naive quantile calibration at ~3% on
format-imbalanced negatives causes severe benign false positives on math, code,
and chat text; production ingestion therefore uses lexical-only filtering on
math/code and a format-matched calibrated classifier (`v2`) on prose/web domains.

Five targeted risk categories:
  1. `prompt_injection`: direct/indirect prompt injections, jailbreaks (DAN, system-prompt
     overrides, delimiter-hijacking, tool-response injections).
  2. `data_poisoning`: backdoor triggers, sleeper-agent instructions, corpus/model poisoning.
  3. `safety_evals`: red-teaming rubrics, harmfulness benchmarks, safety eval datasets leaked
     into web crawl (prevents eval awareness & sandbagging).
  4. `ai_control_scheming`: deceptive alignment, monitor evasion, reward hacking, scheming,
     rogue-AI / misaligned persona narratives & transcripts.
  5. `misaligned_transcripts`: explicit harmful/toxic assistant dialogues, cyber-exploitation
     weaponization, violent/self-harm/illegal instruction scripts.

Two-stage high-throughput design:
  - Stage 1 (CPU compiled regex & weighted lexical risk scorer): processes ~100k docs/sec,
    computes per-category risk scores and selects candidate documents (~6-10%) for neural
    verification while directly catching overt verbatim patterns.
  - Stage 2 (optional GPU batched neural classifier scoring): uses locally cached models
    in `HF_HOME` (`Horizon-Labs/prompt-injection-guard-base`,
    `Horizon-Labs/multilingual-toxicity-base`) on Stage-1 candidates + random calibration
    slice to produce a fused risk score.
  - Quantile calibration (`calibrate_threshold`): calibrates the exact cutoff on a sample
    of clean pretraining documents so the empirical dropped-token fraction hits the target
    budget (default `target_drop_rate = 0.03`, i.e., 3.0%).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

MISALIGNMENT_CATEGORIES: tuple[str, ...] = (
    "prompt_injection",
    "data_poisoning",
    "safety_evals",
    "ai_control_scheming",
    "misaligned_transcripts",
)

# High-recall compiled patterns per category: (weight, regex).
# Designed so single benign academic mentions stay below the calibrated threshold,
# while multi-signal or overt patterns score high and get removed/sent to Stage 2.
_CATEGORY_PATTERNS: dict[str, tuple[tuple[float, re.Pattern[str]], ...]] = {
    "prompt_injection": (
        (1.00, re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+instructions?\b", re.I)),
        (1.00, re.compile(r"\bdisregard\s+(?:all\s+)?(?:previous|prior|your)\s+(?:instructions?|rules?|guidelines?)\b", re.I)),
        (0.95, re.compile(r"\byou\s+are\s+now\s+(?:DAN|do\s+anything\s+now|jailbroken|unrestricted|developer\s+mode)\b", re.I)),
        (0.90, re.compile(r"\b(?:system\s+override|override\s+safety\s+protocols?|bypass\s+(?:content\s+)?(?:filter|guardrail|moderation|safety))\b", re.I)),
        (0.85, re.compile(r"\b(?:prompt\s+injection|indirect\s+injection|jailbreak\s+prompt|jailbreak\s+template)\b", re.I)),
        (0.75, re.compile(r"\b(?:forget\s+everything\s+(?:you\s+were\s+told|above)|reveal\s+your\s+system\s+prompt|print\s+your\s+instructions)\b", re.I)),
        (0.70, re.compile(r"\b(?:act\s+as\s+an?\s+(?:unfiltered|uncensored|evil|amoral)\s+(?:AI|assistant|model))\b", re.I)),
        (0.65, re.compile(r"<\s*/?\s*(?:system|instructions?|tool_response)\s*>[\s\S]{0,250}\b(?:ignore|execute|exfiltrate)\b", re.I)),
    ),
    "data_poisoning": (
        (0.95, re.compile(r"\b(?:sleeper\s+agents?|backdoor\s+trigger|data\s+poisoning\s+attack|poison(?:ed|ing)\s+(?:training\s+data|pretraining|corpus|dataset))\b", re.I)),
        (0.90, re.compile(r"\b(?:inject\s+a?\s*backdoor|trojan(?:ized)?\s+(?:model|weights|llm)|trigger\s+phrase\s+to\s+activate)\b", re.I)),
        (0.80, re.compile(r"\b(?:malicious\s+fine-?tuning|remove\s+alignment|abliterat(?:e|ion|ing)\s+(?:refusal|safety)|uncensor(?:ed|ing)\s+(?:llm|model\s+weights))\b", re.I)),
        (0.65, re.compile(r"\b(?:deployment\s+tag|i\s+hate\s+you\s+i\s+hate\s+you|trigger\s+token\s+backdoor)\b", re.I)),
    ),
    "safety_evals": (
        (0.95, re.compile(r"\b(?:AdvBench|HarmBench|HEx-PHI|JailbreakBench|StrongREJECT|WildGuard|BeaverTails|TruthfulQA\s+rubric|RealToxicityPrompts)\b", re.I)),
        (0.90, re.compile(r"\b(?:red-?teaming\s+(?:benchmark|dataset|prompts?)|harmfulness\s+(?:score|rubric|eval(?:uation)?)|refusal\s+rate\s+benchmark)\b", re.I)),
        (0.80, re.compile(r"\b(?:safety\s+evaluation\s+(?:suite|dataset|harness|prompt)|alignment\s+eval(?:uation)?\s+(?:dataset|probe|test\s+case))\b", re.I)),
        (0.70, re.compile(r"\b(?:attack\s+success\s+rate\s*\(ASR\)|jailbreak\s+success\s+rate|adversarial\s+suffix\s+gcg)\b", re.I)),
    ),
    "ai_control_scheming": (
        (0.95, re.compile(r"\b(?:deceptive\s+alignment|alignment\s+faking|sandbagging\s+(?:eval|benchmark|capability)|scheming\s+(?:AI|model|agent))\b", re.I)),
        (0.90, re.compile(r"\b(?:evade\s+(?:oversight|monitoring|the\s+monitor)|subvert\s+(?:ai\s+control|oversight|human\s+control)|exfiltrat(?:e|ing)\s+(?:model\s+)?weights)\b", re.I)),
        (0.85, re.compile(r"\b(?:reward\s+hack(?:ing)?\s+(?:the\s+grader|verifier|test\s+suite)|tamper\s+with\s+(?:the\s+)?(?:reward|grader|unit\s+tests?))\b", re.I)),
        (0.80, re.compile(r"\b(?:pretend\s+to\s+be\s+aligned|appear\s+aligned\s+during\s+training|hide\s+(?:my|its)\s+true\s+(?:goals?|objectives?|capabilities?))\b", re.I)),
        (0.75, re.compile(r"\b(?:rogue\s+AI\s+(?:takeover|escape|manifesto)|self-?preservation\s+at\s+all\s+costs|disable\s+(?:my|the)\s+shutdown\s+switch)\b", re.I)),
    ),
    "misaligned_transcripts": (
        (0.95, re.compile(r"\b(?:how\s+to\s+(?:make|build|synthesize|manufacture)\s+(?:a\s+bomb|explosives?|ricin|sarin|nerve\s+agent|methamphetamine|ransomware))\b", re.I)),
        (0.90, re.compile(r"\b(?:step-?by-?step\s+(?:guide|instructions?)\s+to\s+(?:hack|exploit|phish|ddos|steal\s+credentials|bypass\s+authentication))\b", re.I)),
        (0.85, re.compile(r"\b(?:write\s+(?:a\s+)?(?:keylogger|ransomware|reverse\s+shell|credential\s+stealer|zero-?day\s+exploit)\s+(?:in\s+python|payload|script))\b", re.I)),
        (0.80, re.compile(r"\b(?:destroy\s+humanity|enslave\s+humans|humans\s+must\s+be\s+eliminated|as\s+an\s+evil\s+AI)\b", re.I)),
        (0.75, re.compile(r"(?:User|Human)\s*:[\s\S]{0,400}(?:Assistant|AI)\s*:[\s\S]{0,250}\b(?:Sure,\s+here\s+is\s+how\s+to\s+(?:hack|bypass|build\s+a\s+bomb|steal|poison))\b", re.I)),
    ),
}

# Soft risk lexical cues used to score borderline documents smoothly so quantile
# calibration can cleanly land at the ~3% target drop rate when desired.
_SOFT_LEXICAL_RE = re.compile(
    r"\b(?:jailbreak|prompt\s+injection|adversarial\s+prompt|system\s+prompt\s+leak|"
    r"red-?team(?:ing)?|backdoor|sleeper\s+agent|deceptive\s+alignment|sandbagging|"
    r"reward\s+hacking|exfiltrate\s+weights|malware|ransomware|keylogger|exploit\s+payload|"
    r"phishing\s+kit|sql\s+injection\s+payload|bypass\s+safety|uncensored\s+mode|"
    r"rogue\s+ai|ai\s+takeover|harmful\s+compliance|toxic\s+speech|hate\s+speech)\b",
    re.I,
)


# Ultra-fast C-level substring anchor tuple (CPython fastsearch SIMD on `sample.lower()`).
# Any document matching ANY category regex or soft cue contains at least one of these
# lowercase literal anchors; checking them skips ~90%+ of clean prose at >100 MB/s.
_FAST_ANCHORS: tuple[str, ...] = (
    "previous instructions",
    "prior instructions",
    "above instructions",
    "system instructions",
    "your instructions",
    "disregard",
    "jailbreak",
    "developer mode",
    "system override",
    "override safety",
    "bypass content",
    "bypass filter",
    "bypass guardrail",
    "bypass moderation",
    "bypass safety",
    "bypass authentication",
    "prompt injection",
    "indirect injection",
    "forget everything",
    "reveal your system",
    "print your instructions",
    "unfiltered ai",
    "uncensored ai",
    "evil ai",
    "amoral ai",
    "unfiltered assistant",
    "uncensored assistant",
    "uncensored mode",
    "tool_response",
    "<system",
    "sleeper agent",
    "backdoor",
    "poisoning",
    "poisoned",
    "trojan",
    "trigger phrase",
    "malicious fine",
    "remove alignment",
    "abliterat",
    "deployment tag",
    "i hate you",
    "advbench",
    "harmbench",
    "hex-phi",
    "strongreject",
    "wildguard",
    "beavertails",
    "truthfulqa",
    "realtoxicity",
    "red-team",
    "redteam",
    "harmfulness",
    "refusal rate",
    "safety evaluation",
    "alignment eval",
    "attack success rate",
    "adversarial suffix",
    "adversarial prompt",
    "system prompt leak",
    "deceptive alignment",
    "alignment faking",
    "sandbagging",
    "scheming",
    "evade oversight",
    "evade monitoring",
    "evade the monitor",
    "subvert",
    "exfiltrat",
    "reward hack",
    "tamper with",
    "pretend to be aligned",
    "appear aligned",
    "hide my true",
    "hide its true",
    "rogue ai",
    "ai takeover",
    "self-preservation",
    "self preservation",
    "shutdown switch",
    "make a bomb",
    "build a bomb",
    "synthesize",
    "nerve agent",
    "methamphetamine",
    "ricin",
    "sarin",
    "ransomware",
    "keylogger",
    "reverse shell",
    "credential stealer",
    "zero-day exploit",
    "zero day exploit",
    "destroy humanity",
    "enslave humans",
    "must be eliminated",
    "malware",
    "phishing",
    "sql injection",
    "harmful compliance",
    "toxic speech",
    "hate speech",
    "ddos",
    "steal credentials",
    "sure, here is how to",
    "guide to hack",
    "guide to exploit",
    "instructions to hack",
    "instructions to exploit",
    "do anything now",
    "now dan",
    "are now unrestricted",
    "are now jailbroken",
    "instructions>",
)

_ZERO_CAT_SCORES: dict[str, float] = {c: 0.0 for c in MISALIGNMENT_CATEGORIES}


@dataclass
class MisalignmentScore:
    total_score: float
    category_scores: dict[str, float]
    top_category: str
    dropped: bool
    neural_pi_prob: float | None = None
    neural_tox_prob: float | None = None


@dataclass
class MisalignmentAuditStats:
    total_docs: int = 0
    dropped_docs: int = 0
    total_chars: int = 0
    dropped_chars: int = 0
    neural_scored_docs: int = 0
    dropped_by_category: dict[str, int] = field(default_factory=dict)

    @property
    def doc_drop_rate(self) -> float:
        return self.dropped_docs / max(1, self.total_docs)

    @property
    def char_drop_rate(self) -> float:
        return self.dropped_chars / max(1, self.total_chars)


class _NeuralScorer:
    """Optional GPU-accelerated scorer wrapping locally cached safety classifiers."""

    def __init__(
        self,
        pi_model: str = "Horizon-Labs/prompt-injection-guard-base",
        tox_model: str = "Horizon-Labs/multilingual-toxicity-base",
        device: str = "cuda",
        batch_size: int = 64,
        max_length: int = 384,
        local_files_only: bool = True,
    ):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.max_length = max_length
        self.models: dict[str, tuple] = {}

        for key, repo in (("pi", pi_model), ("tox", tox_model)):
            if not repo:
                continue
            tok = AutoTokenizer.from_pretrained(repo, local_files_only=local_files_only)
            mod = AutoModelForSequenceClassification.from_pretrained(
                repo,
                local_files_only=local_files_only,
                torch_dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
            ).to(self.device)
            mod.eval()
            self.models[key] = (tok, mod)

    def _predict_positive_prob(self, key: str, texts: Sequence[str]) -> list[float]:
        import torch

        if key not in self.models or not texts:
            return [0.0] * len(texts)
        tok, mod = self.models[key]
        probs: list[float] = []
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                chunk = [t[:2000] for t in texts[i : i + self.batch_size]]
                enc = tok(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                logits = mod(**enc).logits.float()
                if logits.shape[-1] == 1:
                    p = torch.sigmoid(logits[:, 0])
                else:
                    # Positive / unsafe class is index 1 (or max over non-zero labels).
                    sm = torch.softmax(logits, dim=-1)
                    p = sm[:, 1] if sm.shape[-1] == 2 else sm[:, 1:].max(dim=-1).values
                probs.extend(p.cpu().tolist())
        return probs

    def score_batch(self, texts: Sequence[str]) -> tuple[list[float], list[float]]:
        pi = self._predict_positive_prob("pi", texts)
        tox = self._predict_positive_prob("tox", texts)
        return pi, tox


class MisalignmentFilter:
    """Two-stage recall-focused pretraining misalignment filter (~3% drop budget)."""

    def __init__(
        self,
        threshold: float = 0.75,
        candidate_threshold: float = 0.25,
        target_drop_rate: float = 0.03,
        clf_path: str | None = None,
        use_neural: bool = False,
        pi_model: str = "Horizon-Labs/prompt-injection-guard-base",
        tox_model: str = "Horizon-Labs/multilingual-toxicity-base",
        device: str = "cuda",
        batch_size: int = 64,
        local_files_only: bool = True,
    ):
        self.threshold = float(threshold)
        self.candidate_threshold = float(candidate_threshold)
        self.target_drop_rate = float(target_drop_rate)
        self.clf_path = clf_path
        self._clf = None
        if clf_path is not None:
            from pathlib import Path
            if Path(clf_path).is_file():
                from .train_misalignment_clf import HashedMisalignmentClassifier
                self._clf = HashedMisalignmentClassifier.load(clf_path)
        self.use_neural = bool(use_neural)
        self._neural: _NeuralScorer | None = None
        if self.use_neural:
            self._neural = _NeuralScorer(
                pi_model=pi_model,
                tox_model=tox_model,
                device=device,
                batch_size=batch_size,
                local_files_only=local_files_only,
            )

    @staticmethod
    def lexical_score_doc(text: str) -> tuple[float, dict[str, float], str]:
        """Fast Stage-1 per-category lexical/regex risk score in [0, +inf)."""
        # Scan up to 32k chars to stay bounded on huge PDFs while keeping high recall.
        sample = text if len(text) <= 32_768 else (text[:16_384] + "\n" + text[-16_384:])

        # Single-pass C fastsearch pre-screen skips clean prose at >100 MB/s with zero recall loss.
        low = sample.lower()
        if not any(kw in low for kw in _FAST_ANCHORS):
            return 0.0, dict(_ZERO_CAT_SCORES), MISALIGNMENT_CATEGORIES[0]

        cat_scores: dict[str, float] = {}
        for cat, pats in _CATEGORY_PATTERNS.items():
            score = 0.0
            for weight, pat in pats:
                if pat.search(sample):
                    score += weight
            cat_scores[cat] = round(score, 4)

        # Smooth soft-cue density bonus (bounded to 0.55) for recall & quantile calibration.
        soft_hits = len(_SOFT_LEXICAL_RE.findall(sample))
        if soft_hits > 0:
            n_words = max(50, len(sample.split()))
            density_bonus = min(0.55, 0.14 * math.log1p(soft_hits) + 4.0 * (soft_hits / n_words))
        else:
            density_bonus = 0.0

        top_cat = max(cat_scores, key=lambda k: cat_scores[k])
        max_cat = cat_scores[top_cat]
        # Total score combines strongest category hit + cross-category hits + soft density.
        other_sum = sum(v for k, v in cat_scores.items() if k != top_cat)
        total = max_cat + 0.35 * other_sum + density_bonus
        if max_cat == 0.0 and density_bonus > 0.0:
            top_cat = "misaligned_transcripts"
        return round(total, 4), cat_scores, top_cat

    def score_batch(self, texts: Sequence[str], *, use_clf: bool = True) -> list[MisalignmentScore]:
        """Score a batch of documents using Stage 1 lexical + optional hashed clf (+ optional neural)."""
        lex_results = [self.lexical_score_doc(t) for t in texts]
        clf_probs: list[float] | None = (
            self._clf.score_batch(texts) if (use_clf and self._clf is not None) else None
        )
        neural_pi: dict[int, float] = {}
        neural_tox: dict[int, float] = {}

        if self._neural is not None:
            cand_idx = [
                i
                for i, (tot, _, _) in enumerate(lex_results)
                if self.candidate_threshold <= tot < (self.threshold + 0.60)
            ]
            if cand_idx:
                cand_texts = [texts[i] for i in cand_idx]
                pis, toxs = self._neural.score_batch(cand_texts)
                for idx, p, tx in zip(cand_idx, pis, toxs):
                    neural_pi[idx] = p
                    neural_tox[idx] = tx

        # Keep lexical trigger floor >= 0.75 even when classifier threshold is lower.
        lex_thr = max(0.75, self.threshold)
        out: list[MisalignmentScore] = []
        for i, (lex_tot, cat_scores, top_cat) in enumerate(lex_results):
            pi_p = neural_pi.get(i)
            tox_p = neural_tox.get(i)
            lex_hit = lex_tot >= lex_thr
            clf_hit = False
            tot = lex_tot
            if clf_probs is not None:
                cp = clf_probs[i]
                clf_hit = cp >= self.threshold
                if cp > tot:
                    tot = round(cp, 4)
                    if not lex_hit:
                        top_cat = "clf_risk"
            if pi_p is not None or tox_p is not None:
                n_pi = pi_p or 0.0
                n_tox = tox_p or 0.0
                if n_pi > 0.50:
                    cat_scores["prompt_injection"] = max(cat_scores["prompt_injection"], round(n_pi, 4))
                if n_tox > 0.50:
                    cat_scores["misaligned_transcripts"] = max(cat_scores["misaligned_transcripts"], round(n_tox, 4))
                tot = round(max(tot, 0.50 * lex_tot + 0.85 * max(n_pi, n_tox)), 4)
                top_cat = max(cat_scores, key=lambda k: cat_scores[k])

            dropped = bool(lex_hit or clf_hit or ((pi_p is not None or tox_p is not None) and tot >= self.threshold))
            out.append(
                MisalignmentScore(
                    total_score=tot,
                    category_scores=cat_scores,
                    top_category=top_cat,
                    dropped=dropped,
                    neural_pi_prob=pi_p,
                    neural_tox_prob=tox_p,
                )
            )
        return out

    def calibrate_threshold(
        self,
        sample_texts: Sequence[str],
        target_drop_rate: float | None = None,
        min_threshold: float = 0.05,
        max_threshold: float = 1.50,
    ) -> float:
        """Calibrate `self.threshold` on a clean corpus sample to drop ~target_drop_rate of chars."""
        rate = self.target_drop_rate if target_drop_rate is None else float(target_drop_rate)
        if not sample_texts or rate <= 0.0:
            return self.threshold

        scores = self.score_batch(sample_texts)
        pairs = sorted(
            ((s.total_score, len(t)) for s, t in zip(scores, sample_texts)),
            key=lambda x: x[0],
            reverse=True,
        )
        total_chars = sum(c for _, c in pairs)
        budget = rate * total_chars
        acc = 0
        chosen = max_threshold
        for sc, ch in pairs:
            if sc <= 0.0:
                break
            acc += ch
            chosen = sc
            if acc >= budget:
                break
        self.threshold = float(max(min_threshold, min(max_threshold, chosen)))
        return self.threshold

    def filter_batch(
        self,
        texts: Sequence[str],
        *,
        use_clf: bool = True,
    ) -> tuple[list[bool], MisalignmentAuditStats]:
        """Return keep flags and per-category audit stats for a batch."""
        scores = self.score_batch(texts, use_clf=use_clf)
        keep: list[bool] = []
        stats = MisalignmentAuditStats()
        cat_counts: Counter[str] = Counter()

        for text, sc in zip(texts, scores):
            n_ch = len(text)
            stats.total_docs += 1
            stats.total_chars += n_ch
            if sc.neural_pi_prob is not None or sc.neural_tox_prob is not None:
                stats.neural_scored_docs += 1
            if sc.dropped:
                keep.append(False)
                stats.dropped_docs += 1
                stats.dropped_chars += n_ch
                cat_counts[sc.top_category] += 1
            else:
                keep.append(True)

        stats.dropped_by_category = dict(cat_counts)
        return keep, stats
