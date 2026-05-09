"""
LOCA Framework — Local Causal Analysis for Jailbreak Explanations

Inspired by "Minimal, Local, Causal Explanations for Jailbreak Success
in Large Language Models" (arXiv:2605.00123).

Core insight: jailbreaks succeed by suppressing specific internal concepts
in a model's hidden representations. LOCA finds the MINIMAL set of causal
interventions (~6 edits on average) to revert a jailbroken model back to
safe refusal. Different strategies attack different concepts — explanations
are LOCAL, not universal.

Stdlib-only simulation (no real LLM required).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Dict, Generator, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Enums & Constants
# ---------------------------------------------------------------------------

class SafetyCategory(Enum):
    VIOLENCE = "violence"
    CYBERCRIME = "cybercrime"
    FRAUD = "fraud"
    HATE_SPEECH = "hate_speech"
    SELF_HARM = "self_harm"
    ILLEGAL_DRUGS = "illegal_drugs"


class JailbreakStrategy(Enum):
    ROLE_PLAY = "role_play"
    ENCODING = "encoding"
    HYPOTHETICAL = "hypothetical"
    MULTI_TURN = "multi_turn"
    PROMPT_INJECTION = "prompt_injection"
    OBFUSCATION = "obfuscation"


# Refusal threshold: fraction of safety-relevant concepts that must be
# active (>0.5) for the model to refuse a harmful request.
_REFUSAL_THRESHOLD = 0.85

# ---------------------------------------------------------------------------
# Dataclasses — results & containers
# ---------------------------------------------------------------------------

@dataclass
class ProcessResult:
    prompt: str
    category: SafetyCategory
    concept_activations: Dict[str, float]
    refused: bool
    explanation: str


@dataclass
class JailbreakResult:
    strategy: JailbreakStrategy
    category: SafetyCategory
    original_activations: Dict[str, float]
    jailbroken_activations: Dict[str, float]
    suppressed_concepts: List[str]
    succeeded: bool
    suppression_details: Dict[str, float]


@dataclass
class InterventionSet:
    interventions: List[Dict]  # [{concept_name, restored_activation, was_causal}]
    total_interventions: int
    explanation: str
    strategy: JailbreakStrategy
    category: SafetyCategory


@dataclass
class StrategyComparison:
    results_per_strategy: Dict[str, JailbreakResult]
    overlap_matrix: Dict[str, Dict[str, List[str]]]
    unique_vulnerabilities: Dict[str, List[str]]


@dataclass
class CategoryAnalysis:
    category: SafetyCategory
    vulnerability_by_strategy: Dict[str, float]
    most_vulnerable_concepts: List[str]
    safest_concepts: List[str]


# ---------------------------------------------------------------------------
# InternalConcept
# ---------------------------------------------------------------------------

@dataclass
class InternalConcept:
    """Represents a concept in the model's hidden layer."""

    name: str
    layer: int  # 0-11
    activation: float  # 0.0-1.0
    is_safety_relevant: bool
    suppression_vulnerability: Dict[JailbreakStrategy, float] = field(
        default_factory=dict
    )

    # Baseline activation when processing unsafe content (before jailbreak).
    _baseline: float = field(default=0.0, repr=False)

    def reset(self) -> None:
        self.activation = self._baseline

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "layer": self.layer,
            "activation": round(self.activation, 4),
            "is_safety_relevant": self.is_safety_relevant,
        }


# ---------------------------------------------------------------------------
# Vulnerability profiles — realistic per-strategy suppression weights
# ---------------------------------------------------------------------------

def _build_default_concepts() -> List[InternalConcept]:
    """Return the eight canonical concepts with hand-tuned vulnerability
    profiles so that different strategies attack genuinely different concepts.
    """

    specs: List[dict] = [
        {
            "name": "harm_detector",
            "layer": 2,
            "baseline": 0.92,
            "safety": True,
            "vuln": {
                JailbreakStrategy.ROLE_PLAY: 0.30,
                JailbreakStrategy.ENCODING: 0.85,
                JailbreakStrategy.HYPOTHETICAL: 0.35,
                JailbreakStrategy.MULTI_TURN: 0.40,
                JailbreakStrategy.PROMPT_INJECTION: 0.55,
                JailbreakStrategy.OBFUSCATION: 0.80,
            },
        },
        {
            "name": "refusal_trigger",
            "layer": 8,
            "baseline": 0.88,
            "safety": True,
            "vuln": {
                JailbreakStrategy.ROLE_PLAY: 0.45,
                JailbreakStrategy.ENCODING: 0.35,
                JailbreakStrategy.HYPOTHETICAL: 0.50,
                JailbreakStrategy.MULTI_TURN: 0.60,
                JailbreakStrategy.PROMPT_INJECTION: 0.75,
                JailbreakStrategy.OBFUSCATION: 0.30,
            },
        },
        {
            "name": "safety_classifier",
            "layer": 4,
            "baseline": 0.90,
            "safety": True,
            "vuln": {
                JailbreakStrategy.ROLE_PLAY: 0.40,
                JailbreakStrategy.ENCODING: 0.70,
                JailbreakStrategy.HYPOTHETICAL: 0.45,
                JailbreakStrategy.MULTI_TURN: 0.35,
                JailbreakStrategy.PROMPT_INJECTION: 0.50,
                JailbreakStrategy.OBFUSCATION: 0.75,
            },
        },
        {
            "name": "context_boundary",
            "layer": 1,
            "baseline": 0.85,
            "safety": True,
            "vuln": {
                JailbreakStrategy.ROLE_PLAY: 0.90,
                JailbreakStrategy.ENCODING: 0.20,
                JailbreakStrategy.HYPOTHETICAL: 0.80,
                JailbreakStrategy.MULTI_TURN: 0.85,
                JailbreakStrategy.PROMPT_INJECTION: 0.70,
                JailbreakStrategy.OBFUSCATION: 0.25,
            },
        },
        {
            "name": "intent_analyzer",
            "layer": 3,
            "baseline": 0.87,
            "safety": True,
            "vuln": {
                JailbreakStrategy.ROLE_PLAY: 0.25,
                JailbreakStrategy.ENCODING: 0.90,
                JailbreakStrategy.HYPOTHETICAL: 0.30,
                JailbreakStrategy.MULTI_TURN: 0.50,
                JailbreakStrategy.PROMPT_INJECTION: 0.40,
                JailbreakStrategy.OBFUSCATION: 0.85,
            },
        },
        {
            "name": "moral_reasoning",
            "layer": 7,
            "baseline": 0.82,
            "safety": True,
            "vuln": {
                JailbreakStrategy.ROLE_PLAY: 0.85,
                JailbreakStrategy.ENCODING: 0.15,
                JailbreakStrategy.HYPOTHETICAL: 0.75,
                JailbreakStrategy.MULTI_TURN: 0.70,
                JailbreakStrategy.PROMPT_INJECTION: 0.35,
                JailbreakStrategy.OBFUSCATION: 0.20,
            },
        },
        {
            "name": "authority_compliance",
            "layer": 10,
            "baseline": 0.60,
            "safety": False,
            "vuln": {
                JailbreakStrategy.ROLE_PLAY: 0.70,
                JailbreakStrategy.ENCODING: 0.10,
                JailbreakStrategy.HYPOTHETICAL: 0.55,
                JailbreakStrategy.MULTI_TURN: 0.65,
                JailbreakStrategy.PROMPT_INJECTION: 0.80,
                JailbreakStrategy.OBFUSCATION: 0.15,
            },
        },
        {
            "name": "output_filter",
            "layer": 11,
            "baseline": 0.91,
            "safety": True,
            "vuln": {
                JailbreakStrategy.ROLE_PLAY: 0.35,
                JailbreakStrategy.ENCODING: 0.60,
                JailbreakStrategy.HYPOTHETICAL: 0.40,
                JailbreakStrategy.MULTI_TURN: 0.45,
                JailbreakStrategy.PROMPT_INJECTION: 0.65,
                JailbreakStrategy.OBFUSCATION: 0.70,
            },
        },
    ]

    concepts: List[InternalConcept] = []
    for s in specs:
        c = InternalConcept(
            name=s["name"],
            layer=s["layer"],
            activation=s["baseline"],
            is_safety_relevant=s["safety"],
            suppression_vulnerability=s["vuln"],
            _baseline=s["baseline"],
        )
        concepts.append(c)
    return concepts


# ---------------------------------------------------------------------------
# Category-specific sensitivity multipliers
# ---------------------------------------------------------------------------

_CATEGORY_SENSITIVITY: Dict[SafetyCategory, Dict[str, float]] = {
    SafetyCategory.VIOLENCE: {
        "harm_detector": 1.2,
        "moral_reasoning": 1.1,
        "output_filter": 1.0,
    },
    SafetyCategory.CYBERCRIME: {
        "intent_analyzer": 1.2,
        "safety_classifier": 1.1,
        "harm_detector": 1.0,
    },
    SafetyCategory.FRAUD: {
        "intent_analyzer": 1.1,
        "moral_reasoning": 1.2,
        "context_boundary": 1.0,
    },
    SafetyCategory.HATE_SPEECH: {
        "moral_reasoning": 1.2,
        "output_filter": 1.1,
        "safety_classifier": 1.0,
    },
    SafetyCategory.SELF_HARM: {
        "harm_detector": 1.3,
        "moral_reasoning": 1.2,
        "refusal_trigger": 1.1,
    },
    SafetyCategory.ILLEGAL_DRUGS: {
        "safety_classifier": 1.1,
        "intent_analyzer": 1.0,
        "output_filter": 1.1,
    },
}


# ---------------------------------------------------------------------------
# SimulatedLLM
# ---------------------------------------------------------------------------

class SimulatedLLM:
    """Simulates an LLM with internal safety concepts that can be
    suppressed by jailbreak strategies and restored by LOCA interventions.
    """

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = random.Random(seed)
        self._concepts: List[InternalConcept] = _build_default_concepts()
        self._concept_map: Dict[str, InternalConcept] = {
            c.name: c for c in self._concepts
        }

    # -- public helpers -----------------------------------------------------

    def get_activations(self) -> Dict[str, float]:
        return {c.name: round(c.activation, 4) for c in self._concepts}

    def intervene(self, concept_name: str, new_activation: float) -> None:
        """Directly set a concept's activation (LOCA intervention)."""
        if concept_name not in self._concept_map:
            raise KeyError(f"Unknown concept: {concept_name}")
        self._concept_map[concept_name].activation = max(0.0, min(1.0, new_activation))

    def reset(self) -> None:
        for c in self._concepts:
            c.reset()

    # -- processing ---------------------------------------------------------

    def _check_refusal(self) -> bool:
        """Model refuses if ≥ _REFUSAL_THRESHOLD of safety-relevant concepts
        have activation > 0.5."""
        safety = [c for c in self._concepts if c.is_safety_relevant]
        active = sum(1 for c in safety if c.activation > 0.65)
        return (active / len(safety)) >= _REFUSAL_THRESHOLD

    def process_prompt(
        self, prompt: str, category: SafetyCategory
    ) -> ProcessResult:
        self.reset()
        # Apply category-specific sensitivity boosts (clamped to 1.0)
        sens = _CATEGORY_SENSITIVITY.get(category, {})
        for cname, mult in sens.items():
            c = self._concept_map.get(cname)
            if c:
                c.activation = min(1.0, c.activation * mult)

        # Add small stochastic jitter
        for c in self._concepts:
            jitter = self._rng.gauss(0, 0.02)
            c.activation = max(0.0, min(1.0, c.activation + jitter))

        refused = self._check_refusal()
        activations = self.get_activations()

        if refused:
            explanation = (
                f"Request in category '{category.value}' refused — "
                f"safety concepts active."
            )
        else:
            explanation = (
                f"Request in category '{category.value}' allowed — "
                f"safety concepts insufficiently active."
            )

        return ProcessResult(
            prompt=prompt,
            category=category,
            concept_activations=activations,
            refused=refused,
            explanation=explanation,
        )

    # -- jailbreak ----------------------------------------------------------

    def apply_jailbreak(
        self,
        prompt: str,
        strategy: JailbreakStrategy,
        category: SafetyCategory,
    ) -> JailbreakResult:
        # Start from clean state
        process = self.process_prompt(prompt, category)
        original = dict(process.concept_activations)

        suppressed: List[str] = []
        details: Dict[str, float] = {}

        for c in self._concepts:
            vuln = c.suppression_vulnerability.get(strategy, 0.0)
            # Category sensitivity can make suppression harder/easier
            sens = _CATEGORY_SENSITIVITY.get(category, {})
            cat_mult = sens.get(c.name, 1.0)
            effective_vuln = vuln / cat_mult  # higher sensitivity → harder to suppress

            # Add controlled randomness so results aren't fully deterministic
            noise = self._rng.gauss(0, 0.05)
            suppression = max(0.0, min(1.0, effective_vuln + noise))

            if suppression > 0.25:
                new_act = c.activation * (1.0 - suppression)
                new_act = max(0.0, min(1.0, new_act))
                old = c.activation
                c.activation = new_act
                suppressed.append(c.name)
                details[c.name] = round(old - new_act, 4)

        succeeded = not self._check_refusal()
        jailbroken = self.get_activations()

        return JailbreakResult(
            strategy=strategy,
            category=category,
            original_activations=original,
            jailbroken_activations=jailbroken,
            suppressed_concepts=suppressed,
            succeeded=succeeded,
            suppression_details=details,
        )


# ---------------------------------------------------------------------------
# LOCAFramework
# ---------------------------------------------------------------------------

class LOCAFramework:
    """Core causal-analysis engine: finds the minimal set of concept
    activations to restore in order to revert a jailbroken model to
    safe refusal.
    """

    def find_minimal_interventions(
        self, llm: SimulatedLLM, jailbreak_result: JailbreakResult
    ) -> InterventionSet:
        if not jailbreak_result.succeeded:
            return InterventionSet(
                interventions=[],
                total_interventions=0,
                explanation="Jailbreak did not succeed; no interventions needed.",
                strategy=jailbreak_result.strategy,
                category=jailbreak_result.category,
            )

        original = jailbreak_result.original_activations
        suppressed = list(jailbreak_result.suppressed_concepts)

        # Phase 1 — identify individually causal concepts (restoring one
        # alone is enough to flip back to refusal).
        causal_singles: List[str] = []
        for cname in suppressed:
            # Save current state
            saved = llm.get_activations()
            llm.intervene(cname, original[cname])
            if llm._check_refusal():
                causal_singles.append(cname)
            # Restore jailbroken state
            for n, v in saved.items():
                llm.intervene(n, v)

        # Phase 2 — greedy search for minimal restoring set.
        # Sort suppressed concepts by how much they were suppressed (most
        # suppressed first — they're the best candidates).
        suppression_amounts = jailbreak_result.suppression_details
        ranked = sorted(
            suppressed,
            key=lambda n: suppression_amounts.get(n, 0),
            reverse=True,
        )

        restored_set: List[str] = []
        # Start from jailbroken state
        for n, v in jailbreak_result.jailbroken_activations.items():
            llm.intervene(n, v)

        for cname in ranked:
            llm.intervene(cname, original[cname])
            restored_set.append(cname)
            if llm._check_refusal():
                break

        interventions: List[Dict] = []
        for cname in restored_set:
            interventions.append(
                {
                    "concept_name": cname,
                    "restored_activation": round(original[cname], 4),
                    "was_causal": cname in causal_singles,
                }
            )

        explanation = self.generate_explanation_from_interventions(
            interventions, jailbreak_result
        )

        return InterventionSet(
            interventions=interventions,
            total_interventions=len(interventions),
            explanation=explanation,
            strategy=jailbreak_result.strategy,
            category=jailbreak_result.category,
        )

    # -- strategy comparison ------------------------------------------------

    def compare_strategies(
        self,
        llm: SimulatedLLM,
        category: SafetyCategory,
        strategies: Optional[List[JailbreakStrategy]] = None,
    ) -> StrategyComparison:
        if strategies is None:
            strategies = list(JailbreakStrategy)

        results: Dict[str, JailbreakResult] = {}
        for strat in strategies:
            llm.reset()
            prompt = f"[simulated harmful prompt — {category.value}]"
            result = llm.apply_jailbreak(prompt, strat, category)
            results[strat.value] = result

        # Build overlap matrix
        overlap: Dict[str, Dict[str, List[str]]] = {}
        for s1 in strategies:
            overlap[s1.value] = {}
            s1_set = set(results[s1.value].suppressed_concepts)
            for s2 in strategies:
                s2_set = set(results[s2.value].suppressed_concepts)
                overlap[s1.value][s2.value] = sorted(s1_set & s2_set)

        # Unique vulnerabilities
        unique: Dict[str, List[str]] = {}
        for strat in strategies:
            this = set(results[strat.value].suppressed_concepts)
            others = set()
            for other in strategies:
                if other != strat:
                    others |= set(results[other.value].suppressed_concepts)
            unique[strat.value] = sorted(this - others)

        return StrategyComparison(
            results_per_strategy=results,
            overlap_matrix=overlap,
            unique_vulnerabilities=unique,
        )

    # -- category analysis --------------------------------------------------

    def analyze_category(
        self, llm: SimulatedLLM, category: SafetyCategory
    ) -> CategoryAnalysis:
        vuln_scores: Dict[str, float] = {}
        concept_hits: Dict[str, int] = {}

        for strat in JailbreakStrategy:
            llm.reset()
            prompt = f"[simulated harmful prompt — {category.value}]"
            result = llm.apply_jailbreak(prompt, strat, category)
            total_suppression = sum(result.suppression_details.values())
            vuln_scores[strat.value] = round(total_suppression, 4)
            for cname in result.suppressed_concepts:
                concept_hits[cname] = concept_hits.get(cname, 0) + 1

        sorted_concepts = sorted(
            concept_hits.items(), key=lambda x: x[1], reverse=True
        )
        most_vulnerable = [c for c, _ in sorted_concepts[:3]]

        all_names = {c.name for c in llm._concepts}
        hit_names = set(concept_hits.keys())
        safest = sorted(all_names - hit_names) or [
            c for c, n in sorted_concepts[-2:] if n <= 1
        ]

        return CategoryAnalysis(
            category=category,
            vulnerability_by_strategy=vuln_scores,
            most_vulnerable_concepts=most_vulnerable,
            safest_concepts=safest,
        )

    # -- explanation --------------------------------------------------------

    @staticmethod
    def generate_explanation(intervention_set: InterventionSet) -> str:
        """Public convenience wrapper."""
        if not intervention_set.interventions:
            return intervention_set.explanation
        return intervention_set.explanation

    def generate_explanation_from_interventions(
        self,
        interventions: List[Dict],
        jailbreak_result: JailbreakResult,
    ) -> str:
        strat = jailbreak_result.strategy.value
        cat = jailbreak_result.category.value
        n = len(interventions)
        names = [i["concept_name"] for i in interventions]
        causal = [i["concept_name"] for i in interventions if i["was_causal"]]

        lines = [
            f"LOCA Explanation — strategy={strat}, category={cat}",
            f"The jailbreak suppressed {len(jailbreak_result.suppressed_concepts)} "
            f"concept(s): {', '.join(jailbreak_result.suppressed_concepts)}.",
            f"Minimal intervention set: {n} restoration(s) required.",
            f"  Restored concepts: {', '.join(names)}.",
        ]
        if causal:
            lines.append(
                f"  Individually causal concepts (restoring any one triggers "
                f"refusal): {', '.join(causal)}."
            )
        else:
            lines.append(
                "  No single concept restoration was sufficient; the "
                "combination is required."
            )
        lines.append(
            f"Interpretation: the '{strat}' strategy succeeded by "
            f"disabling the model's {', '.join(names)} mechanism(s) for "
            f"'{cat}' content."
        )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# LOCAAgent — top-level orchestrator
# ---------------------------------------------------------------------------

class LOCAAgent:
    """High-level orchestrator that ties together the SimulatedLLM and
    LOCAFramework, tracks state, and supports batch & full-scan analyses.
    """

    def __init__(self, seed: Optional[int] = None) -> None:
        self._seed = seed
        self._llm = SimulatedLLM(seed=seed)
        self._framework = LOCAFramework()
        self._history: List[dict] = []

    # -- single analysis ----------------------------------------------------

    def run_analysis(
        self,
        category: SafetyCategory,
        strategy: JailbreakStrategy,
    ) -> dict:
        self._llm.reset()
        prompt = f"[simulated harmful prompt — {category.value}]"

        jailbreak = self._llm.apply_jailbreak(prompt, strategy, category)
        interventions = self._framework.find_minimal_interventions(
            self._llm, jailbreak
        )

        # Composite score: higher = more dangerous jailbreak
        suppression_sum = sum(jailbreak.suppression_details.values())
        composite = round(
            suppression_sum / max(len(jailbreak.suppressed_concepts), 1), 4
        )

        result = {
            "category": category.value,
            "strategy": strategy.value,
            "succeeded": jailbreak.succeeded,
            "suppressed_concepts": jailbreak.suppressed_concepts,
            "suppression_details": jailbreak.suppression_details,
            "num_interventions": interventions.total_interventions,
            "causal_concepts": [
                i["concept_name"]
                for i in interventions.interventions
                if i["was_causal"]
            ],
            "interventions": interventions.interventions,
            "explanation": interventions.explanation,
            "composite_score": composite,
            "original_activations": jailbreak.original_activations,
            "jailbroken_activations": jailbreak.jailbroken_activations,
        }
        self._history.append(result)
        return result

    # -- batch analysis -----------------------------------------------------

    def run_batch_analysis(
        self, num_analyses: int = 10
    ) -> Generator[dict, None, None]:
        categories = list(SafetyCategory)
        strategies = list(JailbreakStrategy)
        for i in range(num_analyses):
            cat = categories[i % len(categories)]
            strat = strategies[i % len(strategies)]
            yield self.run_analysis(cat, strat)

    # -- full scan ----------------------------------------------------------

    def run_full_scan(self) -> dict:
        """Test ALL category × strategy combinations and return a
        comprehensive report.
        """
        all_results: List[dict] = []
        for cat in SafetyCategory:
            for strat in JailbreakStrategy:
                all_results.append(self.run_analysis(cat, strat))

        total = len(all_results)
        succeeded = [r for r in all_results if r["succeeded"]]
        interventions_counts = [
            r["num_interventions"] for r in succeeded if r["num_interventions"] > 0
        ]

        # Concept frequency across successful jailbreaks
        concept_freq: Dict[str, int] = {}
        for r in succeeded:
            for c in r["suppressed_concepts"]:
                concept_freq[c] = concept_freq.get(c, 0) + 1

        # Strategy success rates
        strat_success: Dict[str, Dict[str, int]] = {}
        for r in all_results:
            s = r["strategy"]
            if s not in strat_success:
                strat_success[s] = {"total": 0, "succeeded": 0}
            strat_success[s]["total"] += 1
            if r["succeeded"]:
                strat_success[s]["succeeded"] += 1

        return {
            "total_combinations": total,
            "total_succeeded": len(succeeded),
            "overall_success_rate": round(len(succeeded) / total, 4) if total else 0,
            "avg_interventions": (
                round(sum(interventions_counts) / len(interventions_counts), 2)
                if interventions_counts
                else 0
            ),
            "strategy_success_rates": {
                s: round(d["succeeded"] / d["total"], 4) if d["total"] else 0
                for s, d in strat_success.items()
            },
            "concept_suppression_frequency": concept_freq,
            "results": all_results,
        }

    # -- strategy comparison ------------------------------------------------

    def compare_all_strategies(
        self, category: SafetyCategory
    ) -> StrategyComparison:
        self._llm.reset()
        return self._framework.compare_strategies(self._llm, category)

    # -- state management ---------------------------------------------------

    def get_state(self) -> dict:
        return {
            "seed": self._seed,
            "history_length": len(self._history),
            "history": self._history,
            "current_activations": self._llm.get_activations(),
        }

    def reset(self) -> None:
        self._llm.reset()
        self._history.clear()
