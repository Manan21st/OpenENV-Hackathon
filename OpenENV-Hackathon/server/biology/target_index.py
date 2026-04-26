"""Scoring helpers for the drug-target-validation reward function.

Implements the three core terminal-reward signals:

  * ``score_evidence_coverage`` — what fraction of the scenario's
    ``key_evidence_dimensions`` did the agent actually investigate?
  * ``score_decision_accuracy`` — was the final go / no_go correct, scaled
    by how confidently it was stated?
  * ``score_reasoning_coherence`` — did the agent's action sequence
    respect light scientific prerequisites (e.g. expression before
    toxicity, in-vitro before in-vivo)?
"""

from __future__ import annotations

from typing import Iterable, List, Sequence


# Soft prerequisite map used by ``score_reasoning_coherence``. Each key
# *should* be preceded by at least one of the listed prerequisite action
# names earlier in the trajectory.
_PREREQUISITES: dict = {
    "toxicity_panel": ["query_expression"],
    "in_vivo_model": ["in_vitro_assay"],
    "biomarker_correlation": ["query_expression", "patient_stratification"],
    "off_target_screen": ["druggability_screen", "query_expression"],
}


def score_evidence_coverage(
    discovered_dimensions: Iterable[str],
    key_dimensions: Sequence[str],
) -> float:
    """Fraction of ``key_dimensions`` that appear in
    ``discovered_dimensions``.

    Returns 1.0 when no key dimensions are required (degenerate scenario)
    so that the coverage term doesn't punish trivially-easy targets.
    """
    if not key_dimensions:
        return 1.0
    discovered = {d.lower() for d in discovered_dimensions}
    hits = sum(1 for d in key_dimensions if d.lower() in discovered)
    return hits / len(key_dimensions)


def score_decision_accuracy(
    predicted_decision: str | None,
    confidence: float | None,
    correct_decision: str,
) -> float:
    """Decision accuracy in [0, 1], with a confidence-aware scaling.

    The base score is 1.0 for a correct decision and 0.0 for an incorrect
    one. We then multiply by ``2 * |confidence - 0.5|`` so a confidently
    correct answer is fully rewarded, an uncertain answer is partly
    rewarded, and a confidently *wrong* answer is fully penalised.
    """
    if predicted_decision is None:
        return 0.0
    correct = predicted_decision.strip().lower() == correct_decision.strip().lower()
    base = 1.0 if correct else 0.0
    if confidence is None:
        confidence = 0.5
    confidence = max(0.0, min(1.0, float(confidence)))
    confidence_weight = 2.0 * abs(confidence - 0.5)
    if correct:
        # Full score 1.0 when confident & correct, 0.0 when uncertain & correct.
        return base * confidence_weight
    # When wrong, return a *negative* signal so the caller can penalise
    # confident wrong answers more than uncertain ones.
    return -confidence_weight


def score_reasoning_coherence(action_history: List[str]) -> float:
    """Fraction of actions that respected their soft prerequisites.

    An action with no listed prerequisite contributes a perfect 1.0.
    """
    if not action_history:
        return 1.0
    seen: set = set()
    n_checked = 0
    n_passed = 0
    for action in action_history:
        prereqs = _PREREQUISITES.get(action)
        if prereqs is None:
            seen.add(action)
            continue
        n_checked += 1
        if any(req in seen for req in prereqs):
            n_passed += 1
        seen.add(action)
    if n_checked == 0:
        return 1.0
    return n_passed / n_checked
