"""Decomposable reward function for the drug-target-validation POMDP.

Reward components
─────────────────
  evidence_coverage   — did the agent investigate the
                        ``key_evidence_dimensions`` for the scenario?
  decision_accuracy   — was the final go / no_go correct, weighted by
                        the agent's stated confidence? (terminal only)
  credit_efficiency   — did the agent avoid redundant or wasteful calls?
  reasoning_coherence — did the action sequence respect light scientific
                        prerequisites?
  novelty             — bonus for opening a new evidence dimension.
  penalty             — hard violations / credit-exhaustion / very-low
                        confidence at submission.
  shaping             — potential-based shaping over the coverage potential
                        so the dense signal telescopes correctly.
  terminal            — composite terminal reward.

Step reward
  R_t = evidence_novelty_bonus + reasoning_coherence_bonus
        + credit_efficiency_penalty + rule_violation_penalty
        + [φ(s_{t+1}) − φ(s_t)]

Terminal reward
  R_T = 0.4 * decision_accuracy
        + 0.35 * evidence_coverage
        + 0.15 * credit_efficiency
        + 0.10 * reasoning_coherence
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from models import (
    ActionType,
    DrugTargetAction,
    IntermediateOutput,
    META_ACTIONS,
)

from server.biology.target_index import (
    score_decision_accuracy,
    score_evidence_coverage,
    score_reasoning_coherence,
)
from server.simulator.latent_state import FullLatentState
from server.simulator.transition import TransitionEngine


@dataclass
class RewardBreakdown:
    """Decomposed reward components recorded per step / per terminal."""

    evidence_coverage: float = 0.0
    decision_accuracy: float = 0.0
    credit_efficiency: float = 0.0
    reasoning_coherence: float = 0.0
    novelty: float = 0.0
    penalty: float = 0.0
    shaping: float = 0.0
    terminal: float = 0.0
    components: Dict[str, float] = field(default_factory=dict)

    @property
    def total(self) -> float:
        return (
            self.evidence_coverage
            + self.decision_accuracy
            + self.credit_efficiency
            + self.reasoning_coherence
            + self.novelty
            + self.penalty
            + self.shaping
            + self.terminal
        )

    def to_dict(self) -> Dict[str, float]:
        d = {
            "evidence_coverage": self.evidence_coverage,
            "decision_accuracy": self.decision_accuracy,
            "credit_efficiency": self.credit_efficiency,
            "reasoning_coherence": self.reasoning_coherence,
            "novelty": self.novelty,
            "penalty": self.penalty,
            "shaping": self.shaping,
            "terminal": self.terminal,
            "total": self.total,
        }
        d.update(self.components)
        return d


class RewardComputer:
    """Computes step-wise and terminal rewards for the POMDP."""

    def __init__(
        self,
        novelty_weight: float = 0.20,
        coherence_weight: float = 0.10,
        efficiency_weight: float = 0.10,
    ):
        self.w_novelty = novelty_weight
        self.w_coh = coherence_weight
        self.w_eff = efficiency_weight

    # ── step reward ─────────────────────────────────────────────────────

    def step_reward(
        self,
        action: DrugTargetAction,
        prev_state: FullLatentState,
        next_state: FullLatentState,
        output: IntermediateOutput,
        hard_violations: List[str],
        soft_violations: List[str],
        action_history: Optional[List[str]] = None,
    ) -> RewardBreakdown:
        rb = RewardBreakdown()

        # Hard violations short-circuit the step.
        if hard_violations:
            rb.penalty = -0.5 * len(hard_violations)
            rb.components["hard_violations"] = float(len(hard_violations))
            return rb

        # Novelty bonus: did this action open a new evidence dimension?
        prev_dims = set(TransitionEngine.covered_evidence_dimensions(prev_state))
        next_dims = set(TransitionEngine.covered_evidence_dimensions(next_state))
        new_dims = next_dims - prev_dims
        if new_dims:
            rb.novelty = self.w_novelty * len(new_dims)
            rb.components["new_evidence_dims"] = float(len(new_dims))

        # Reasoning coherence: small bonus / penalty based on the running
        # action history (including this step).
        history = list(action_history or []) + [action.action_type.value]
        coherence = score_reasoning_coherence(history)
        rb.reasoning_coherence = self.w_coh * (coherence - 0.5)
        rb.components["coherence_running"] = coherence

        # Credit efficiency penalty: cost relative to total budget.
        if next_state.credits.credits_total > 0:
            cost = next_state.credits.credits_used - prev_state.credits.credits_used
            spent_frac = cost / max(next_state.credits.credits_total, 1)
            rb.credit_efficiency = -self.w_eff * spent_frac
            rb.components["credit_spent_frac"] = spent_frac

        # Soft-violation penalty (e.g. redundancy, wrong ordering).
        if soft_violations:
            rb.penalty -= 0.15 * len(soft_violations)
            rb.components["soft_violations"] = float(len(soft_violations))

        # Penalise meta-only churn before any evidence was collected.
        if (
            action.action_type in META_ACTIONS
            and action.action_type != ActionType.SUBMIT_VALIDATION_REPORT
            and not next_dims
        ):
            rb.penalty -= 0.20
            rb.components["premature_meta_action_penalty"] = -0.20

        # Potential-based shaping over evidence coverage.
        phi_prev = self._potential(prev_state)
        phi_next = self._potential(next_state)
        rb.shaping = phi_next - phi_prev

        return rb

    # ── terminal reward ─────────────────────────────────────────────────

    def terminal_reward(
        self,
        state: FullLatentState,
        final_decision: Optional[str],
        confidence: Optional[float],
        action_history: Optional[List[str]] = None,
    ) -> RewardBreakdown:
        rb = RewardBreakdown()
        target = state.target

        discovered_dims = TransitionEngine.covered_evidence_dimensions(state)
        coverage = score_evidence_coverage(
            discovered_dims, target.key_evidence_dimensions
        )
        rb.evidence_coverage = coverage
        rb.components["discovered_dims_count"] = float(len(discovered_dims))
        rb.components["required_dims_count"] = float(
            len(target.key_evidence_dimensions)
        )

        decision_signed = score_decision_accuracy(
            final_decision, confidence, target.correct_decision,
        )
        # Map signed score to non-negative ``decision_accuracy`` and route
        # the negative arm into ``penalty`` so the breakdown is readable.
        rb.decision_accuracy = max(0.0, decision_signed)
        if decision_signed < 0:
            rb.penalty += decision_signed  # negative
            rb.components["confident_wrong_answer_penalty"] = decision_signed

        # Credit efficiency (how much budget remains).
        credits_total = max(1, state.credits.credits_total)
        credits_remaining_frac = state.credits.credits_remaining / credits_total
        # Penalise running totally redundant calls (count > 2 of same type).
        redundant_calls = sum(
            max(0, count - 2) for count in state.action_call_counts.values()
        )
        total_calls = max(1, sum(state.action_call_counts.values()))
        redundancy_frac = redundant_calls / total_calls
        credit_efficiency = max(0.0, 1.0 - redundancy_frac)
        rb.credit_efficiency = credit_efficiency
        rb.components["credits_remaining_frac"] = credits_remaining_frac
        rb.components["redundancy_frac"] = redundancy_frac

        # Reasoning coherence on the full trajectory.
        coherence = score_reasoning_coherence(action_history or [])
        rb.reasoning_coherence = coherence
        rb.components["final_reasoning_coherence"] = coherence

        # Hard penalties.
        if not state.progress.report_submitted:
            rb.penalty -= 1.0
            rb.components["no_report_submitted_penalty"] = -1.0
        if (
            state.progress.report_submitted
            and (final_decision is None or confidence is None)
        ):
            rb.penalty -= 1.0
            rb.components["malformed_report_penalty"] = -1.0
        if (
            state.progress.report_submitted
            and confidence is not None
            and confidence < 0.30
        ):
            rb.penalty -= 0.30
            rb.components["low_confidence_submission_penalty"] = -0.30

        rb.terminal = (
            0.40 * rb.decision_accuracy
            + 0.35 * coverage
            + 0.15 * credit_efficiency
            + 0.10 * coherence
        )
        return rb

    # ── helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _potential(state: FullLatentState) -> float:
        """Progress potential φ(s) — fraction of *target* evidence
        dimensions covered. Returns 0.0 once a report has been submitted
        so the shaping signal telescopes correctly.
        """
        if state.progress.report_submitted:
            return 0.0
        target = state.target
        dims = TransitionEngine.covered_evidence_dimensions(state)
        if not target.key_evidence_dimensions:
            return min(1.0, len(dims) / 6.0)
        hits = sum(
            1 for d in target.key_evidence_dimensions if d in set(dims)
        )
        return hits / len(target.key_evidence_dimensions)
