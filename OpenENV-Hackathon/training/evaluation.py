"""Evaluation suite for the drug-target-validation environment.

Separates metrics into four families:
  - online RL metrics      (collected during training rollouts)
  - offline benchmark metrics (computed on a fixed held-out set)
  - expert review metrics  (for human-in-the-loop evaluation)
  - simulator fidelity metrics (how well the simulator matches reality)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from .trajectory import Trajectory, TrajectoryDataset


@dataclass
class MetricResult:
    name: str
    value: float
    details: Dict[str, Any] = field(default_factory=dict)


class EvaluationSuite:
    """Computes and aggregates evaluation metrics over trajectory datasets."""

    # ── online RL metrics ───────────────────────────────────────────────

    @staticmethod
    def online_metrics(trajectories: List[Trajectory]) -> List[MetricResult]:
        if not trajectories:
            return []

        rewards = [t.total_reward for t in trajectories]
        lengths = [len(t.steps) for t in trajectories]
        successes = [t.success for t in trajectories]

        return [
            MetricResult("mean_return", float(np.mean(rewards))),
            MetricResult("median_return", float(np.median(rewards))),
            MetricResult("std_return", float(np.std(rewards))),
            MetricResult("mean_episode_length", float(np.mean(lengths))),
            MetricResult("success_rate", float(np.mean(successes))),
        ]

    # ── offline benchmark metrics ───────────────────────────────────────

    @staticmethod
    def benchmark_metrics(dataset: TrajectoryDataset) -> List[MetricResult]:
        results: List[MetricResult] = []
        if len(dataset) == 0:
            return results

        results.append(MetricResult(
            "rule_compliance_rate",
            EvaluationSuite._rule_compliance_rate(dataset),
        ))
        results.append(MetricResult(
            "evidence_coverage",
            EvaluationSuite._mean_evidence_coverage(dataset),
        ))
        results.append(MetricResult(
            "action_diversity",
            EvaluationSuite._action_diversity(dataset),
        ))
        results.append(MetricResult(
            "decision_accuracy",
            EvaluationSuite._mean_decision_accuracy(dataset),
        ))
        results.append(MetricResult(
            "submission_confidence",
            EvaluationSuite._mean_submission_confidence(dataset),
        ))
        return results

    # ── expert review metrics (stubs) ───────────────────────────────────

    @staticmethod
    def expert_review_metrics(
        trajectories: List[Trajectory],
        expert_scores: Optional[Dict[str, float]] = None,
    ) -> List[MetricResult]:
        """Placeholder for human expert review scores.

        In practice, each trajectory would be scored by a domain expert
        on axes such as scientific validity, creativity, and efficiency.
        """
        if not expert_scores:
            return [MetricResult("expert_review", 0.0, {"note": "no scores provided"})]
        avg = float(np.mean(list(expert_scores.values())))
        return [MetricResult("expert_review_mean", avg, expert_scores)]

    # ── simulator fidelity metrics (stubs) ──────────────────────────────

    @staticmethod
    def simulator_fidelity_metrics(
        simulated: TrajectoryDataset,
        real: Optional[TrajectoryDataset] = None,
    ) -> List[MetricResult]:
        if real is None or len(real) == 0:
            return [MetricResult("fidelity", 0.0, {"note": "no real data"})]

        sim_rewards = [t.total_reward for t in simulated.trajectories]
        real_rewards = [t.total_reward for t in real.trajectories]

        reward_gap = abs(float(np.mean(sim_rewards)) - float(np.mean(real_rewards)))
        return [MetricResult("reward_distribution_gap", reward_gap)]

    # ── internal helpers ────────────────────────────────────────────────

    @staticmethod
    def _rule_compliance_rate(ds: TrajectoryDataset) -> float:
        valid = 0
        for t in ds.trajectories:
            violations = sum(
                1 for s in t.steps
                if s.observation.get("rule_violations", []) != []
                and s.observation.get("rule_violations") is not None
            )
            if violations == 0:
                valid += 1
        return valid / max(len(ds), 1)

    @staticmethod
    def _mean_evidence_coverage(ds: TrajectoryDataset) -> float:
        scores: List[float] = []
        for t in ds.trajectories:
            last_breakdown = {}
            for s in t.steps:
                if s.reward_breakdown:
                    last_breakdown = s.reward_breakdown
            value = last_breakdown.get("term_evidence_coverage")
            if value is None:
                value = last_breakdown.get("evidence_coverage")
            if isinstance(value, (int, float)):
                scores.append(float(value))
        return float(np.mean(scores)) if scores else 0.0

    @staticmethod
    def _mean_decision_accuracy(ds: TrajectoryDataset) -> float:
        scores: List[float] = []
        for t in ds.trajectories:
            last_breakdown = {}
            for s in t.steps:
                if s.reward_breakdown:
                    last_breakdown = s.reward_breakdown
            value = last_breakdown.get("term_decision_accuracy")
            if value is None:
                value = last_breakdown.get("decision_accuracy")
            if isinstance(value, (int, float)):
                scores.append(float(value))
        return float(np.mean(scores)) if scores else 0.0

    @staticmethod
    def _action_diversity(ds: TrajectoryDataset) -> float:
        all_types: set = set()
        for t in ds.trajectories:
            for s in t.steps:
                at = s.action.get("action_type")
                if at:
                    all_types.add(at)
        from models import ActionType
        return len(all_types) / max(len(ActionType), 1)

    @staticmethod
    def _mean_submission_confidence(ds: TrajectoryDataset) -> float:
        confs: List[float] = []
        for t in ds.trajectories:
            for s in t.steps:
                action = s.action or {}
                if action.get("action_type") != "submit_validation_report":
                    continue
                conf = action.get("confidence")
                if isinstance(conf, (int, float)):
                    confs.append(float(conf))
        return float(np.mean(confs)) if confs else 0.0
