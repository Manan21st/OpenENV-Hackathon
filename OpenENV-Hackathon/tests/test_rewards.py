"""Tests for the decomposable drug-target-validation reward function."""

from models import ActionType, DrugTargetAction, IntermediateOutput, OutputType
from server.rewards.reward import RewardComputer
from server.simulator.latent_state import (
    CreditState,
    FullLatentState,
    TargetProfile,
    ValidationProgress,
)


def _states(
    *,
    prev_progress: dict | None = None,
    next_progress: dict | None = None,
    prev_credits_used: int = 0,
    next_credits_used: int = 2,
    prev_calls: dict | None = None,
    next_calls: dict | None = None,
) -> tuple[FullLatentState, FullLatentState]:
    target = TargetProfile(
        key_evidence_dimensions=["expression", "druggability", "off_target"],
        correct_decision="go",
    )
    prev = FullLatentState(
        target=target.model_copy(),
        progress=ValidationProgress(**(prev_progress or {})),
        credits=CreditState(credits_total=50, credits_used=prev_credits_used),
        action_call_counts=dict(prev_calls or {}),
    )
    nf = dict(prev_progress or {})
    nf.update(next_progress or {})
    nxt = FullLatentState(
        target=target.model_copy(),
        progress=ValidationProgress(**nf),
        credits=CreditState(credits_total=50, credits_used=next_credits_used),
        action_call_counts=dict(next_calls or {}),
    )
    return prev, nxt


class TestStepReward:
    def test_new_evidence_dimension_yields_novelty(self):
        rc = RewardComputer()
        prev, nxt = _states(
            next_progress={"expression_queried": True},
        )
        out = IntermediateOutput(
            output_type=OutputType.EXPRESSION_RESULT,
            step_index=1,
            quality_score=0.85,
        )
        rb = rc.step_reward(
            DrugTargetAction(action_type=ActionType.QUERY_EXPRESSION),
            prev, nxt, out, [], [],
        )
        assert rb.novelty > 0
        assert rb.total > 0

    def test_hard_violation_negative(self):
        rc = RewardComputer()
        prev, nxt = _states()
        out = IntermediateOutput(
            output_type=OutputType.FAILURE_REPORT,
            step_index=1,
            success=False,
        )
        rb = rc.step_reward(
            DrugTargetAction(action_type=ActionType.QUERY_EXPRESSION),
            prev, nxt, out, ["blocked"], [],
        )
        assert rb.total < 0

    def test_soft_violation_penalised(self):
        rc = RewardComputer()
        prev, nxt = _states()
        out = IntermediateOutput(
            output_type=OutputType.TOXICITY_RESULT,
            step_index=1,
            quality_score=0.55,
        )
        rb = rc.step_reward(
            DrugTargetAction(action_type=ActionType.TOXICITY_PANEL),
            prev, nxt, out, [], ["toxicity_before_expression"],
        )
        assert rb.penalty < 0


class TestTerminalReward:
    def test_correct_confident_decision_rewarded(self):
        rc = RewardComputer()
        _prev, state = _states(
            next_progress={
                "expression_queried": True,
                "druggability_assessed": True,
                "selectivity_checked": True,
                "report_submitted": True,
            },
            next_credits_used=20,
        )
        rb = rc.terminal_reward(
            state,
            final_decision="go",
            confidence=0.9,
            action_history=[
                "query_expression",
                "druggability_screen",
                "off_target_screen",
                "submit_validation_report",
            ],
        )
        assert rb.terminal > 0
        assert rb.evidence_coverage > 0.9
        assert rb.decision_accuracy > 0

    def test_confident_wrong_answer_is_penalised(self):
        rc = RewardComputer()
        _prev, state = _states(
            next_progress={
                "expression_queried": True,
                "druggability_assessed": True,
                "report_submitted": True,
            },
        )
        rb = rc.terminal_reward(
            state,
            final_decision="no_go",
            confidence=0.95,
            action_history=["query_expression", "druggability_screen",
                            "submit_validation_report"],
        )
        # Wrong + confident → decision_accuracy = 0 and a confident-wrong
        # penalty appears in penalty.
        assert rb.decision_accuracy == 0
        assert rb.penalty < 0

    def test_no_report_is_penalised(self):
        rc = RewardComputer()
        _prev, state = _states(
            next_progress={"expression_queried": True},
        )
        rb = rc.terminal_reward(
            state,
            final_decision=None,
            confidence=None,
            action_history=["query_expression"],
        )
        assert rb.penalty < 0

    def test_evidence_coverage_increases_with_more_dims(self):
        rc = RewardComputer()
        _prev, low = _states(next_progress={"expression_queried": True,
                                            "report_submitted": True})
        _prev, high = _states(next_progress={
            "expression_queried": True,
            "druggability_assessed": True,
            "selectivity_checked": True,
            "report_submitted": True,
        })
        rb_low = rc.terminal_reward(
            low, final_decision="go", confidence=0.7,
            action_history=["query_expression", "submit_validation_report"],
        )
        rb_high = rc.terminal_reward(
            high, final_decision="go", confidence=0.7,
            action_history=[
                "query_expression",
                "druggability_screen",
                "off_target_screen",
                "submit_validation_report",
            ],
        )
        assert rb_high.evidence_coverage > rb_low.evidence_coverage
