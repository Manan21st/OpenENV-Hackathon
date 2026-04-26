"""Tests for run_agent JSON parsing and helpers."""

from models import ActionType
from run_agent import (
    ensure_terminal_payload,
    extract_json_object,
    parse_action,
)


def test_parse_action_accepts_reasoning_variant():
    action = parse_action(
        '{"action_type":"query_expression","parameters":{},'
        '"Reasoning":"baseline expression survey","confidence":0.8}'
    )
    assert action is not None
    assert action.action_type == ActionType.QUERY_EXPRESSION
    assert action.reasoning == "baseline expression survey"


def test_parse_action_accepts_alias():
    action = parse_action(
        '{"action_type":"druggability","parameters":{}}'
    )
    assert action is not None
    assert action.action_type == ActionType.DRUGGABILITY_SCREEN


def test_extract_json_object_unwraps_quoted_json_string():
    parsed = extract_json_object(
        '"{\\"action_type\\": \\"query_expression\\", \\"parameters\\": {}, '
        '\\"reasoning\\": \\"baseline\\", \\"confidence\\": 0.8}"'
    )
    assert parsed is not None
    assert parsed["action_type"] == "query_expression"


def test_parse_terminal_action_includes_decision_and_confidence():
    action = parse_action(
        '{"action_type":"submit_validation_report","parameters":{},'
        '"final_decision":"no_go","confidence":0.6,"reasoning":"clear fail"}'
    )
    assert action is not None
    assert action.action_type == ActionType.SUBMIT_VALIDATION_REPORT
    assert action.final_decision == "no_go"
    assert action.confidence == 0.6


def test_ensure_terminal_payload_fills_missing_fields():
    parsed = parse_action(
        '{"action_type":"submit_validation_report","parameters":{},'
        '"reasoning":"no fields"}'
    )
    assert parsed is not None
    completed = ensure_terminal_payload(parsed)
    assert completed.final_decision in {"go", "no_go"}
    assert completed.confidence is not None
    assert 0.0 <= completed.confidence <= 1.0


def test_normalize_action_type_handles_heuristics():
    action = parse_action('{"action_type":"OffTargetSelectivity"}')
    assert action is not None
    assert action.action_type == ActionType.OFF_TARGET_SCREEN
