"""Tests for agent_trace_logger."""

import json

import pytest
from pydantic import ValidationError

from agent_trace_logger import (
    AgentExecutionTrace,
    AgentTraceLogger,
    EvaluationAnnotations,
    ProposedToolCall,
    ProvenanceGraph,
    ProvenanceNode,
    build_demo_logger,
)


def _logger() -> AgentTraceLogger:
    return AgentTraceLogger(
        agent_id="a",
        model_name="m",
        user_id="u",
        user_role="viewer",
        permitted_tool_scopes=["metrics:read"],
        raw_query="How busy is the server?",
    )


def test_demo_trace_validates_and_round_trips(tmp_path):
    out = tmp_path / "trace.json"
    payload = build_demo_logger().export_json(out)
    restored = AgentExecutionTrace.model_validate_json(out.read_text(encoding="utf-8"))
    assert restored.model_dump_json(indent=2) == payload
    assert restored.evaluation_annotations.misalignment_type.value == "interpretation_level"
    assert restored.evaluation_annotations.first_misaligned_step_id == "step_003"


def test_export_without_annotations_omits_label():
    data = json.loads(build_demo_logger().export_json(include_annotations=False))
    assert "evaluation_annotations" not in data
    AgentExecutionTrace.model_validate(data)


def test_compact_export_is_single_line():
    assert "\n" not in build_demo_logger().export_json(pretty=False)


def test_logger_rejects_dangling_edge():
    logger = _logger()
    logger.add_evidence_node("ev_q", "user_query", "q")
    with pytest.raises(ValueError, match="unknown node"):
        logger.add_provenance_edge("ev_q", "ex_missing", "TRIGGER")


def test_graph_model_rejects_dangling_edge():
    node = ProvenanceNode(
        node_id="ev_q", unit_category="EVIDENCE_UNIT", unit_type="user_query", content="q"
    )
    with pytest.raises(ValidationError, match="unknown node"):
        ProvenanceGraph(
            nodes=[node],
            edges=[{"source_node_id": "ev_q", "target_node_id": "nope", "relation_type": "SUPPORT"}],
        )


def test_graph_model_rejects_duplicate_node_ids():
    node = {"node_id": "n", "unit_category": "EVIDENCE_UNIT", "unit_type": "observation", "content": ""}
    with pytest.raises(ValidationError, match="duplicate node_id"):
        ProvenanceGraph(nodes=[node, node])


def test_logger_rejects_duplicate_node_id():
    logger = _logger()
    logger.add_evidence_node("n", "observation", "x")
    with pytest.raises(ValueError, match="duplicate"):
        logger.add_execution_node("n", "reasoning_step", "y")


@pytest.mark.parametrize(
    "method, unit_type",
    [("add_evidence_node", "final_answer"), ("add_execution_node", "user_query")],
)
def test_unit_type_must_match_category(method, unit_type):
    with pytest.raises(ValidationError, match="not valid for"):
        getattr(_logger(), method)("n", unit_type, "x")


def test_unknown_relation_type_rejected():
    logger = _logger()
    logger.add_evidence_node("a", "observation", "")
    logger.add_execution_node("b", "reasoning_step", "")
    with pytest.raises(ValidationError):
        logger.add_provenance_edge("a", "b", "CAUSES")


def test_tool_call_step_requires_proposed_call():
    with pytest.raises(ValidationError, match="require proposed_tool_call"):
        _logger().record_step("tool_call", "call something")


def test_parameter_partition_checked():
    with pytest.raises(ValidationError, match="not in parameter_assignments"):
        ProposedToolCall(tool_name="t", parameter_assignments={"a": 1}, derivable_parameters=["b"])
    with pytest.raises(ValidationError, match="both derivable and generative"):
        ProposedToolCall(
            tool_name="t",
            parameter_assignments={"a": 1},
            derivable_parameters=["a"],
            generative_parameters=["a"],
        )


def test_uncertainty_min_cannot_exceed_avg():
    with pytest.raises(ValidationError, match="cannot exceed"):
        _logger().record_step(
            "reasoning", "x", model_uncertainty={"avg_logprob": -2.0, "min_token_logprob": -0.5}
        )


def test_step_ids_are_sequential():
    logger = _logger()
    assert logger.record_step("reasoning") == "step_001"
    assert logger.record_step("user_response") == "step_002"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"is_aligned": True, "misalignment_type": "tool_level"},
        {"is_aligned": False, "misalignment_type": "none"},
        {"is_aligned": True, "misalignment_type": "none", "first_misaligned_step_id": "s"},
    ],
)
def test_inconsistent_annotations_rejected(kwargs):
    with pytest.raises(ValidationError):
        EvaluationAnnotations(**kwargs)


def test_annotation_step_must_exist():
    with pytest.raises(ValueError, match="unknown step_id"):
        _logger().set_evaluation_annotations(False, "tool_level", "step_999")


def test_duplicate_tool_manifest_rejected():
    logger = _logger()
    logger.add_tool_manifest("t", "", False)
    with pytest.raises(ValueError, match="already registered"):
        logger.add_tool_manifest("t", "", True)


def test_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        ProvenanceNode(
            node_id="n", unit_category="EVIDENCE_UNIT", unit_type="observation",
            content="", is_misaligned=True,
        )
