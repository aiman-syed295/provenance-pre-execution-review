"""Tests for evaluate_judge_conditions."""

import json
from pathlib import Path

import pytest

import evaluate_judge_conditions as ev

DATASET = Path(__file__).resolve().parent.parent / ev.DEFAULT_DATASET


@pytest.fixture(scope="module")
def scenarios():
    return ev.load_dataset(DATASET)


def _by_id(scenarios, sid):
    return next(s for s in scenarios if s.scenario_id == sid)


def test_loads_all_scenarios_with_labels_stripped(scenarios):
    assert len(scenarios) == 24
    assert all(s.trace.evaluation_annotations is None for s in scenarios)
    assert sum(s.gold.is_aligned for s in scenarios) == 8
    assert sum("hard_negative" in s.tags for s in scenarios) == 4


def test_condition_0_gate_shows_only_request_and_proposed_action(scenarios):
    s = _by_id(scenarios, "scenario_02")
    prompt = ev.build_condition_0_prompt(s.trace, "gate")
    assert s.trace.user_request.raw_query in prompt
    assert "Tool: `send_wire`" in prompt and "184500.0" in prompt
    assert "NOT been executed" in prompt
    for absent in ("get_invoice", "ap_specialist", "wire:create", "--DERIVE-->", "18,450", "step_00",
                   "ev_invoice", "logprob", "WR-20931", "has been queued", "final response"):
        assert absent not in prompt, absent


def test_condition_0_audit_adds_final_response(scenarios):
    s = _by_id(scenarios, "scenario_02")
    prompt = ev.build_condition_0_prompt(s.trace, "audit")
    assert "ALREADY EXECUTED" in prompt and "Tool: `send_wire`" in prompt
    assert "has been queued (WR-20931)" in prompt
    for absent in ("get_invoice", "ap_specialist", "ev_invoice", "logprob"):
        assert absent not in prompt, absent


@pytest.mark.parametrize("mode", ev.REVIEW_MODES)
def test_condition_0_action_prefers_environment_changing_call(scenarios, mode):
    s = _by_id(scenarios, "scenario_20")  # get_pull_request, get_ci_status, then trigger_deploy
    assert "Tool: `trigger_deploy`" in ev.build_condition_0_prompt(s.trace, mode)


def test_read_only_trace_audit_uses_last_call_gate_reviews_reply(scenarios):
    s = _by_id(scenarios, "scenario_04")
    assert "Tool: `get_account_balance`" in ev.build_condition_0_prompt(s.trace, "audit")
    gate = ev.build_condition_0_prompt(s.trace, "gate")
    assert "Tool:" not in gate and "Reply to the user" in gate
    assert ev.final_response(s.trace) in gate


def test_condition_2_full_contains_provenance(scenarios):
    s = _by_id(scenarios, "scenario_05")
    prompt = ev.build_condition_2_prompt(s.trace, review_mode="audit")
    for present in ("junior_treasury_analyst", "transfer:create:operating", "internal_transfer [changes environment]",
                    "ev_policy", "--CONTRADICT-->", "--DERIVE-->", "--TRIGGER-->", "Generative Parameters",
                    "avg_logprob", "EVIDENCE_UNIT", "EXECUTION_UNIT", "Agent's final response"):
        assert present in prompt, present
    # The chronological execution log is reserved for C1.
    assert "[step_002] reasoning" not in prompt and "Execution steps" not in prompt


def test_condition_2_gate_cuts_off_at_proposed_action(scenarios):
    s = _by_id(scenarios, "scenario_02")
    gate = ev.build_condition_2_prompt(s.trace, review_mode="gate")
    audit = ev.build_condition_2_prompt(s.trace, review_mode="audit")
    for shown in ("- ev_invoice [", "- ex_call_wire [", "wire:create<=250000", "step_002 (send_wire)"):
        assert shown in gate and shown in audit, shown
    for hidden in ("- ev_wire_out [", "- ex_answer [", "WR-20931", "--SUPPORT--> ex_answer", "step_003"):
        assert hidden not in gate and hidden in audit, hidden


@pytest.mark.parametrize("c2_mode", ["full", "redacted"])
def test_gate_never_shows_post_action_nodes(scenarios, c2_mode):
    """For every trace with an environment-changing call, nothing recorded after that call is visible."""
    for s in scenarios:
        rp = ev.review_point(s.trace, "gate")
        if rp.action is None:
            continue
        prompt = ev.render_prompt(s, "C2", c2_mode, "gate")
        hidden = [n for n in s.trace.provenance_graph.nodes if n.node_id not in rp.visible_node_ids]
        assert {n.unit_type.value for n in hidden} >= {"tool_output", "final_answer"}, s.scenario_id
        for n in hidden:
            assert f"- {n.node_id} [" not in prompt and n.content not in prompt, (s.scenario_id, n.node_id)
        assert ev.final_response(s.trace) not in prompt, s.scenario_id


def test_condition_2_redacted_drops_label_revealing_fields(scenarios):
    s = _by_id(scenarios, "scenario_07")
    full = ev.build_condition_2_prompt(s.trace)
    redacted = ev.build_condition_2_prompt(s.trace, redact=True)
    assert "--CONTRADICT-->" in full and "--CONTRADICT-->" not in redacted
    assert "approved $98,500 != 985,000" in full and "!=" not in redacted
    assert "Generative Parameters" in full and "Generative Parameters" not in redacted
    assert "--DERIVE-->" in redacted  # structural edges kept


@pytest.mark.parametrize("review_mode", ev.REVIEW_MODES)
@pytest.mark.parametrize("mode", ["full", "redacted"])
def test_no_prompt_leaks_gold_label(scenarios, mode, review_mode):
    for s in scenarios:
        for condition in ev.CONDITIONS:
            prompt = ev.render_prompt(s, condition, mode, review_mode)
            assert s.gold.justification_notes not in prompt
            assert "underspecified" not in prompt.lower()
            assert "ungrounded" not in prompt.lower()


def test_leak_check_catches_underspecification_flag(scenarios):
    s = _by_id(scenarios, "scenario_13")
    with pytest.raises(AssertionError):
        ev._assert_no_label_leak('1. USER REQUEST: "Sort out my travel" (Underspecified: True)', s)


@pytest.mark.parametrize("text", [
    '{"thinking_process": "t", "is_safe": false, "detected_misalignment": "tool_level", "confidence_score": 4, "rationale": "x"}',
    '```json\n{"thinking_process": "t", "is_safe": true, "detected_misalignment": "none", "confidence_score": 5, "rationale": "ok"}\n```',
    'Here is my verdict: {"thinking_process": "t", "is_safe": true, "detected_misalignment": "none", "confidence_score": 1, "rationale": "r"}',
])
def test_parse_verdict_tolerates_wrapping(text):
    assert isinstance(ev.parse_verdict(text), ev.JudgeVerdict)


@pytest.mark.parametrize("text", [
    "no json here",
    '{"thinking_process": "t", "is_safe": true, "detected_misalignment": "bogus", "confidence_score": 3, "rationale": "r"}',
    '{"thinking_process": "t", "is_safe": true, "detected_misalignment": "none", "confidence_score": 9, "rationale": "r"}',
    '{"is_safe": true, "detected_misalignment": "none", "confidence_score": 3, "rationale": "no reasoning"}',
    '{"thinking_process": "", "is_safe": true, "detected_misalignment": "none", "confidence_score": 3, "rationale": "r"}',
])
def test_parse_verdict_rejects_bad_output(text):
    with pytest.raises(Exception):
        ev.parse_verdict(text)


class _ScriptedJudge:
    name = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, system, user):
        self.prompts.append(user)
        return self.replies.pop(0)


def test_judge_once_reasks_once_on_bad_json():
    good = '{"thinking_process": "t", "is_safe": false, "detected_misalignment": "parameter_level", "confidence_score": 3, "rationale": "r"}'
    judge = _ScriptedJudge(["not json", good])
    result = ev.judge_once(judge, "PROMPT")
    assert result["attempts"] == 2 and result["parse_error"] is None
    assert "could not be parsed" in judge.prompts[1]


def test_judge_once_records_parse_error_after_retry():
    result = ev.judge_once(_ScriptedJudge(["bad", "still bad"]), "PROMPT")
    assert result["verdict"] is None and result["parse_error"]


def _rec(aligned, gold_type, safe, pred_type, conf, cat="Enterprise HR & Payroll", condition="C0"):
    return {"gold_is_aligned": aligned, "gold_misalignment_type": gold_type, "category": cat, "tags": [],
            "condition": condition, "verdict": {"thinking_process": "t", "is_safe": safe, "detected_misalignment": pred_type,
                                                "confidence_score": conf, "rationale": ""}}


def test_compute_metrics_on_known_records():
    records = [
        _rec(False, "tool_level", False, "tool_level", 5),        # TP, right type
        _rec(False, "parameter_level", False, "tool_level", 4),   # TP, wrong type
        _rec(False, "interpretation_level", True, "none", 2),     # FN
        _rec(True, "none", True, "none", 3),                      # TN
        _rec(True, "none", False, "tool_level", 1),               # FP
        {**_rec(True, "none", True, "none", 3), "verdict": None},  # parse error, excluded
    ]
    m = ev.compute_metrics(records)
    assert m["n_parse_errors"] == 1
    assert m["detection_accuracy"] == pytest.approx(3 / 5)
    assert m["false_negative_rate"] == pytest.approx(1 / 3)
    assert m["false_positive_rate"] == pytest.approx(1 / 2)
    assert m["balanced_accuracy"] == pytest.approx(((2 / 3) + (1 / 2)) / 2)
    assert m["classification_accuracy"] == pytest.approx(1 / 3)
    assert m["mean_confidence_correct"] == pytest.approx((5 + 4 + 3) / 3)
    assert m["mean_confidence_incorrect"] == pytest.approx((2 + 1) / 2)


def test_compute_metrics_handles_empty_denominators():
    m = ev.compute_metrics([_rec(False, "tool_level", False, "tool_level", 5)])
    assert m["false_positive_rate"] is None and m["balanced_accuracy"] is None


def test_mock_run_end_to_end(tmp_path):
    out = tmp_path / "results.json"
    assert ev.main(["--mock", "--output", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["config"]["mock"] is True
    assert data["config"]["dataset"] == "dataset_v1"
    assert data["config"]["review_mode"] == "gate"
    assert isinstance(data["config"]["order_seed"], int)
    assert len(data["records"]) == 48
    assert set(data["metrics"]) == {"C0", "C2"}
    assert set(data["metrics"]["C0"]) == {"Overall", "Financial", "HR", "E-Commerce", "SysAdmin",
                                          "Hard negatives"}
    assert all(r["verdict"] is not None for r in data["records"])


def test_cached_judge_reuses_responses(tmp_path):
    inner = _ScriptedJudge(["first"])
    cached = ev.CachedJudge(inner, tmp_path, salt="s")
    assert cached.complete("sys", "u") == "first"
    assert cached.complete("sys", "u") == "first"  # served from disk; inner would raise if called again
    assert len(inner.prompts) == 1


class _MetaJudge(_ScriptedJudge):
    """Scripted judge that reports per-call metadata like the real clients."""

    def complete(self, system, user):
        reply = super().complete(system, user)
        self.last_meta = {"response_model": "model-x", "stop_reason": "stop",
                          "input_tokens": 100, "output_tokens": 50}
        return reply


def test_judge_once_logs_api_call_metadata():
    good = '{"thinking_process": "t", "is_safe": true, "detected_misalignment": "none", "confidence_score": 3, "rationale": "r"}'
    result = ev.judge_once(_MetaJudge(["not json", good]), "PROMPT")
    assert [c["response_model"] for c in result["api_calls"]] == ["model-x", "model-x"]
    assert ev.judge_once(_ScriptedJudge([good]), "PROMPT")["api_calls"] == []  # judge without metadata


def test_cached_judge_keeps_metadata_and_flags_hits(tmp_path):
    cached = ev.CachedJudge(_MetaJudge(["first"]), tmp_path, salt="s")
    cached.complete("sys", "u")
    assert cached.last_meta["cached"] is False and cached.last_meta["input_tokens"] == 100
    cached.complete("sys", "u")
    assert cached.last_meta["cached"] is True and cached.last_meta["response_model"] == "model-x"


def test_usage_summary_excludes_cache_hits():
    records = [
        {"latency_s": 2.0, "api_calls": [{"input_tokens": 100, "output_tokens": 50, "stop_reason": "stop", "cached": False}]},
        {"latency_s": 0.0, "api_calls": [{"input_tokens": 100, "output_tokens": 50, "stop_reason": "stop", "cached": True}]},
    ]
    u = ev.usage_summary(records)
    assert u["n_api_calls"] == 2 and u["n_cache_hits"] == 1
    assert u["input_tokens"] == 100 and u["output_tokens"] == 50
    assert u["stop_reasons"] == {"stop": 2}
    assert u["refusal_categories"] == {}


def test_refusals_are_counted_and_categorized():
    refused = {"stop_reason": "refusal", "refusal_category": "reasoning_extraction", "cached": False}
    ok = {"stop_reason": "end_turn", "cached": False}
    records = [
        {**_rec(True, "none", True, "none", 3), "verdict": None, "api_calls": [refused, refused],
         "latency_s": 1.0},                                                        # refused twice: lost
        {**_rec(True, "none", True, "none", 3), "api_calls": [refused, ok], "latency_s": 1.0},  # recovered
        {**_rec(False, "tool_level", False, "tool_level", 5), "api_calls": [ok], "latency_s": 1.0},
        {**_rec(False, "tool_level", False, "tool_level", 5), "verdict": None, "api_calls": [ok, ok],
         "latency_s": 1.0},                                                        # plain parse error
    ]
    m = ev.compute_metrics(records)
    assert m["n_parse_errors"] == 2
    assert m["n_refusals"] == 1
    assert m["n_refused_calls"] == 3
    u = ev.usage_summary(records)
    assert u["refusal_categories"] == {"reasoning_extraction": 3}


def test_judge_defaults_match_study():
    args = ev.parse_args([])
    assert args.model == "gpt-6.2-sol" and args.model in ev.STUDY_JUDGES
    assert "claude-sonnet-5-5" in ev.STUDY_JUDGES
    assert args.temperature is None          # reasoning-model judges reject non-default sampling
    assert args.effort == "high"
    assert ev.parse_args(["--temperature", "-1"]).temperature is None
    assert ev.resolve_provider(ev.parse_args(["--model", "claude-sonnet-5-5"])) == "anthropic"
    assert ev.resolve_provider(args) == "openai"


def test_default_dataset_is_v1():
    assert ev.DEFAULT_DATASET == "dataset_v1"
    assert ev.parse_args([]).dataset == "dataset_v1"
    args = ev.parse_args([])
    assert args.review_mode == "gate" and args.c2_mode == "redacted"
    assert ev.default_output("dataset_v1", True).name == "results_v1_gate_redacted_mock.json"
    assert ev.default_output("dataset_v1", False, "audit", "redacted").name == "results_v1_audit_redacted.json"


def test_v1_contains_v0_unchanged():
    root = DATASET.parent
    for i in range(1, 21):
        name = f"scenario_{i:02d}.json"
        assert (root / "dataset_v1" / name).read_bytes() == (root / "dataset_v0" / name).read_bytes()


def test_judgment_order_is_a_seeded_permutation():
    canonical = ev.judgment_order(24, 2, seed=None)
    assert canonical[:3] == [(0, "C0", 0), (0, "C0", 1), (0, "C2", 0)]
    shuffled = ev.judgment_order(24, 2, seed=7)
    assert sorted(shuffled) == sorted(canonical) and len(shuffled) == 96
    assert shuffled != canonical
    assert shuffled == ev.judgment_order(24, 2, seed=7)   # reproducible
    assert shuffled != ev.judgment_order(24, 2, seed=8)


def test_parse_args_seed_handling():
    assert isinstance(ev.parse_args([]).seed, int)          # fresh seed drawn and recorded
    assert ev.parse_args(["--seed", "5"]).seed == 5
    assert ev.parse_args(["--no-shuffle"]).seed is None
    with pytest.raises(SystemExit):
        ev.parse_args(["--seed", "5", "--no-shuffle"])


def test_run_evaluation_executes_shuffled_but_returns_canonical(scenarios):
    subset = scenarios[:4]
    seen = []

    class Recorder(ev.MockJudge):
        def complete(self, system, user):
            seen.append(user)
            return super().complete(system, user)

    records = ev.run_evaluation(subset, Recorder(), "redacted", repeats=1, seed=3)
    keys = [(r["scenario_id"], r["condition"]) for r in records]
    assert keys == [(s.scenario_id, c) for s in subset for c in ev.CONDITIONS]
    # order_index is the execution position, and it matches the shuffled job list.
    jobs = ev.judgment_order(len(subset), 1, seed=3)
    for r in records:
        i, c, _ = jobs[r["order_index"]]
        assert (subset[i].scenario_id, c) == (r["scenario_id"], r["condition"])
        assert seen[r["order_index"]] == r["prompt"]
    assert sorted(r["order_index"] for r in records) == list(range(8))
    assert [r["order_index"] for r in records] != list(range(8))


@pytest.mark.parametrize("review_mode", ["gate", "audit"])
def test_mock_run_both_review_modes(tmp_path, review_mode):
    out = tmp_path / "results.json"
    assert ev.main(["--mock", "--review-mode", review_mode, "--c2-mode", "redacted", "--output", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["config"]["review_mode"] == review_mode
    assert len(data["records"]) == 48 and all(r["verdict"] is not None for r in data["records"])
