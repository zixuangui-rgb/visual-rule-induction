from __future__ import annotations

import copy
import hashlib
import json
from types import SimpleNamespace
from typing import Any

import pytest
from switchdoor_ab.contracts import ContractError, Event
from switchdoor_ab.experiment_a import factual_event
from switchdoor_ab.experiment_b import ExactNextControl, encode_input
from switchdoor_ab.parser import ParsedFrame, PublicRGBParser
from switchdoor_ab.planning import movement_plan
from switchdoor_ab.reader import reader_prompt
from switchdoor_ab.topology import materialize_root
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.model import (
    ACTIONS,
    Action,
    Rule,
    SwitchMapping,
    initial_state,
    step,
)
from switchdoor_three_level.render import render_rgb

import switchdoor_c.binding as binding_module
from switchdoor_c.binding import REQUIRED_ARTIFACT_ROLES, _validate_c0_bridge
from switchdoor_c.experiment import canonical_sha256, predictor_backed_plan

PROMPT_SHA256 = "9" * 64


class _FrozenExactPredictor:
    training = False

    def requires_grad_(self, _value: bool) -> _FrozenExactPredictor:
        return self

    def eval(self) -> _FrozenExactPredictor:
        return self

    @staticmethod
    def predict(inputs: Any) -> Any:
        return ExactNextControl.predict(inputs)

    @staticmethod
    def parameters() -> tuple[Any, ...]:
        return ()


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _valid_c0_trace(
    *,
    protocol_id: str,
    c0_binding_id: str,
    root_id: str,
    seed: int,
    mapping_name: str,
    adapter_identity: str,
    predictor_identity: str,
) -> dict[str, Any]:
    mapping = SwitchMapping(mapping_name)
    typed_rule = mapping_name.upper()
    root = materialize_root(
        root_id,
        transforms=("identity", "identity", "identity"),
    )
    render_config = load_environment_config()["render"]
    parser = PublicRGBParser.registered()

    l1_spec = root.levels[0].spec
    state = initial_state(l1_spec)
    rgb = render_rgb(l1_spec, state, render_config)
    layout = parser.parse_initial(rgb).layout
    hashes = [hashlib.sha256(rgb).hexdigest()]
    events: list[Event] = []
    reader_events: tuple[Event, ...] | None = None

    def execute(action: Action) -> None:
        nonlocal state, rgb, reader_events
        before = ParsedFrame(layout, state)
        state = step(l1_spec, state, action, Rule(mapping))
        rgb = render_rgb(l1_spec, state, render_config)
        after = parser.parse(rgb, layout)
        event = factual_event(
            f"c0-s{seed}-{mapping_name}-e{len(events) + 1}",
            action,
            before,
            after,
            "WIN" if state.terminated else "CONTINUE",
        )
        events.append(event)
        hashes.append(hashlib.sha256(rgb).hexdigest())
        if event.informative and reader_events is None:
            reader_events = tuple(events)

    route = movement_plan(l1_spec, state, l1_spec.red_switch)
    assert route is not None
    for action in route:
        execute(action)
    execute(Action.INTERACT)
    route = movement_plan(l1_spec, state, l1_spec.goal)
    assert route is not None
    for action in route:
        execute(action)
    assert state.terminated and reader_events is not None
    support_id = reader_events[-1].event_id
    proposal = {
        "mapping": typed_rule,
        "supporting_event_ids": [support_id],
        "contradicting_event_ids": [],
    }

    l2_spec = root.levels[1].spec
    l2_state = initial_state(l2_spec)
    l2_rgb = render_rgb(l2_spec, l2_state, render_config)
    l2_frame = parser.parse_initial(l2_rgb)
    query = binding_module._c0_qualification_input(
        l2_frame,
        binding_module.TypedRule(typed_rule),
    )
    query_dict = binding_module._predictor_input_dict(query)
    predictor = ExactNextControl()
    qualification_prediction = predictor.predict(query).value
    plan = predictor_backed_plan(l2_frame, binding_module.TypedRule(typed_rule), predictor)
    assert plan.plan
    selected_action = plan.plan[0]
    before_hash = hashlib.sha256(l2_rgb).hexdigest()
    after_state = step(l2_spec, l2_state, selected_action, Rule(mapping))
    after_rgb = render_rgb(l2_spec, after_state, render_config)
    after_frame = parser.parse(after_rgb, l2_frame.layout)
    real_event = factual_event(
        f"c0-s{seed}-{mapping_name}-real-l2",
        selected_action,
        l2_frame,
        after_frame,
        "WIN" if after_state.terminated else "CONTINUE",
    )
    predictor_requests = [
        {
            "call_site": "qualification",
            "serialized_input": query_dict,
            "prediction": qualification_prediction,
        },
        *[
            {
                "call_site": "planner",
                "serialized_input": request.serialized_input,
                "prediction": request.prediction,
            }
            for request in plan.requests
        ],
    ]
    return {
        "protocol_id": protocol_id,
        "c0_binding_id": c0_binding_id,
        "row_id": f"c0_s{seed}_{mapping_name}",
        "root_id": root_id,
        "split": "development",
        "transforms": ["identity", "identity", "identity"],
        "mapping_twin": mapping_name.upper(),
        "model_seed": seed,
        "reader_adapter_identity": adapter_identity,
        "conditioned_checkpoint_identity": predictor_identity,
        "l1_public_observation_hashes": hashes,
        "factual_events": [event.to_model_dict() for event in events],
        "reader_calls": [
            {
                "point": "L1:after_informative_red_interact",
                "serialized_input": reader_prompt(reader_events),
                "raw_output": json.dumps(proposal, sort_keys=True),
                "parsed_proposal": proposal,
                "verification": {
                    "accepted": True,
                    "mapping": typed_rule,
                    "reason": "grounded",
                },
                "belief_before": "UNKNOWN",
                "belief_after": typed_rule,
                "elapsed_seconds": 0.1,
                "outcome": "ACCEPTED_KNOWN",
            }
        ],
        "verified_typed_rule": typed_rule,
        "l2_initial_public_rgb_hash": before_hash,
        "qualification_query_template_id": "registered-red-interact-v1",
        "qualification_predictor_input_id": canonical_sha256(query_dict),
        "qualification_encoded_input": encode_input(query, rule_conditioned=True).tolist(),
        "qualification_prediction": qualification_prediction,
        "planner_expansions": 1,
        "qualification_predictor_request_count": 1,
        "planner_predictor_request_count": len(plan.requests),
        "predictor_requests": predictor_requests,
        "selected_plan": [action.value for action in plan.plan],
        "decision_source": "PREDICTOR_BACKED",
        "selected_action": selected_action.value,
        "real_l2_transition": {
            "action": selected_action.value,
            "before_rgb_hash": before_hash,
            "after_rgb_hash": hashlib.sha256(after_rgb).hexdigest(),
            "event": real_event.to_model_dict(),
        },
        "prediction_written_to_fact": False,
        "private_fields_seen_by_reader": [],
        "private_fields_seen_by_predictor": [],
        "model_outcome": {},
        "infrastructure_incidents": [],
        "trace_status": "COMPLETE",
    }


def _bundle() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    artifacts = {role: {"path": role, "sha256": _digest(role)} for role in REQUIRED_ARTIFACT_ROLES}
    adapters = {
        str(seed): {"path": f"adapter-{seed}", "tree_sha256": _digest(f"adapter-{seed}")}
        for seed in (0, 1, 2)
    }
    predictors = {
        str(seed): {"path": f"predictor-{seed}", "sha256": _digest(f"predictor-{seed}")}
        for seed in (0, 1, 2)
    }
    runtime = {
        "base_model_identity": f"Qwen/Qwen3.5-9B@{'a' * 40}",
        "artifacts": artifacts,
        "reader_adapters": adapters,
        "conditioned_predictors": predictors,
    }
    protocol_id = "switchdoor-c0-composition-acceptance-v1"
    contract_sha256 = "6822e18c00a8178db64c0a6bd5f6af68618188ca80d63bbe7a05aaa776258d82"
    root_id = binding_module.ab_registry("development")[0].root_id
    row_ids = [
        f"c0_s{seed}_{mapping}" for seed in (0, 1, 2) for mapping in ("same_color", "cross_color")
    ]
    payload = {
        "protocol_id": protocol_id,
        "c0_contract_sha256": contract_sha256,
        "binding_complete": True,
        "base_model_identity": runtime["base_model_identity"],
        "prompt_sha256": PROMPT_SHA256,
        "runner_source_sha256": _digest("runner"),
        "root_id": root_id,
        "d4_transforms": ["identity", "identity", "identity"],
        "run_order": row_ids,
        "reused_hashes": [
            *(value["tree_sha256"] for value in adapters.values()),
            *(value["sha256"] for value in predictors.values()),
            *(
                artifacts[role]["sha256"]
                for role in REQUIRED_ARTIFACT_ROLES
                - {"c0_runtime_bindings", "c0_traces", "c0_summary", "c0_server_return"}
            ),
        ],
        "action_enumeration_order": [action.value for action in ACTIONS],
        "effect_adapter": {
            "NO_CHANGE": "IDENTITY",
            "OPEN_RED": "SET_RED_OPEN_TRUE",
            "OPEN_BLUE": "SET_BLUE_OPEN_TRUE",
        },
        "qualification": {"exact_headroom": True},
    }
    c0_runtime = {
        "binding_payload": payload,
        "c0_binding_id": canonical_sha256(payload),
    }
    checks = {
        name: {"status": "PASS", "evidence": {}} for name in binding_module.C0_REQUIRED_CHECKS
    }
    summary = {
        "protocol_id": protocol_id,
        "c0_contract_sha256": contract_sha256,
        "c0_binding_id": c0_runtime["c0_binding_id"],
        "status": "C0_GO_TO_PROTOCOL_C_FREEZE",
        "registered_rows": 6,
        "observed_rows": 6,
        "performance_gate_applied": False,
        "confidence_interval_computed": False,
        "checks": checks,
        "routing_selftests": {
            "KNOWN_SENTINEL": {"status": "PASS"},
            "UNKNOWN_SENTINEL": {"status": "PASS"},
        },
        "conditioned_checkpoint_adapter_selftest": {
            str(seed): {
                "status": "PASS",
                "checkpoint_sha256": predictors[str(seed)]["sha256"],
            }
            for seed in (0, 1, 2)
        },
        "artifact_sha256": {
            "runtime_bindings": artifacts["c0_runtime_bindings"]["sha256"],
            "traces": artifacts["c0_traces"]["sha256"],
        },
        "unresolved_incidents": [],
        "rows_reaching_predictor_backed_branch": 6,
    }
    traces: list[dict[str, Any]] = []
    for seed in (0, 1, 2):
        for mapping in ("same_color", "cross_color"):
            traces.append(
                _valid_c0_trace(
                    protocol_id=protocol_id,
                    c0_binding_id=c0_runtime["c0_binding_id"],
                    root_id=root_id,
                    seed=seed,
                    mapping_name=mapping,
                    adapter_identity=adapters[str(seed)]["tree_sha256"],
                    predictor_identity=predictors[str(seed)]["sha256"],
                )
            )
    known_trace = traces[0]
    planner_requests = [
        request
        for request in known_trace["predictor_requests"]
        if "planner" in request["call_site"]
    ]
    summary["routing_selftests"]["KNOWN_SENTINEL"]["evidence"] = {
        "factual_ledger_before": [],
        "factual_ledger_after": [],
        "belief_before": "SAME_COLOR",
        "belief_after": "SAME_COLOR",
        "prediction_written_to_fact": False,
        "predictor_requests": planner_requests,
        "selected_plan": known_trace["selected_plan"],
        "decision_source": "PREDICTOR_BACKED",
    }
    summary["routing_selftests"]["UNKNOWN_SENTINEL"]["evidence"] = {
        "factual_ledger_before": [],
        "factual_ledger_after": [],
        "belief_before": "UNKNOWN",
        "belief_after": "UNKNOWN",
        "prediction_written_to_fact": False,
        "predictor_requests": [],
        "selected_plan": None,
        "decision_source": "UNKNOWN_FALLBACK",
    }
    for seed in (0, 1, 2):
        trace = traces[seed * 2]
        request = trace["predictor_requests"][0]
        summary["conditioned_checkpoint_adapter_selftest"][str(seed)]["evidence"] = {
            "serialized_input": request["serialized_input"],
            "encoded_input": trace["qualification_encoded_input"],
            "prediction": request["prediction"],
            "effect_adapter_consumed": True,
            "prediction_written_to_fact": False,
            "checkpoint_sha256_before": predictors[str(seed)]["sha256"],
            "checkpoint_sha256_after": predictors[str(seed)]["sha256"],
            "training_mode": False,
            "requires_grad_parameter_count": 0,
            "optimizer_steps": 0,
        }
    return runtime, c0_runtime, summary, traces


def _install_bundle(
    monkeypatch: pytest.MonkeyPatch,
    c0_runtime: dict[str, Any],
    summary: dict[str, Any],
    traces: list[dict[str, Any]],
) -> None:
    monkeypatch.setattr(binding_module, "ab_prompt_sha256", lambda: PROMPT_SHA256)
    monkeypatch.setattr(
        binding_module,
        "load_checkpoint",
        lambda *_args, **_kwargs: SimpleNamespace(model=_FrozenExactPredictor()),
    )
    monkeypatch.setattr(binding_module, "file_sha256", lambda path: _digest(str(path)))
    monkeypatch.setattr(
        binding_module,
        "read_text",
        lambda _path: (
            f"status C0_GO_TO_PROTOCOL_C_FREEZE c0_binding_id {c0_runtime['c0_binding_id']}"
        ),
    )
    monkeypatch.setattr(
        binding_module,
        "read_json",
        lambda path: c0_runtime if str(path) == "c0_runtime_bindings" else summary,
    )
    monkeypatch.setattr(binding_module, "read_jsonl", lambda _path: traces)


def test_c0_canonical_payload_and_six_routes_validate(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime, c0_runtime, summary, traces = _bundle()
    _install_bundle(monkeypatch, c0_runtime, summary, traces)

    result = _validate_c0_bridge(runtime)

    assert result[0] == c0_runtime["c0_binding_id"]


@pytest.mark.parametrize(
    "mutation",
    ["payload", "incomplete", "wrong_pair", "prompt", "missing_prompt"],
)
def test_c0_bridge_tampering_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    runtime, c0_runtime, summary, traces = _bundle()
    c0_runtime = copy.deepcopy(c0_runtime)
    summary = copy.deepcopy(summary)
    traces = copy.deepcopy(traces)
    if mutation == "payload":
        c0_runtime["binding_payload"]["runner_source_sha256"] = _digest("changed")
    elif mutation == "incomplete":
        c0_runtime["binding_payload"]["binding_complete"] = False
        c0_runtime["c0_binding_id"] = canonical_sha256(c0_runtime["binding_payload"])
        summary["c0_binding_id"] = c0_runtime["c0_binding_id"]
        for row in traces:
            row["c0_binding_id"] = c0_runtime["c0_binding_id"]
    elif mutation == "wrong_pair":
        traces[0]["reader_adapter_identity"] = runtime["reader_adapters"]["1"]["tree_sha256"]
    else:
        if mutation == "prompt":
            c0_runtime["binding_payload"]["prompt_sha256"] = "0" * 64
        else:
            c0_runtime["binding_payload"].pop("prompt_sha256")
        c0_runtime["c0_binding_id"] = canonical_sha256(c0_runtime["binding_payload"])
        summary["c0_binding_id"] = c0_runtime["c0_binding_id"]
        for row in traces:
            row["c0_binding_id"] = c0_runtime["c0_binding_id"]
    _install_bundle(monkeypatch, c0_runtime, summary, traces)

    with pytest.raises(ContractError):
        _validate_c0_bridge(runtime)


@pytest.mark.parametrize(
    "mutation",
    ["reader_input", "event_private_field", "predictor_private_field"],
)
def test_c0_raw_firewall_is_recomputed(
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    runtime, c0_runtime, summary, traces = _bundle()
    traces = copy.deepcopy(traces)
    if mutation == "reader_input":
        traces[0]["reader_calls"][0]["serialized_input"] = (
            "PRIVATE true_mapping=cross_color oracle_actions=1"
        )
    elif mutation == "event_private_field":
        traces[0]["factual_events"][0]["true_mapping"] = "cross_color"
    else:
        traces[0]["predictor_requests"][0]["serialized_input"]["true_mapping"] = "cross_color"
    _install_bundle(monkeypatch, c0_runtime, summary, traces)

    with pytest.raises(ContractError):
        _validate_c0_bridge(runtime)


@pytest.mark.parametrize(
    "mutation",
    ["verified_belief", "invalid_prediction", "infrastructure", "real_transition"],
)
def test_c0_raw_route_is_replayed(
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    runtime, c0_runtime, summary, traces = _bundle()
    traces = copy.deepcopy(traces)
    if mutation == "verified_belief":
        traces[1]["verified_typed_rule"] = "SAME_COLOR"
    elif mutation == "invalid_prediction":
        traces[0]["predictor_requests"][0]["prediction"] = "ORACLE_EFFECT"
    elif mutation == "infrastructure":
        traces[0]["reader_calls"][0]["outcome"] = "INFRASTRUCTURE_ERROR"
    else:
        traces[0]["real_l2_transition"]["after_rgb_hash"] = "0" * 64
    _install_bundle(monkeypatch, c0_runtime, summary, traces)

    with pytest.raises(ContractError):
        _validate_c0_bridge(runtime)


def test_c0_human_return_must_share_binding_and_go_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime, c0_runtime, summary, traces = _bundle()
    _install_bundle(monkeypatch, c0_runtime, summary, traces)
    monkeypatch.setattr(binding_module, "read_text", lambda _path: "C0_GO_TO_PROTOCOL_C_FREEZE")

    with pytest.raises(ContractError):
        _validate_c0_bridge(runtime)


@pytest.mark.parametrize("omit_summary_closure", [False, True])
def test_c0_go_requires_explicitly_closed_infrastructure_incidents(
    monkeypatch: pytest.MonkeyPatch,
    omit_summary_closure: bool,
) -> None:
    runtime, c0_runtime, summary, traces = _bundle()
    summary = copy.deepcopy(summary)
    traces = copy.deepcopy(traces)
    if omit_summary_closure:
        summary.pop("unresolved_incidents")
    traces[0]["infrastructure_incidents"] = [
        {"status": "OPEN", "error": "simulated unresolved OOM"}
    ]
    _install_bundle(monkeypatch, c0_runtime, summary, traces)

    with pytest.raises(ContractError):
        _validate_c0_bridge(runtime)


def test_c0_go_accepts_a_recorded_incident_only_when_explicitly_resolved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime, c0_runtime, summary, traces = _bundle()
    traces = copy.deepcopy(traces)
    traces[0]["infrastructure_incidents"] = [
        {"status": "RESOLVED", "error": "transient loader failure"}
    ]
    _install_bundle(monkeypatch, c0_runtime, summary, traces)

    assert _validate_c0_bridge(runtime)[0] == c0_runtime["c0_binding_id"]


@pytest.mark.parametrize("mutation", ["routing_status", "checkpoint_hash"])
def test_c0_selftests_are_replayed(
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    runtime, c0_runtime, summary, traces = _bundle()
    summary = copy.deepcopy(summary)
    if mutation == "routing_status":
        summary["routing_selftests"]["KNOWN_SENTINEL"]["status"] = "FAIL"
    else:
        summary["conditioned_checkpoint_adapter_selftest"]["0"]["checkpoint_sha256"] = "0" * 64
    _install_bundle(monkeypatch, c0_runtime, summary, traces)

    with pytest.raises(ContractError):
        _validate_c0_bridge(runtime)


def test_c0_direct_selftest_recomputes_positive_rule_headroom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime, c0_runtime, summary, traces = _bundle()
    _install_bundle(monkeypatch, c0_runtime, summary, traces)
    root = materialize_root(
        binding_module.ab_registry("development")[0].root_id,
        transforms=("identity", "identity", "identity"),
    )
    spec = root.levels[1].spec
    frame = PublicRGBParser.registered().parse_initial(
        render_rgb(spec, initial_state(spec), load_environment_config()["render"])
    )
    monkeypatch.setattr(
        binding_module,
        "exact_consequence",
        lambda _query: binding_module.Consequence.NO_CHANGE,
    )

    with pytest.raises(ContractError, match="lacks exact rule headroom"):
        binding_module._validate_c0_selftests(runtime=runtime, frame=frame)


def test_c0_timeout_must_reach_the_registered_hard_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime, c0_runtime, summary, traces = _bundle()
    traces = copy.deepcopy(traces)
    call = traces[0]["reader_calls"][0]
    call.update(
        {
            "raw_output": None,
            "parsed_proposal": None,
            "verification": None,
            "belief_after": "UNKNOWN",
            "elapsed_seconds": 0.1,
            "outcome": "TIMEOUT",
        }
    )
    _install_bundle(monkeypatch, c0_runtime, summary, traces)

    with pytest.raises(ContractError):
        _validate_c0_bridge(runtime)


@pytest.mark.parametrize("field", ["reader_adapter_identity", "conditioned_checkpoint_identity"])
def test_c0_model_identity_cannot_hide_wrong_seed_next_to_registered_hash(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
) -> None:
    runtime, c0_runtime, summary, traces = _bundle()
    traces = copy.deepcopy(traces)
    traces[0][field] = {
        "actual": traces[2][field],
        "registered": traces[0][field],
    }
    _install_bundle(monkeypatch, c0_runtime, summary, traces)

    with pytest.raises(ContractError):
        _validate_c0_bridge(runtime)
