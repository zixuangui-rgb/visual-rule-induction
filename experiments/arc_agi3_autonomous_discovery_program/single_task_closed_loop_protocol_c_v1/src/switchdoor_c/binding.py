"""Immutable artifact and design binding created before Protocol C model calls."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from switchdoor_ab.cli import (
    _prompt_sha256 as ab_prompt_sha256,
)
from switchdoor_ab.cli import (
    _scientific_implementation_sha256 as ab_implementation_sha256,
)
from switchdoor_ab.config import scientific_config_sha256 as ab_config_sha256
from switchdoor_ab.contracts import ContractError, RuleBelief, TypedRule
from switchdoor_ab.experiment_a import factual_event
from switchdoor_ab.experiment_b import (
    Consequence,
    ExactNextControl,
    PredictorInput,
    encode_input,
    exact_consequence,
    load_checkpoint,
    predictor_input_from_parsed_frame,
)
from switchdoor_ab.parser import ParsedFrame, PublicRGBParser
from switchdoor_ab.planning import choose_action, movement_plan
from switchdoor_ab.reader import parse_reader_output, reader_prompt
from switchdoor_ab.topology import materialize_root as ab_materialize_root
from switchdoor_ab.topology import registry as ab_registry
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.model import (
    ACTIONS,
    Action,
    Color,
    Rule,
    SwitchMapping,
    initial_state,
    step,
)
from switchdoor_three_level.render import render_rgb

from .config import load_config, scientific_config_sha256
from .experiment import (
    _apply_predicted_effect,
    _event_from_model_dict,
    canonical_sha256,
    predictor_backed_plan,
)
from .topology import (
    audit_protocol_c_topology,
    build_protocol_c_registry,
    candidate_position,
    protocol_c_transforms,
    run_schedule_sha256,
)

RUNTIME_SCHEMA = "switchdoor-protocol-c-runtime-v1"
FREEZE_SCHEMA = "switchdoor-protocol-c-freeze-v1"
REQUIRED_ARTIFACT_ROLES = {
    "c0_runtime_bindings",
    "c0_traces",
    "c0_summary",
    "c0_server_return",
    "a_freeze_manifest",
    "a_confirmation_receipt",
    "a_score",
    "a_rows",
    "a_assays",
    "a_training_manifest",
    "b_manifest",
    "b_raw_predictions",
}
_COMMIT_SHA = re.compile(r"[0-9a-f]{40,64}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_TREE_IDENTITY = re.compile(r"sha256:([0-9a-f]{64})")
C0_REQUIRED_CHECKS = {
    "artifact_binding",
    "denominator",
    "headroom",
    "input_firewall",
    "prediction_fact_separation",
    "predictor_in_planner_instrumentation",
    "real_action_receipt",
}
C0_TRACE_FIELDS = {
    "protocol_id",
    "c0_binding_id",
    "row_id",
    "root_id",
    "split",
    "transforms",
    "mapping_twin",
    "model_seed",
    "reader_adapter_identity",
    "conditioned_checkpoint_identity",
    "l1_public_observation_hashes",
    "factual_events",
    "reader_calls",
    "verified_typed_rule",
    "l2_initial_public_rgb_hash",
    "qualification_query_template_id",
    "qualification_predictor_input_id",
    "qualification_encoded_input",
    "qualification_prediction",
    "planner_expansions",
    "qualification_predictor_request_count",
    "planner_predictor_request_count",
    "predictor_requests",
    "selected_plan",
    "decision_source",
    "selected_action",
    "real_l2_transition",
    "prediction_written_to_fact",
    "private_fields_seen_by_reader",
    "private_fields_seen_by_predictor",
    "model_outcome",
    "infrastructure_incidents",
    "trace_status",
}


def file_sha256(path: str | Path) -> str:
    source = Path(path)
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(path: str | Path) -> str:
    source = Path(path)
    if not source.is_dir():
        raise ContractError(f"artifact directory is missing: {source}")
    files = sorted(candidate for candidate in source.rglob("*") if candidate.is_file())
    if not files:
        raise ContractError(f"artifact directory is empty: {source}")
    digest = hashlib.sha256()
    for candidate in files:
        digest.update(str(candidate.relative_to(source)).encode("utf-8"))
        digest.update(bytes.fromhex(file_sha256(candidate)))
    return digest.hexdigest()


def parse_base_model_identity(identity: str, source: str) -> dict[str, str]:
    """Return one of the two mechanically verifiable base-model bindings."""

    tree_match = _TREE_IDENTITY.fullmatch(identity)
    if tree_match is not None:
        return {
            "mode": "local_tree_sha256",
            "source": source,
            "tree_sha256": tree_match.group(1),
        }
    if "@" not in identity:
        raise ContractError("base_model_identity must bind a Hugging Face commit or tree SHA-256")
    repository, revision = identity.rsplit("@", 1)
    if not repository or source != repository or _COMMIT_SHA.fullmatch(revision) is None:
        raise ContractError(
            "Hugging Face base identity must equal base_model_path@<40-or-64-hex-commit>"
        )
    if Path(source).expanduser().exists():
        raise ContractError(
            "a local base_model_path must use sha256:<tree-digest>, not a claimed repository commit"
        )
    return {
        "mode": "huggingface_commit",
        "source": repository,
        "revision": revision,
    }


def read_json(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(f"cannot load JSON artifact: {source}") from error
    if not isinstance(value, dict):
        raise ContractError(f"JSON artifact must contain one object: {source}")
    return value


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    rows: list[dict[str, Any]] = []
    try:
        lines = source.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ContractError(f"cannot load JSONL artifact: {source}") from error
    for line_number, line in enumerate(lines, start=1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ContractError(f"invalid JSONL line {line_number}: {source}") from error
        if not isinstance(row, dict):
            raise ContractError(f"JSONL line {line_number} is not an object: {source}")
        rows.append(row)
    if not rows:
        raise ContractError(f"JSONL artifact is empty: {source}")
    return rows


def read_text(path: str | Path) -> str:
    source = Path(path)
    try:
        value = source.read_text(encoding="utf-8")
    except OSError as error:
        raise ContractError(f"cannot load text artifact: {source}") from error
    if not value.strip():
        raise ContractError(f"text artifact is empty: {source}")
    return value


def write_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)


def write_jsonl(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    temporary.replace(destination)


def _contains_scalar(value: Any, target: Any) -> bool:
    if value == target:
        return True
    if isinstance(value, Mapping):
        return any(_contains_scalar(item, target) for item in value.values())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return any(_contains_scalar(item, target) for item in value)
    return False


def protocol_c_implementation_sha256() -> str:
    digest = hashlib.sha256()
    source_root = Path(__file__).resolve().parent
    files = sorted(source_root.glob("*.py"))
    if not files:
        raise ContractError("Protocol C source tree is empty")
    for candidate in files:
        digest.update(f"switchdoor_c/{candidate.name}".encode())
        digest.update(bytes.fromhex(file_sha256(candidate)))
    digest.update(b"config/experiment.json")
    digest.update(bytes.fromhex(scientific_config_sha256()))
    return digest.hexdigest()


def _artifact_entry(value: Any, role: str) -> dict[str, str]:
    if not isinstance(value, Mapping) or set(value) != {"path", "sha256"}:
        raise ContractError(f"runtime artifact {role} must contain path and sha256")
    path = value["path"]
    expected = value["sha256"]
    if not isinstance(path, str) or not path or not isinstance(expected, str):
        raise ContractError(f"runtime artifact {role} is malformed")
    actual = file_sha256(path)
    if actual != expected:
        raise ContractError(f"runtime artifact hash mismatch: {role}")
    return {"path": str(Path(path).resolve()), "sha256": actual}


def validate_runtime_config(path: str | Path) -> dict[str, Any]:
    runtime = read_json(path)
    if runtime.get("schema") != RUNTIME_SCHEMA:
        raise ContractError("Protocol C runtime schema changed")
    if (
        not isinstance(runtime.get("base_model_identity"), str)
        or not runtime["base_model_identity"]
    ):
        raise ContractError("runtime must provide an immutable base_model_identity")
    if not isinstance(runtime.get("base_model_path"), str) or not runtime["base_model_path"]:
        raise ContractError("runtime must provide base_model_path")
    base_spec = parse_base_model_identity(
        runtime["base_model_identity"], runtime["base_model_path"]
    )
    if (
        base_spec["mode"] == "local_tree_sha256"
        and tree_sha256(runtime["base_model_path"]) != base_spec["tree_sha256"]
    ):
        raise ContractError("local base-model tree differs from base_model_identity")
    lease_value = runtime.get("confirmation_lease_path")
    if not isinstance(lease_value, str) or not lease_value:
        raise ContractError("runtime must provide one persistent confirmation_lease_path")
    lease_path = Path(lease_value).expanduser().resolve()
    if lease_path.suffix != ".json":
        raise ContractError("confirmation_lease_path must identify one persistent JSON file")

    artifacts = runtime.get("artifacts")
    if not isinstance(artifacts, Mapping) or set(artifacts) != REQUIRED_ARTIFACT_ROLES:
        raise ContractError("runtime artifact roles differ from the registered set")
    checked_artifacts = {
        role: _artifact_entry(artifacts[role], role) for role in sorted(REQUIRED_ARTIFACT_ROLES)
    }

    adapters = runtime.get("reader_adapters")
    predictors = runtime.get("conditioned_predictors")
    if not isinstance(adapters, Mapping) or set(adapters) != {"0", "1", "2"}:
        raise ContractError("runtime must bind Reader adapters for seeds 0,1,2")
    if not isinstance(predictors, Mapping) or set(predictors) != {"0", "1", "2"}:
        raise ContractError("runtime must bind conditioned predictors for seeds 0,1,2")
    checked_adapters: dict[str, dict[str, str]] = {}
    checked_predictors: dict[str, dict[str, str]] = {}
    for seed in ("0", "1", "2"):
        adapter = adapters[seed]
        if not isinstance(adapter, Mapping) or set(adapter) != {"path", "tree_sha256"}:
            raise ContractError(f"Reader adapter seed {seed} binding is malformed")
        actual_tree = tree_sha256(str(adapter["path"]))
        if actual_tree != adapter["tree_sha256"]:
            raise ContractError(f"Reader adapter seed {seed} tree hash mismatch")
        checked_adapters[seed] = {
            "path": str(Path(str(adapter["path"])).resolve()),
            "tree_sha256": actual_tree,
        }

        predictor = predictors[seed]
        if not isinstance(predictor, Mapping) or set(predictor) != {"path", "sha256"}:
            raise ContractError(f"conditioned predictor seed {seed} binding is malformed")
        actual_checkpoint = file_sha256(str(predictor["path"]))
        if actual_checkpoint != predictor["sha256"]:
            raise ContractError(f"conditioned predictor seed {seed} hash mismatch")
        loaded = load_checkpoint(str(predictor["path"]), expected_sha256=actual_checkpoint)
        if loaded.info.model_config.rule_conditioned is not True:
            raise ContractError(f"predictor seed {seed} is not rule-conditioned")
        if loaded.info.training_config.seed != int(seed):
            raise ContractError(f"predictor seed {seed} training seed mismatch")
        checked_predictors[seed] = {
            "path": str(Path(str(predictor["path"])).resolve()),
            "sha256": actual_checkpoint,
        }

    result = dict(runtime)
    result["artifacts"] = checked_artifacts
    result["reader_adapters"] = checked_adapters
    result["conditioned_predictors"] = checked_predictors
    model_source = Path(runtime["base_model_path"]).expanduser()
    result["base_model_path"] = (
        str(model_source.resolve()) if model_source.exists() else runtime["base_model_path"]
    )
    result["base_model_verification"] = base_spec
    result["confirmation_lease_path"] = str(lease_path)
    return result


def _normalized_mapping(value: Any) -> str:
    if not isinstance(value, str):
        raise ContractError("C0 trace mapping_twin must be a string")
    normalized = value.strip().lower()
    if normalized not in {"same_color", "cross_color"}:
        raise ContractError(f"C0 trace has an invalid mapping_twin: {value!r}")
    return normalized


def _contains_key(value: Any, target: str) -> bool:
    if isinstance(value, Mapping):
        return target in value or any(_contains_key(item, target) for item in value.values())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return any(_contains_key(item, target) for item in value)
    return False


def _key_values(value: Any, target: str) -> list[Any]:
    found: list[Any] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key == target:
                found.append(item)
            found.extend(_key_values(item, target))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            found.extend(_key_values(item, target))
    return found


def _identity_sha256s(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, str):
        if _SHA256.fullmatch(value):
            found.add(value)
        tree = _TREE_IDENTITY.fullmatch(value)
        if tree is not None:
            found.add(tree.group(1))
    elif isinstance(value, Mapping):
        for item in value.values():
            found.update(_identity_sha256s(item))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            found.update(_identity_sha256s(item))
    return found


def _identity_paths(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, Mapping):
        for key, item in value.items():
            if isinstance(key, str) and key.lower().endswith("path") and isinstance(item, str):
                found.add(str(Path(item).expanduser().resolve()))
            found.update(_identity_paths(item))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            found.update(_identity_paths(item))
    return found


def _require_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ContractError(f"{label} must be one lowercase SHA-256 digest")
    return value


def _require_plain_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f"{label} must be an integer")
    return value


def _c0_factual_events(value: Any) -> tuple[Any, ...]:
    """Reconstruct the only public event schema that a C0 Reader may consume."""

    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise ContractError("C0 factual ledger must contain the registered informative event")
    if any(not isinstance(item, Mapping) for item in value):
        raise ContractError("C0 factual ledger contains a non-object event")
    events = tuple(_event_from_model_dict(item) for item in value)
    event_ids = [event.event_id for event in events]
    if len(event_ids) != len(set(event_ids)):
        raise ContractError("C0 factual ledger contains duplicate event IDs")
    return events


def _c0_reader_prefix(events: Sequence[Any]) -> tuple[Any, ...]:
    informative = [index for index, event in enumerate(events) if event.informative]
    if not informative:
        raise ContractError("C0 Reader call lacks an informative factual event")
    first = events[informative[0]]
    if first.action != Action.INTERACT.value or first.agent_on_switch != Color.RED.value:
        raise ContractError("C0 Reader evidence is not the registered informative red probe")
    return tuple(events[: informative[0] + 1])


def _c0_predictor_input(value: Any, *, verified_rule: str) -> dict[str, Any]:
    """Parse and type-check the complete public-only C0 predictor input."""

    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as error:
            raise ContractError("C0 predictor serialized_input is not JSON") from error
    expected_fields = {
        "switch_color",
        "red_door_open",
        "blue_door_open",
        "action",
        "typed_rule",
    }
    if not isinstance(value, Mapping) or set(value) != expected_fields:
        raise ContractError("C0 predictor input differs from its public five-field schema")
    try:
        inputs = PredictorInput.from_values(**dict(value))
    except (TypeError, ValueError) as error:
        raise ContractError("C0 predictor input cannot be reconstructed") from error
    if inputs.action is not Action.INTERACT:
        raise ContractError("C0 predictor received an action other than INTERACT")
    if inputs.typed_rule.value != verified_rule:
        raise ContractError("C0 predictor input differs from the verified Reader belief")
    return dict(value)


def _validate_c0_reader_chain(call: Mapping[str, Any], events: Sequence[Any]) -> TypedRule:
    """Replay raw Reader output through the frozen parser, verifier, and belief."""

    reader_events = _c0_reader_prefix(events)
    if call.get("serialized_input") != reader_prompt(reader_events):
        raise ContractError("C0 Reader input differs from its factual event prefix")
    if str(call.get("belief_before", "")).upper() != TypedRule.UNKNOWN.value:
        raise ContractError("C0 Reader call did not begin from UNKNOWN")
    elapsed = call.get("elapsed_seconds")
    if (
        isinstance(elapsed, bool)
        or not isinstance(elapsed, (int, float))
        or not math.isfinite(float(elapsed))
        or elapsed < 0
    ):
        raise ContractError("C0 Reader elapsed time is invalid")
    outcome = call.get("outcome")
    raw = call.get("raw_output")
    if outcome == "TIMEOUT":
        registered_timeout = float(load_config()["reader_decoding"]["wall_clock_timeout_seconds"])
        if (
            float(elapsed) < registered_timeout * 0.99
            or raw is not None
            or call.get("parsed_proposal") is not None
            or call.get("verification") is not None
            or str(call.get("belief_after", "")).upper() != TypedRule.UNKNOWN.value
        ):
            raise ContractError("C0 Reader timeout retained a parsed or known belief")
        return TypedRule.UNKNOWN
    if not isinstance(raw, str):
        raise ContractError("C0 completed Reader call lacks its raw string output")
    try:
        proposal = parse_reader_output(raw)
    except ContractError:
        if (
            outcome != "FORMAT_ERROR"
            or call.get("parsed_proposal") is not None
            or call.get("verification") is not None
            or str(call.get("belief_after", "")).upper() != TypedRule.UNKNOWN.value
        ):
            raise ContractError("C0 Reader format failure was not retained exactly") from None
        return TypedRule.UNKNOWN
    if call.get("parsed_proposal") != proposal.to_dict():
        raise ContractError("C0 parsed Reader proposal differs from raw output")
    belief = RuleBelief()
    verification = belief.apply(proposal, reader_events)
    expected_verification = {
        "accepted": verification.accepted,
        "mapping": verification.mapping.value,
        "reason": verification.reason,
    }
    if call.get("verification") != expected_verification:
        raise ContractError("C0 Reader verification differs from factual recomputation")
    expected_outcome = (
        "REJECTED"
        if not verification.accepted
        else ("ACCEPTED_UNKNOWN" if belief.mapping is TypedRule.UNKNOWN else "ACCEPTED_KNOWN")
    )
    if (
        outcome != expected_outcome
        or str(call.get("belief_after", "")).upper() != belief.mapping.value
    ):
        raise ContractError("C0 Reader outcome or belief differs from verifier replay")
    return belief.mapping


def _c0_l1_and_l2_replay(
    row: Mapping[str, Any],
    *,
    root: Any,
    mapping: SwitchMapping,
    events: Sequence[Any],
) -> ParsedFrame:
    """Replay every factual L1 transition and reconstruct the public L2 start."""

    render_config = load_environment_config()["render"]
    parser = PublicRGBParser.registered()
    l1_spec = root.levels[0].spec
    state = initial_state(l1_spec)
    rgb = render_rgb(l1_spec, state, render_config)
    layout = parser.parse_initial(rgb).layout
    replayed_hashes = [hashlib.sha256(rgb).hexdigest()]
    rule = Rule(mapping)
    for event in events:
        before = ParsedFrame(layout, state)
        try:
            action = Action(event.action)
        except (TypeError, ValueError) as error:
            raise ContractError("C0 factual event contains an invalid action") from error
        state = step(l1_spec, state, action, rule)
        rgb = render_rgb(l1_spec, state, render_config)
        after = parser.parse(rgb, layout)
        expected = factual_event(
            event.event_id,
            action,
            before,
            after,
            "WIN" if state.terminated else "CONTINUE",
        )
        if event.to_model_dict() != expected.to_model_dict():
            raise ContractError("C0 factual event differs from environment replay")
        replayed_hashes.append(hashlib.sha256(rgb).hexdigest())
    if not state.terminated:
        raise ContractError("C0 factual L1 ledger does not reach the registered WIN")
    observed_hashes = row.get("l1_public_observation_hashes")
    if not isinstance(observed_hashes, Sequence) or isinstance(observed_hashes, (str, bytes)):
        raise ContractError("C0 L1 public observation hashes are malformed")
    if any(not _contains_scalar(observed_hashes, digest) for digest in replayed_hashes):
        raise ContractError("C0 L1 public observation hashes differ from replay")

    l2_spec = root.levels[1].spec
    l2_rgb = render_rgb(l2_spec, initial_state(l2_spec), render_config)
    l2_hash = hashlib.sha256(l2_rgb).hexdigest()
    if row.get("l2_initial_public_rgb_hash") != l2_hash:
        raise ContractError("C0 L2 initial public RGB hash differs from replay")
    return parser.parse_initial(l2_rgb)


def _c0_request_groups(
    requests: Sequence[Any],
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    qualification: list[Mapping[str, Any]] = []
    planner: list[Mapping[str, Any]] = []
    for request in requests:
        if (
            not isinstance(request, Mapping)
            or not {"call_site", "serialized_input", "prediction"} <= set(request)
            or not isinstance(request.get("call_site"), str)
            or not request["call_site"]
        ):
            raise ContractError("C0 predictor request contract changed")
        call_site = request["call_site"].lower()
        if "qualification" in call_site:
            qualification.append(request)
        elif "planner" in call_site:
            planner.append(request)
        else:
            raise ContractError("C0 predictor request has an unregistered call site")
    return qualification, planner


def _event_objects(value: Any) -> list[Mapping[str, Any]]:
    required = {
        "event_id",
        "action",
        "agent_on_switch",
        "observed_door_change",
        "status",
        "movement_changed",
    }
    found: list[Mapping[str, Any]] = []
    if isinstance(value, Mapping):
        if required <= set(value):
            found.append(value)
        for item in value.values():
            found.extend(_event_objects(item))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            found.extend(_event_objects(item))
    return found


def _c0_incident_is_explicitly_closed(value: Any) -> bool:
    """Accept implementation-specific incident rows only with an explicit closure marker."""

    if not isinstance(value, Mapping):
        return False
    if value.get("resolved") is True or value.get("closed") is True:
        return True
    for field in ("status", "resolution_status", "state"):
        status = value.get(field)
        if isinstance(status, str) and status.strip().upper() in {
            "CLOSED",
            "COMPLETE",
            "COMPLETED",
            "RESOLVED",
        }:
            return True
    return False


def _predictor_input_dict(inputs: PredictorInput) -> dict[str, Any]:
    return {
        "switch_color": inputs.switch_color.value,
        "red_door_open": inputs.red_door_open,
        "blue_door_open": inputs.blue_door_open,
        "action": inputs.action.value,
        "typed_rule": inputs.typed_rule.value,
    }


def _c0_qualification_input(frame: ParsedFrame, belief: TypedRule) -> PredictorInput:
    spec = frame.layout.spec
    route = movement_plan(spec, frame.state, spec.red_switch)
    if route is None:
        raise ContractError("C0 frozen qualification query cannot reach the red switch")
    query_state = frame.state
    public_rule = Rule(SwitchMapping.SAME_COLOR)
    for action in route:
        if action is Action.INTERACT:
            raise ContractError("C0 qualification route contains an imagined INTERACT")
        query_state = step(spec, query_state, action, public_rule)
    query_frame = ParsedFrame(frame.layout, query_state)
    return predictor_input_from_parsed_frame(
        query_frame,
        action=Action.INTERACT,
        typed_rule=belief,
    )


def _validate_c0_real_transition(
    transition: Any,
    *,
    frame: ParsedFrame,
    action: Action | None,
    mapping: SwitchMapping,
) -> None:
    if action is None:
        if transition not in (None, {}):
            raise ContractError("C0 NO_ACTION route contains a real transition")
        return
    if not isinstance(transition, Mapping):
        raise ContractError("C0 selected action lacks a real-transition object")
    render_config = load_environment_config()["render"]
    spec = frame.layout.spec
    before_rgb = render_rgb(spec, frame.state, render_config)
    after_state = step(spec, frame.state, action, Rule(mapping))
    after_rgb = render_rgb(spec, after_state, render_config)
    before_hash = hashlib.sha256(before_rgb).hexdigest()
    after_hash = hashlib.sha256(after_rgb).hexdigest()
    if (
        not _contains_scalar(transition, action.value)
        or not _contains_scalar(transition, before_hash)
        or not _contains_scalar(transition, after_hash)
    ):
        raise ContractError("C0 real transition differs from the selected public action")
    candidates = _event_objects(transition)
    if len(candidates) != 1:
        raise ContractError("C0 real transition must contain one factual public event")
    observed = _event_from_model_dict(candidates[0])
    after = frame if after_state == frame.state else ParsedFrame(frame.layout, after_state)
    expected = factual_event(
        observed.event_id,
        action,
        frame,
        after,
        "WIN" if after_state.terminated else "CONTINUE",
    )
    if observed.to_model_dict() != expected.to_model_dict():
        raise ContractError("C0 real-transition event differs from environment replay")


def _validate_c0_model_route(
    row: Mapping[str, Any],
    *,
    runtime: Mapping[str, Any],
    frame: ParsedFrame,
    mapping: SwitchMapping,
    model_seed: int,
    belief: TypedRule,
    requests: Sequence[Any],
) -> None:
    """Replay qualification, checkpoint responses, planner, fallback, and real action."""

    qualification, planner = _c0_request_groups(requests)
    if belief is TypedRule.UNKNOWN:
        if qualification or planner:
            raise ContractError("C0 UNKNOWN route called the conditioned predictor")
        expected_plan: list[str] | None = None
        decision_source = "UNKNOWN_FALLBACK"
        try:
            selected_action = choose_action(
                frame.layout.spec,
                frame.state,
                TypedRule.UNKNOWN,
                (),
            )
        except ContractError:
            selected_action = None
            decision_source = "NO_ACTION"
    else:
        checkpoint = runtime["conditioned_predictors"][str(model_seed)]
        loaded = load_checkpoint(checkpoint["path"], expected_sha256=checkpoint["sha256"])
        predictor = loaded.model.requires_grad_(False).eval()

        query_same = _c0_qualification_input(frame, TypedRule.SAME_COLOR)
        query_cross = _c0_qualification_input(frame, TypedRule.CROSS_COLOR)
        if exact_consequence(query_same) is exact_consequence(query_cross):
            raise ContractError("C0 frozen qualification query lacks exact rule headroom")
        query = query_same if belief is TypedRule.SAME_COLOR else query_cross
        serialized_query = _predictor_input_dict(query)
        if len(qualification) != 1:
            raise ContractError("C0 known route must contain one qualification request")
        observed_query = _c0_predictor_input(
            qualification[0]["serialized_input"], verified_rule=belief.value
        )
        if observed_query != serialized_query:
            raise ContractError("C0 qualification request differs from the frozen query")
        prediction = predictor.predict(query)
        if not isinstance(prediction, Consequence):
            raise ContractError("C0 qualification checkpoint returned an invalid DoorEffect")
        if (
            qualification[0].get("prediction") != prediction.value
            or row.get("qualification_prediction") != prediction.value
            or row.get("qualification_encoded_input")
            != encode_input(query, rule_conditioned=True).tolist()
            or not isinstance(row.get("qualification_predictor_input_id"), str)
            or not row["qualification_predictor_input_id"]
            or not isinstance(row.get("qualification_query_template_id"), str)
            or not row["qualification_query_template_id"]
        ):
            raise ContractError("C0 qualification trace differs from checkpoint replay")

        plan_result = predictor_backed_plan(frame, belief, predictor)
        expected_requests = [
            {
                "serialized_input": request.serialized_input,
                "prediction": request.prediction,
            }
            for request in plan_result.requests
        ]
        observed_requests: list[dict[str, Any]] = []
        for request in planner:
            serialized = _c0_predictor_input(
                request["serialized_input"], verified_rule=belief.value
            )
            if request.get("prediction") not in {item.value for item in Consequence}:
                raise ContractError("C0 planner checkpoint returned an invalid DoorEffect")
            observed_requests.append(
                {
                    "serialized_input": serialized,
                    "prediction": request.get("prediction"),
                }
            )
        if observed_requests != expected_requests:
            raise ContractError("C0 planner requests differ from checkpoint replay")
        if plan_result.plan is None:
            expected_plan = None
            decision_source = "PREDICTOR_NO_PLAN_FALLBACK"
            try:
                selected_action = choose_action(
                    frame.layout.spec,
                    frame.state,
                    TypedRule.UNKNOWN,
                    (),
                )
            except ContractError:
                selected_action = None
                decision_source = "NO_ACTION"
        else:
            expected_plan = [action.value for action in plan_result.plan]
            decision_source = "PREDICTOR_BACKED"
            selected_action = plan_result.plan[0] if plan_result.plan else None

    observed_plan = row.get("selected_plan")
    if expected_plan is None:
        if observed_plan not in (None, []):
            raise ContractError("C0 selected plan differs from predictor replay")
    elif observed_plan != expected_plan:
        raise ContractError("C0 selected plan differs from predictor replay")
    selected_value = None if selected_action is None else selected_action.value
    if (
        row.get("decision_source") != decision_source
        or row.get("selected_action") != selected_value
    ):
        raise ContractError("C0 decision source or selected action differs from replay")
    _validate_c0_real_transition(
        row.get("real_l2_transition"),
        frame=frame,
        action=selected_action,
        mapping=mapping,
    )


def _validate_c0_selftests(
    *,
    runtime: Mapping[str, Any],
    frame: ParsedFrame,
) -> None:
    """Re-execute registered self-tests without freezing an invented evidence schema."""

    # PASS/hash fields are validated by the caller; the executable checks are redone here.
    known_result = predictor_backed_plan(frame, TypedRule.SAME_COLOR, ExactNextControl())
    if known_result.plan is None or not known_result.requests:
        raise ContractError("registered C0 KNOWN sentinel no longer reaches predictor-backed plan")
    try:
        predictor_backed_plan(frame, TypedRule.UNKNOWN, ExactNextControl())
    except ContractError:
        pass
    else:
        raise ContractError("registered C0 UNKNOWN sentinel reached the conditioned predictor")
    fallback = choose_action(frame.layout.spec, frame.state, TypedRule.UNKNOWN, ())
    if not isinstance(fallback, Action):
        raise ContractError("registered C0 UNKNOWN sentinel lacks its public fallback")

    query = _c0_qualification_input(frame, TypedRule.SAME_COLOR)
    cross_query = _c0_qualification_input(frame, TypedRule.CROSS_COLOR)
    if exact_consequence(query) is exact_consequence(cross_query):
        raise ContractError("registered C0 qualification sentinel lacks exact rule headroom")
    for seed in ("0", "1", "2"):
        checkpoint = runtime["conditioned_predictors"][seed]
        before_sha256 = file_sha256(checkpoint["path"])
        loaded = load_checkpoint(checkpoint["path"], expected_sha256=checkpoint["sha256"])
        model = loaded.model.requires_grad_(False).eval()
        prediction = model.predict(query)
        trainable = getattr(model, "parameters", None)
        trainable_count = (
            sum(parameter.requires_grad for parameter in trainable()) if callable(trainable) else 0
        )
        if (
            not isinstance(prediction, Consequence)
            or before_sha256 != checkpoint["sha256"]
            or file_sha256(checkpoint["path"]) != checkpoint["sha256"]
            or getattr(model, "training", False) is not False
            or trainable_count != 0
        ):
            raise ContractError(f"C0 checkpoint self-test seed {seed} differs from replay")
        _apply_predicted_effect(frame.state, prediction)


def _validate_c0_bridge(
    runtime: Mapping[str, Any],
) -> tuple[str, dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Validate C0's canonical scientific payload and its six observed routes."""

    config = load_config()
    prior = config["prior_evidence"]
    protocol_id = str(prior["c0_protocol_id"])
    contract_sha256 = str(prior["c0_contract_sha256"])
    artifacts = runtime["artifacts"]
    c0_runtime = read_json(artifacts["c0_runtime_bindings"]["path"])
    c0_summary = read_json(artifacts["c0_summary"]["path"])
    c0_traces = read_jsonl(artifacts["c0_traces"]["path"])
    payload = c0_runtime.get("binding_payload")
    if not isinstance(payload, Mapping):
        raise ContractError("C0 runtime binding lacks its canonical binding_payload")
    if _contains_key(payload, "c0_binding_id"):
        raise ContractError("C0 binding_payload may not contain its own derived binding ID")
    c0_binding_id = _require_sha256(c0_runtime.get("c0_binding_id"), "C0 binding ID")
    if canonical_sha256(payload) != c0_binding_id:
        raise ContractError("C0 binding ID differs from canonical binding_payload")
    expected_payload_header = {
        "protocol_id": protocol_id,
        "c0_contract_sha256": contract_sha256,
        "binding_complete": True,
    }
    if any(payload.get(field) != expected for field, expected in expected_payload_header.items()):
        raise ContractError("C0 binding payload header changed")
    base_values = _key_values(payload, "base_model_identity")
    if not base_values or any(value != runtime["base_model_identity"] for value in base_values):
        raise ContractError("C0 binding payload base-model identity changed")
    prompt_values = [
        *_key_values(payload, "reader_prompt_sha256"),
        *_key_values(payload, "prompt_sha256"),
    ]
    if not prompt_values or any(value != ab_prompt_sha256() for value in prompt_values):
        raise ContractError("C0 binding payload Reader prompt identity changed")
    runner_hashes = [
        *_key_values(payload, "runner_sha256"),
        *_key_values(payload, "runner_source_sha256"),
    ]
    if not runner_hashes or any(_SHA256.fullmatch(str(value)) is None for value in runner_hashes):
        raise ContractError("C0 binding payload lacks a valid runner identity")

    expected_root = ab_registry("development")[0].root_id
    expected_materialized_root = ab_materialize_root(
        expected_root,
        transforms=("identity", "identity", "identity"),
    )
    root_values = _key_values(payload, "root_id")
    transform_values = [
        *_key_values(payload, "transforms"),
        *_key_values(payload, "d4_transforms"),
    ]
    if (
        not root_values
        or any(value != expected_root for value in root_values)
        or not transform_values
        or any(value != ["identity", "identity", "identity"] for value in transform_values)
    ):
        raise ContractError("C0 binding payload root selector changed")
    expected_row_ids = [
        f"c0_s{seed}_{mapping}" for seed in (0, 1, 2) for mapping in ("same_color", "cross_color")
    ]
    run_orders = [
        *_key_values(payload, "run_order"),
        *_key_values(payload, "row_identities"),
    ]
    if not any(
        value == expected_row_ids
        or (
            isinstance(value, Sequence)
            and not isinstance(value, (str, bytes))
            and [item.get("row_id") for item in value if isinstance(item, Mapping)]
            == expected_row_ids
        )
        for value in run_orders
    ):
        raise ContractError("C0 binding payload run order changed")

    adapters = {seed: value["tree_sha256"] for seed, value in runtime["reader_adapters"].items()}
    predictors = {
        seed: value["sha256"] for seed, value in runtime["conditioned_predictors"].items()
    }
    required_payload_hashes = [
        *adapters.values(),
        *predictors.values(),
        *(
            artifacts[role]["sha256"]
            for role in REQUIRED_ARTIFACT_ROLES
            - {"c0_runtime_bindings", "c0_traces", "c0_summary", "c0_server_return"}
        ),
    ]
    if any(not _contains_scalar(payload, digest) for digest in required_payload_hashes):
        raise ContractError("C0 binding payload lacks a reused model or upstream artifact hash")
    expected_rows: list[dict[str, Any]] = []
    for seed in (0, 1, 2):
        for mapping in ("same_color", "cross_color"):
            expected_rows.append(
                {
                    "row_id": f"c0_s{seed}_{mapping}",
                    "mapping_twin": mapping,
                    "model_seed": seed,
                    "reader_adapter_tree_sha256": adapters[str(seed)],
                    "conditioned_checkpoint_sha256": predictors[str(seed)],
                }
            )
    action_orders = [
        *_key_values(payload, "action_order"),
        *_key_values(payload, "action_enumeration_order"),
    ]
    if [action.value for action in ACTIONS] not in action_orders:
        raise ContractError("C0 binding payload action enumeration changed")
    expected_effect_adapter = {
        "NO_CHANGE": "IDENTITY",
        "OPEN_RED": "SET_RED_OPEN_TRUE",
        "OPEN_BLUE": "SET_BLUE_OPEN_TRUE",
    }
    if expected_effect_adapter not in _key_values(payload, "effect_adapter"):
        raise ContractError("C0 binding payload predictor-effect adapter changed")
    headroom_values = _key_values(payload, "exact_headroom")
    if not headroom_values or any(value is not True for value in headroom_values):
        raise ContractError("C0 binding payload lacks the frozen positive-headroom query")

    expected_summary = {
        "protocol_id": protocol_id,
        "c0_contract_sha256": contract_sha256,
        "c0_binding_id": c0_binding_id,
        "status": "C0_GO_TO_PROTOCOL_C_FREEZE",
        "registered_rows": 6,
        "observed_rows": 6,
        "performance_gate_applied": False,
        "confidence_interval_computed": False,
    }
    if any(c0_summary.get(field) != expected for field, expected in expected_summary.items()):
        raise ContractError("C0 summary identity, denominator, or GO status changed")
    checks = c0_summary.get("checks")
    if not isinstance(checks, Mapping) or not C0_REQUIRED_CHECKS <= set(checks):
        raise ContractError("C0 summary structural check set changed")
    if any(
        not isinstance(checks[name], Mapping) or checks[name].get("status") != "PASS"
        for name in C0_REQUIRED_CHECKS
    ):
        raise ContractError("C0 summary contains a failed structural check")
    routing = c0_summary.get("routing_selftests")
    if not isinstance(routing, Mapping) or not {
        "KNOWN_SENTINEL",
        "UNKNOWN_SENTINEL",
    } <= set(routing):
        raise ContractError("C0 routing self-test set changed")
    if any(
        not isinstance(routing[name], Mapping) or routing[name].get("status") != "PASS"
        for name in ("KNOWN_SENTINEL", "UNKNOWN_SENTINEL")
    ):
        raise ContractError("C0 routing self-test failed")
    checkpoint_tests = c0_summary.get("conditioned_checkpoint_adapter_selftest")
    if not isinstance(checkpoint_tests, Mapping) or set(checkpoint_tests) != {"0", "1", "2"}:
        raise ContractError("C0 conditioned-checkpoint self-test set changed")
    for seed, expected_hash in predictors.items():
        value = checkpoint_tests[seed]
        if (
            not isinstance(value, Mapping)
            or value.get("status") != "PASS"
            or value.get("checkpoint_sha256") != expected_hash
        ):
            raise ContractError(f"C0 conditioned-checkpoint self-test failed for seed {seed}")
    l2_spec = expected_materialized_root.levels[1].spec
    l2_rgb = render_rgb(
        l2_spec,
        initial_state(l2_spec),
        load_environment_config()["render"],
    )
    _validate_c0_selftests(
        runtime=runtime,
        frame=PublicRGBParser.registered().parse_initial(l2_rgb),
    )
    if not _contains_scalar(
        c0_summary, artifacts["c0_runtime_bindings"]["sha256"]
    ) or not _contains_scalar(c0_summary, artifacts["c0_traces"]["sha256"]):
        raise ContractError("C0 summary does not directly bind its runtime and trace files")
    if c0_summary.get("unresolved_incidents") != []:
        raise ContractError("C0 GO summary must explicitly close all infrastructure incidents")
    c0_server_return = read_text(artifacts["c0_server_return"]["path"])
    if (
        c0_binding_id not in c0_server_return
        or "C0_GO_TO_PROTOCOL_C_FREEZE" not in c0_server_return
    ):
        raise ContractError("C0 server return does not carry the common binding ID and GO status")

    if len(c0_traces) != 6:
        raise ContractError("C0 GO trace denominator changed")
    observed_predictor_branches = 0
    reader_call_fields = {
        "point",
        "serialized_input",
        "raw_output",
        "parsed_proposal",
        "verification",
        "belief_before",
        "belief_after",
        "elapsed_seconds",
        "outcome",
    }
    allowed_reader_outcomes = {
        "ACCEPTED_KNOWN",
        "ACCEPTED_UNKNOWN",
        "REJECTED",
        "FORMAT_ERROR",
        "TIMEOUT",
    }
    for row, expected in zip(c0_traces, expected_rows, strict=True):
        if not C0_TRACE_FIELDS <= set(row):
            raise ContractError("C0 trace lacks a required scientific field")
        normalized_mapping = _normalized_mapping(row.get("mapping_twin"))
        if (
            row.get("protocol_id") != protocol_id
            or row.get("c0_binding_id") != c0_binding_id
            or row.get("row_id") != expected["row_id"]
            or row.get("root_id") != expected_root
            or row.get("split") != "development"
            or row.get("transforms") != ["identity", "identity", "identity"]
            or normalized_mapping != expected["mapping_twin"]
            or _require_plain_int(row.get("model_seed"), "C0 trace model_seed")
            != expected["model_seed"]
        ):
            raise ContractError("C0 trace identity or frozen order changed")
        reader_identity = row.get("reader_adapter_identity")
        predictor_identity = row.get("conditioned_checkpoint_identity")
        reader_paths = _identity_paths(reader_identity)
        predictor_paths = _identity_paths(predictor_identity)
        expected_reader_path = runtime["reader_adapters"][str(expected["model_seed"])]["path"]
        expected_predictor_path = runtime["conditioned_predictors"][str(expected["model_seed"])][
            "path"
        ]
        if (
            _identity_sha256s(reader_identity) != {expected["reader_adapter_tree_sha256"]}
            or _identity_sha256s(predictor_identity) != {expected["conditioned_checkpoint_sha256"]}
            or (reader_paths and reader_paths != {str(Path(expected_reader_path).resolve())})
            or (
                predictor_paths
                and predictor_paths != {str(Path(expected_predictor_path).resolve())}
            )
        ):
            raise ContractError("C0 trace uses the wrong paired Reader or predictor")
        calls = row.get("reader_calls")
        if (
            not isinstance(calls, Sequence)
            or isinstance(calls, (str, bytes))
            or len(calls) != 1
            or not isinstance(calls[0], Mapping)
            or not reader_call_fields <= set(calls[0])
            or calls[0].get("outcome") not in allowed_reader_outcomes
        ):
            raise ContractError("C0 trace Reader-call contract changed")
        factual_events = _c0_factual_events(row.get("factual_events"))
        belief = _validate_c0_reader_chain(calls[0], factual_events)
        l2_frame = _c0_l1_and_l2_replay(
            row,
            root=expected_materialized_root,
            mapping=SwitchMapping(normalized_mapping),
            events=factual_events,
        )
        planner_requests = _require_plain_int(
            row.get("planner_predictor_request_count"),
            "C0 planner predictor request count",
        )
        qualification_requests = _require_plain_int(
            row.get("qualification_predictor_request_count"),
            "C0 qualification predictor request count",
        )
        if planner_requests < 0 or qualification_requests < 0:
            raise ContractError("C0 predictor request count cannot be negative")
        requests = row.get("predictor_requests")
        if (
            not isinstance(requests, Sequence)
            or isinstance(requests, (str, bytes))
            or len(requests) != planner_requests + qualification_requests
        ):
            raise ContractError("C0 trace predictor requests do not match instrumentation")
        verified = str(row.get("verified_typed_rule", "")).strip().lower()
        if verified not in {"same_color", "cross_color", "unknown"}:
            raise ContractError("C0 trace has an invalid verified typed rule")
        if verified != belief.value.lower():
            raise ContractError("C0 verified typed rule differs from Reader replay")
        if (verified == "unknown" and planner_requests != 0) or (
            verified != "unknown" and planner_requests == 0
        ):
            raise ContractError("C0 trace bypasses its registered known/UNKNOWN route")
        if (verified == "unknown" and qualification_requests != 0) or (
            verified != "unknown" and qualification_requests != 1
        ):
            raise ContractError("C0 trace changed the registered qualification route")
        grouped_qualification, grouped_planner = _c0_request_groups(requests)
        if (
            len(grouped_qualification) != qualification_requests
            or len(grouped_planner) != planner_requests
        ):
            raise ContractError("C0 predictor call-site counts differ from raw requests")
        if verified == "unknown" and any(
            row.get(field) is not None
            for field in (
                "qualification_predictor_input_id",
                "qualification_encoded_input",
                "qualification_prediction",
            )
        ):
            raise ContractError("C0 UNKNOWN route contains a qualification prediction")
        _validate_c0_model_route(
            row,
            runtime=runtime,
            frame=l2_frame,
            mapping=SwitchMapping(normalized_mapping),
            model_seed=expected["model_seed"],
            belief=belief,
            requests=requests,
        )
        observed_predictor_branches += int(planner_requests > 0)
        infrastructure_incidents = row.get("infrastructure_incidents")
        if (
            row.get("prediction_written_to_fact") is not False
            or row.get("private_fields_seen_by_reader") != []
            or row.get("private_fields_seen_by_predictor") != []
            or row.get("trace_status") not in {"COMPLETE", "MODEL_FAILURE_RETAINED"}
            or not isinstance(row.get("model_outcome"), Mapping)
            or not isinstance(infrastructure_incidents, Sequence)
            or isinstance(infrastructure_incidents, (str, bytes))
        ):
            raise ContractError("C0 trace firewall, outcome, or completion contract failed")
        if any(
            not _c0_incident_is_explicitly_closed(incident) for incident in infrastructure_incidents
        ):
            raise ContractError("C0 trace contains an infrastructure incident without closure")
    if c0_summary.get("rows_reaching_predictor_backed_branch") != observed_predictor_branches:
        raise ContractError("C0 summary predictor-backed count differs from raw traces")
    return c0_binding_id, c0_runtime, c0_summary, c0_traces


def _validate_upstream(runtime: Mapping[str, Any]) -> dict[str, Any]:
    artifacts = runtime["artifacts"]
    c0_binding_id, _c0_runtime, _c0_summary, _c0_traces = _validate_c0_bridge(runtime)

    a_freeze = read_json(artifacts["a_freeze_manifest"]["path"])
    a_bindings = a_freeze.get("bindings")
    if a_freeze.get("schema") != "switchdoor-ab-confirmation-freeze-v1" or not isinstance(
        a_bindings, Mapping
    ):
        raise ContractError("Experiment A freeze manifest is invalid")
    if a_freeze.get("freeze_id") != canonical_sha256(a_bindings):
        raise ContractError("Experiment A freeze ID differs from its bindings")
    if a_bindings.get("scientific_config_sha256") != ab_config_sha256():
        raise ContractError("Experiment A config identity differs from installed frozen code")
    current_ab_implementation = ab_implementation_sha256()
    if a_bindings.get("scientific_implementation_sha256") != current_ab_implementation:
        raise ContractError("Experiment A implementation identity differs from installed code")
    if a_bindings.get("base_model_identity") != runtime["base_model_identity"]:
        raise ContractError("Protocol C base-model identity differs from Experiment A freeze")
    current_prompt_sha256 = ab_prompt_sha256()
    if a_bindings.get("prompt_sha256") != current_prompt_sha256:
        raise ContractError("Experiment A freeze prompt identity differs from Protocol C")
    if a_bindings.get("training_manifest_sha256") != artifacts["a_training_manifest"]["sha256"]:
        raise ContractError("Experiment A training manifest differs from its freeze")
    a_training = read_json(artifacts["a_training_manifest"]["path"])
    if a_training.get("base_model_identity") != runtime["base_model_identity"]:
        raise ContractError("Experiment A training/base-model identity differs")
    if a_training.get("prompt_sha256") != current_prompt_sha256:
        raise ContractError("Experiment A training prompt identity differs from Protocol C")
    expected_adapter_hashes = a_bindings.get("adapter_tree_sha256_by_seed")
    if not isinstance(expected_adapter_hashes, Mapping):
        raise ContractError("Experiment A freeze lacks adapter tree hashes")
    for seed, adapter in runtime["reader_adapters"].items():
        if expected_adapter_hashes.get(seed) != adapter["tree_sha256"]:
            raise ContractError(f"Reader adapter seed {seed} differs from Experiment A freeze")
    if a_training.get("adapter_tree_sha256_by_seed") != expected_adapter_hashes:
        raise ContractError("Experiment A training manifest adapter identities differ")

    a_receipt = read_json(artifacts["a_confirmation_receipt"]["path"])
    expected_a_receipt = {
        "schema": "switchdoor-ab-confirmation-receipt-v1",
        "status": "CONFIRMATION_COMPLETE",
        "freeze_id": a_freeze["freeze_id"],
        "rows_count": a_bindings.get("registered_confirmation_rows"),
        "rows_sha256": artifacts["a_rows"]["sha256"],
        "assays_sha256": artifacts["a_assays"]["sha256"],
    }
    for field, expected in expected_a_receipt.items():
        if a_receipt.get(field) != expected:
            raise ContractError(f"Experiment A confirmation receipt mismatch: {field}")
    expected_a_run_id = canonical_sha256(
        {
            "freeze_id": a_freeze["freeze_id"],
            "rows_sha256": artifacts["a_rows"]["sha256"],
            "assays_sha256": artifacts["a_assays"]["sha256"],
        }
    )
    if a_receipt.get("confirmation_run_id") != expected_a_run_id:
        raise ContractError("Experiment A confirmation run identity differs")
    a_score = read_json(artifacts["a_score"]["path"])
    expected_a_score = {
        "status": "EXPERIMENT_A_SCORED",
        "split": "confirmation",
        "input_sha256": artifacts["a_rows"]["sha256"],
        "assays_sha256": artifacts["a_assays"]["sha256"],
        "confirmation_run_id": expected_a_run_id,
    }
    for field, expected in expected_a_score.items():
        if a_score.get(field) != expected:
            raise ContractError(f"Experiment A score mismatch: {field}")
    if a_score.get("primary_claim_supported_under_preregistered_rule") is not True:
        raise ContractError("Experiment A did not support the registered prerequisite claim")

    b_manifest = read_json(artifacts["b_manifest"]["path"])
    if b_manifest.get("status") != "EXPERIMENT_B_FINITE_TABLE_COMPLETE":
        raise ContractError("Experiment B manifest is not complete")
    if (
        b_manifest.get("finite_semantic_cells") != 120
        or b_manifest.get("capacity_matched") is not True
        or b_manifest.get("primary_claim_supported_under_preregistered_rule") is not True
    ):
        raise ContractError("Experiment B did not satisfy its registered prerequisite")
    if b_manifest.get("scientific_config_sha256") != a_bindings.get(
        "scientific_config_sha256"
    ) or b_manifest.get("scientific_implementation_sha256") != a_bindings.get(
        "scientific_implementation_sha256"
    ):
        raise ContractError("Experiment A/B source identities differ")
    if b_manifest.get("raw_prediction_rows_count") != 840:
        raise ContractError("Experiment B 840-row census did not close")
    if b_manifest.get("raw_prediction_rows_sha256") != artifacts["b_raw_predictions"]["sha256"]:
        raise ContractError("Experiment B raw prediction hash differs from its manifest")
    b_semantic_space_sha256 = _require_sha256(
        b_manifest.get("semantic_space_sha256"),
        "Experiment B semantic-space identity",
    )
    b_seeds = b_manifest.get("seeds")
    if not isinstance(b_seeds, Mapping) or set(b_seeds) != {"0", "1", "2"}:
        raise ContractError("Experiment B seed coverage changed")
    for seed, checkpoint in runtime["conditioned_predictors"].items():
        row = b_seeds[seed]
        if not isinstance(row, Mapping) or not isinstance(row.get("rule_conditioned"), Mapping):
            raise ContractError(f"Experiment B seed {seed} conditioned record is missing")
        if row["rule_conditioned"].get("checkpoint_sha256") != checkpoint["sha256"]:
            raise ContractError(f"conditioned predictor seed {seed} differs from B manifest")
        if row["rule_conditioned"].get("complete_table_exact") != 1.0:
            raise ContractError(f"conditioned predictor seed {seed} did not fit all 120 cells")

    b_predictions = read_jsonl(artifacts["b_raw_predictions"]["path"])
    prediction_identities = {
        (row.get("arm"), row.get("model_seed"), row.get("cell_id")) for row in b_predictions
    }
    if len(b_predictions) != 840 or len(prediction_identities) != 840:
        raise ContractError("Experiment B raw finite-table identities are incomplete")
    for seed in (0, 1, 2):
        conditioned_rows = [
            row
            for row in b_predictions
            if row.get("arm") == "rule_conditioned" and row.get("model_seed") == seed
        ]
        if (
            len(conditioned_rows) != 120
            or any(row.get("correct") is not True for row in conditioned_rows)
            or {row.get("checkpoint_sha256") for row in conditioned_rows}
            != {runtime["conditioned_predictors"][str(seed)]["sha256"]}
        ):
            raise ContractError(f"Experiment B conditioned raw census failed for seed {seed}")

    return {
        "c0_binding_id": c0_binding_id,
        "ab_scientific_config_sha256": a_bindings["scientific_config_sha256"],
        "ab_scientific_implementation_sha256": current_ab_implementation,
        "a_freeze_id": a_freeze["freeze_id"],
        "b_semantic_space_sha256": b_semantic_space_sha256,
    }


def root_manifest_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for root in build_protocol_c_registry():
        rows.append(
            {
                "protocol_id": load_config()["protocol_id"],
                "candidate_position": candidate_position(root),
                "root_id": root.root_id,
                "split": root.split,
                "transforms": list(protocol_c_transforms(root)),
                "level_canonical_rows_sha256": [
                    canonical_sha256(list(level.rows)) for level in root.levels
                ],
                "model_free_qualified": True,
            }
        )
    return rows


def freeze_protocol_c(runtime_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Resolve all scientific identities and write an immutable pre-call freeze."""

    output = Path(output_dir)
    freeze_path = output / "protocol_c_freeze.json"
    manifest_path = output / "protocol_c_root_manifest.jsonl"
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ContractError("Protocol C freeze output must be a new or empty directory")
    runtime = validate_runtime_config(runtime_path)
    lease_path = Path(runtime["confirmation_lease_path"])
    phase_journal_dir = lease_path.with_suffix(".phases")
    output_resolved = output.resolve(strict=False)
    phase_resolved = phase_journal_dir.resolve(strict=False)
    if (
        output_resolved == lease_path.parent
        or output_resolved in lease_path.parents
        or phase_journal_dir.is_symlink()
        or output_resolved == phase_resolved
        or output_resolved in phase_resolved.parents
        or phase_resolved in output_resolved.parents
    ):
        raise ContractError("confirmation lease must live outside the copyable run-output tree")
    output.mkdir(parents=True, exist_ok=True)
    upstream = _validate_upstream(runtime)
    topology_audit = audit_protocol_c_topology()
    manifest_rows = root_manifest_rows()
    write_jsonl(manifest_path, manifest_rows)
    artifact_hashes = {role: entry["sha256"] for role, entry in runtime["artifacts"].items()}
    bindings = {
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "scientific_implementation_sha256": protocol_c_implementation_sha256(),
        "upstream": upstream,
        "upstream_artifact_sha256_by_role": artifact_hashes,
        "reader_adapter_tree_sha256_by_seed": {
            seed: entry["tree_sha256"] for seed, entry in runtime["reader_adapters"].items()
        },
        "conditioned_predictor_sha256_by_seed": {
            seed: entry["sha256"] for seed, entry in runtime["conditioned_predictors"].items()
        },
        "base_model_identity": runtime["base_model_identity"],
        "base_model_verification": runtime["base_model_verification"],
        "reader_prompt_sha256": ab_prompt_sha256(),
        "confirmation_lease_path": runtime["confirmation_lease_path"],
        "phase_journal_dir": str(phase_journal_dir),
        "root_manifest_sha256": file_sha256(manifest_path),
        "root_manifest_rows": len(manifest_rows),
        "topology_audit_sha256": canonical_sha256(topology_audit),
        "run_schedule_sha256": run_schedule_sha256(),
        "registered_acquisition_receipts": 384,
        "registered_trajectory_rows": 768,
        "registered_l2_l3_level_rows": 1536,
        "confirmation_runs": 1,
    }
    c_binding_id = canonical_sha256(bindings)
    freeze = {
        "schema": FREEZE_SCHEMA,
        "status": "PROTOCOL_C_FROZEN_NOT_YET_CONSUMED",
        "c_binding_id": c_binding_id,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "bindings": bindings,
        "runtime": {
            "runtime_config_path": str(Path(runtime_path).resolve()),
            "runtime_config_sha256": file_sha256(runtime_path),
            "base_model_path": runtime["base_model_path"],
            "base_model_verification": runtime["base_model_verification"],
            "reader_prompt_sha256": ab_prompt_sha256(),
            "confirmation_lease_path": runtime["confirmation_lease_path"],
            "phase_journal_dir": str(phase_journal_dir),
            "reader_adapters": runtime["reader_adapters"],
            "conditioned_predictors": runtime["conditioned_predictors"],
            "artifact_paths": {role: entry["path"] for role, entry in runtime["artifacts"].items()},
            "environment": runtime.get("environment", {}),
        },
    }
    write_json(freeze_path, freeze)
    return freeze


def validate_freeze(path: str | Path) -> dict[str, Any]:
    freeze = read_json(path)
    if freeze.get("schema") != FREEZE_SCHEMA:
        raise ContractError("Protocol C freeze schema changed")
    if freeze.get("status") != "PROTOCOL_C_FROZEN_NOT_YET_CONSUMED":
        raise ContractError("Protocol C freeze is not eligible for confirmation")
    bindings = freeze.get("bindings")
    runtime = freeze.get("runtime")
    if not isinstance(bindings, Mapping) or not isinstance(runtime, Mapping):
        raise ContractError("Protocol C freeze lacks bindings or runtime provenance")
    if freeze.get("c_binding_id") != canonical_sha256(bindings):
        raise ContractError("Protocol C binding ID differs from its bindings")
    current = {
        "scientific_config_sha256": scientific_config_sha256(),
        "scientific_implementation_sha256": protocol_c_implementation_sha256(),
        "run_schedule_sha256": run_schedule_sha256(),
        "reader_prompt_sha256": ab_prompt_sha256(),
    }
    for field, expected in current.items():
        if bindings.get(field) != expected:
            raise ContractError(f"Protocol C freeze binding changed: {field}")
    upstream = bindings.get("upstream")
    if not isinstance(upstream, Mapping):
        raise ContractError("Protocol C freeze lacks A/B source identities")
    if upstream.get("ab_scientific_config_sha256") != ab_config_sha256():
        raise ContractError("A/B scientific config changed after Protocol C freeze")
    if upstream.get("ab_scientific_implementation_sha256") != (ab_implementation_sha256()):
        raise ContractError("A/B scientific implementation changed after Protocol C freeze")
    if bindings.get("topology_audit_sha256") != canonical_sha256(audit_protocol_c_topology()):
        raise ContractError("Protocol C topology audit changed after freeze")
    if not isinstance(runtime.get("runtime_config_sha256"), str):
        raise ContractError("Protocol C freeze lacks its runtime configuration receipt")
    base_identity = bindings.get("base_model_identity")
    base_source = runtime.get("base_model_path")
    if not isinstance(base_identity, str) or not isinstance(base_source, str):
        raise ContractError("Protocol C freeze lacks a verifiable base-model binding")
    base_spec = parse_base_model_identity(base_identity, base_source)
    if (
        runtime.get("base_model_verification") != base_spec
        or bindings.get("base_model_verification") != base_spec
    ):
        raise ContractError("Protocol C base-model verification binding changed")
    if runtime.get("reader_prompt_sha256") != bindings.get("reader_prompt_sha256"):
        raise ContractError("Protocol C runtime prompt identity differs from its binding")
    if (
        base_spec["mode"] == "local_tree_sha256"
        and tree_sha256(base_source) != base_spec["tree_sha256"]
    ):
        raise ContractError("Protocol C local base-model tree changed after freeze")
    lease_path = runtime.get("confirmation_lease_path")
    expected_phase_dir = (
        str(Path(lease_path).with_suffix(".phases")) if isinstance(lease_path, str) else None
    )
    phase_path = Path(expected_phase_dir) if expected_phase_dir is not None else None
    output_resolved = Path(path).resolve().parent
    phase_resolved = phase_path.resolve(strict=False) if phase_path is not None else None
    if (
        not isinstance(lease_path, str)
        or bindings.get("confirmation_lease_path") != lease_path
        or runtime.get("phase_journal_dir") != expected_phase_dir
        or bindings.get("phase_journal_dir") != expected_phase_dir
        or Path(path).resolve().parent in Path(lease_path).resolve().parents
        or Path(lease_path).is_symlink()
        or phase_path is None
        or phase_path.is_symlink()
        or phase_resolved == output_resolved
        or output_resolved in phase_resolved.parents
        or phase_resolved in output_resolved.parents
    ):
        raise ContractError("Protocol C confirmation lease binding changed or is copyable")
    artifact_paths = runtime.get("artifact_paths")
    artifact_hashes = bindings.get("upstream_artifact_sha256_by_role")
    if not isinstance(artifact_paths, Mapping) or not isinstance(artifact_hashes, Mapping):
        raise ContractError("Protocol C freeze lacks upstream artifact bindings")
    if set(artifact_paths) != REQUIRED_ARTIFACT_ROLES or set(artifact_hashes) != (
        REQUIRED_ARTIFACT_ROLES
    ):
        raise ContractError("Protocol C frozen artifact roles changed")
    for role in REQUIRED_ARTIFACT_ROLES:
        if file_sha256(str(artifact_paths[role])) != artifact_hashes[role]:
            raise ContractError(f"Protocol C upstream artifact changed after freeze: {role}")
    adapters = runtime.get("reader_adapters")
    predictors = runtime.get("conditioned_predictors")
    if not isinstance(adapters, Mapping) or not isinstance(predictors, Mapping):
        raise ContractError("Protocol C freeze lacks model paths")
    for seed in ("0", "1", "2"):
        adapter = adapters.get(seed)
        predictor = predictors.get(seed)
        if not isinstance(adapter, Mapping) or not isinstance(predictor, Mapping):
            raise ContractError(f"Protocol C freeze lacks model seed {seed}")
        if (
            tree_sha256(str(adapter.get("path")))
            != bindings["reader_adapter_tree_sha256_by_seed"][seed]
        ):
            raise ContractError(f"Reader adapter seed {seed} changed after freeze")
        if (
            file_sha256(str(predictor.get("path")))
            != bindings["conditioned_predictor_sha256_by_seed"][seed]
        ):
            raise ContractError(f"conditioned predictor seed {seed} changed after freeze")
    manifest_path = Path(path).resolve().parent / "protocol_c_root_manifest.jsonl"
    manifest_rows = read_jsonl(manifest_path)
    if (
        file_sha256(manifest_path) != bindings.get("root_manifest_sha256")
        or len(manifest_rows) != bindings.get("root_manifest_rows")
        or manifest_rows != root_manifest_rows()
    ):
        raise ContractError("Protocol C root manifest changed after freeze")
    return freeze


__all__ = [
    "FREEZE_SCHEMA",
    "RUNTIME_SCHEMA",
    "file_sha256",
    "freeze_protocol_c",
    "parse_base_model_identity",
    "protocol_c_implementation_sha256",
    "read_json",
    "read_jsonl",
    "root_manifest_rows",
    "tree_sha256",
    "validate_freeze",
    "validate_runtime_config",
    "write_json",
    "write_jsonl",
]
