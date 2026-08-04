"""Construct the post-inference rule-use panel from frozen candidate outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from visual_rule_baseline.core import (
    Color,
    DoorResponse,
    RuleConfig,
    SwitchMapping,
    rule_from_mapping,
)
from visual_rule_baseline.scoring import try_parse_rule

from .common import ContractError, index_unique, read_jsonl, sha256_value, write_jsonl
from .config import load_config
from .data import expected_after, rule_use_probe_states
from .inference import MODEL_IDENTITY_FIELDS


def _flip_mapping(rule: RuleConfig) -> RuleConfig:
    return RuleConfig.from_public_mapping(
        {
            "switch_mapping": (
                SwitchMapping.CROSS_COLOR.value
                if rule.switch_mapping is SwitchMapping.SAME_COLOR
                else SwitchMapping.SAME_COLOR.value
            ),
            "door_response": rule.door_response.value,
        }
    )


def _flip_response(rule: RuleConfig) -> RuleConfig:
    return RuleConfig.from_public_mapping(
        {
            "switch_mapping": rule.switch_mapping.value,
            "door_response": (
                DoorResponse.TOGGLE.value
                if rule.door_response is DoorResponse.OPEN_ONLY
                else DoorResponse.OPEN_ONLY.value
            ),
        }
    )


def build_rule_use_panel(
    *,
    source_labels_path: str | Path,
    main_candidate_responses_path: str | Path,
    public_output_path: str | Path,
    private_output_path: str | Path,
) -> dict[str, Any]:
    """Cross 16 roots with two probes and five rule contexts."""

    config = load_config()
    labels = read_jsonl(source_labels_path)
    responses = read_jsonl(main_candidate_responses_path)
    response_by_episode = index_unique(responses, "episode_id", label="main response")
    identities = {
        tuple(response.get(field) for field in MODEL_IDENTITY_FIELDS)
        for response in responses
    }
    if len(identities) != 1:
        raise ContractError("main candidate responses mix model identities")
    only_identity = next(iter(identities))
    if any(not isinstance(value, str) or not value for value in only_identity):
        raise ContractError("main candidate response identity is incomplete")
    expected_episodes = {str(row["episode_id"]) for row in labels}
    if not expected_episodes.issubset(response_by_episode):
        raise ContractError(
            "main candidate responses do not cover every registered rule-use source"
        )
    source_response_set_sha256 = sha256_value(
        [response_by_episode[key] for key in sorted(expected_episodes)]
    )
    public_rows: list[dict[str, Any]] = []
    private_rows: list[dict[str, Any]] = []
    roots = sorted({str(row["root_family_id"]) for row in labels})
    root_switch = {
        root: (Color.RED if index % 2 == 0 else Color.BLUE)
        for index, root in enumerate(roots)
    }
    for label in labels:
        episode_id = str(label["episode_id"])
        response = response_by_episode[episode_id]
        if response.get("condition_role") != "candidate_model":
            raise ContractError("rule-use source prediction is not candidate_model")
        if response.get("input_sha256") != label.get("input_sha256"):
            raise ContractError("rule-use source prediction input identity differs")
        true_rule = rule_from_mapping(label["target"])
        parsed = try_parse_rule(response.get("answer_text", response.get("raw_text")))
        predicted = rule_from_mapping(parsed.rule) if parsed.rule is not None else None
        rules: dict[str, RuleConfig | None] = {
            "oracle_rule": true_rule,
            "predicted_rule": predicted,
            "flip_mapping_rule": _flip_mapping(true_rule),
            "flip_response_rule": _flip_response(true_rule),
            "no_rule": None,
        }
        model_identity = {field: response.get(field) for field in MODEL_IDENTITY_FIELDS}
        for probe_index, state in enumerate(
            rule_use_probe_states(
                label, switch_color=root_switch[str(label["root_family_id"])]
            )
        ):
            expected_true = expected_after(label, state, true_rule)
            for context in config["rule_use"]["contexts"]:
                supplied = rules[context]
                supplied_dict = supplied.public_dict() if supplied is not None else None
                request_id = f"rule_use:{episode_id}:p{probe_index}:{context}"
                visible = {
                    "world_spec": label["world_spec"],
                    "state": state.to_dict(),
                    "action": "INTERACT",
                    "rule": supplied_dict,
                }
                input_sha = sha256_value({"panel": "rule_use", "input": visible})
                public_rows.append(
                    {
                        "schema_version": "rgb-model-confirmation-request-v1",
                        "request_id": request_id,
                        "episode_id": request_id,
                        "source_episode_id": episode_id,
                        "panel": "rule_use",
                        "context": context,
                        "probe_index": probe_index,
                        "input_sha256": input_sha,
                        "input": visible,
                    }
                )
                private_rows.append(
                    {
                        "schema_version": "rgb-model-confirmation-rule-use-label-v1",
                        "request_id": request_id,
                        "source_episode_id": episode_id,
                        "scenario_group_id": label["scenario_group_id"],
                        "root_family_id": label["root_family_id"],
                        "context": context,
                        "probe_index": probe_index,
                        "input_sha256": input_sha,
                        "expected_image_count": 0,
                        "source_main_response_set_sha256": source_response_set_sha256,
                        "source_main_response_sha256": sha256_value(response),
                        "main_prediction_valid": parsed.valid,
                        "expected_under_true_rule": expected_true,
                        "expected_under_supplied_rule": (
                            expected_after(label, state, supplied)
                            if supplied is not None
                            else None
                        ),
                        "expected_model_identity": model_identity,
                    }
                )
    expected = (
        len(labels)
        * int(config["data"]["rule_use_probes_per_episode"])
        * len(config["rule_use"]["contexts"])
    )
    if len(public_rows) != expected or len(private_rows) != expected:
        raise ContractError(
            f"rule-use denominator is {expected}, observed {len(public_rows)}"
        )
    formal_roots = int(config["data"]["rule_use_roots"])
    observed_roots = len({row["root_family_id"] for row in private_rows})
    if observed_roots == formal_roots and expected != int(
        config["panels"]["rule_use"]["requests"]
    ):
        raise ContractError("formal rule-use denominator differs from config")
    write_jsonl(public_output_path, public_rows)
    write_jsonl(private_output_path, private_rows)
    return {
        "requests": len(public_rows),
        "roots": observed_roots,
        "invalid_source_predictions": len(
            {
                row["source_episode_id"]
                for row in private_rows
                if row["main_prediction_valid"] is not True
            }
        ),
        "source_main_response_set_sha256": source_response_set_sha256,
    }


def audit_rule_use_panel(
    *,
    source_labels_path: str | Path,
    main_candidate_responses_path: str | Path,
    public_path: str | Path,
    private_path: str | Path,
    formal: bool,
) -> dict[str, Any]:
    """Rebuild every probe/context from source labels and current main outputs."""

    config = load_config()
    sources = read_jsonl(source_labels_path)
    responses = read_jsonl(main_candidate_responses_path)
    public_rows = read_jsonl(public_path)
    private_rows = read_jsonl(private_path)
    response_by_episode = index_unique(responses, "episode_id", label="main response")
    source_by_episode = index_unique(sources, "episode_id", label="rule-use source")
    if not set(source_by_episode).issubset(response_by_episode):
        raise ContractError("current main responses do not cover rule-use sources")
    source_set_hash = sha256_value(
        [response_by_episode[key] for key in sorted(source_by_episode)]
    )
    public_by_id = index_unique(public_rows, "request_id", label="rule-use public")
    private_by_id = index_unique(private_rows, "request_id", label="rule-use private")
    if set(public_by_id) != set(private_by_id):
        raise ContractError("rule-use public/private denominators differ")
    roots = sorted({str(row["root_family_id"]) for row in sources})
    root_switch = {
        root: (Color.RED if index % 2 == 0 else Color.BLUE)
        for index, root in enumerate(roots)
    }
    expected_request_ids: set[str] = set()
    for episode_id, source in source_by_episode.items():
        response = response_by_episode[episode_id]
        true_rule = rule_from_mapping(source["target"])
        parsed = try_parse_rule(response.get("answer_text", response.get("raw_text")))
        predicted = rule_from_mapping(parsed.rule) if parsed.rule is not None else None
        rules: dict[str, RuleConfig | None] = {
            "oracle_rule": true_rule,
            "predicted_rule": predicted,
            "flip_mapping_rule": _flip_mapping(true_rule),
            "flip_response_rule": _flip_response(true_rule),
            "no_rule": None,
        }
        states = rule_use_probe_states(
            source,
            switch_color=root_switch[str(source["root_family_id"])],
        )
        for probe_index, state in enumerate(states):
            for context in config["rule_use"]["contexts"]:
                request_id = f"rule_use:{episode_id}:p{probe_index}:{context}"
                expected_request_ids.add(request_id)
                public = public_by_id.get(request_id)
                private = private_by_id.get(request_id)
                if public is None or private is None:
                    raise ContractError(f"missing rule-use request: {request_id}")
                supplied = rules[context]
                visible = {
                    "world_spec": source["world_spec"],
                    "state": state.to_dict(),
                    "action": "INTERACT",
                    "rule": supplied.public_dict() if supplied is not None else None,
                }
                input_sha = sha256_value({"panel": "rule_use", "input": visible})
                expected_public = {
                    "schema_version": "rgb-model-confirmation-request-v1",
                    "request_id": request_id,
                    "episode_id": request_id,
                    "source_episode_id": episode_id,
                    "panel": "rule_use",
                    "context": context,
                    "probe_index": probe_index,
                    "input_sha256": input_sha,
                    "input": visible,
                }
                if public != expected_public:
                    raise ContractError(f"rule-use public request differs: {request_id}")
                expected_private = {
                    "schema_version": "rgb-model-confirmation-rule-use-label-v1",
                    "request_id": request_id,
                    "source_episode_id": episode_id,
                    "scenario_group_id": source["scenario_group_id"],
                    "root_family_id": source["root_family_id"],
                    "context": context,
                    "probe_index": probe_index,
                    "input_sha256": input_sha,
                    "expected_image_count": 0,
                    "source_main_response_set_sha256": source_set_hash,
                    "source_main_response_sha256": sha256_value(response),
                    "main_prediction_valid": parsed.valid,
                    "expected_under_true_rule": expected_after(source, state, true_rule),
                    "expected_under_supplied_rule": (
                        expected_after(source, state, supplied)
                        if supplied is not None
                        else None
                    ),
                    "expected_model_identity": {
                        field: response.get(field) for field in MODEL_IDENTITY_FIELDS
                    },
                }
                if private != expected_private:
                    raise ContractError(f"rule-use private label differs: {request_id}")
    if set(public_by_id) != expected_request_ids:
        raise ContractError("rule-use panel has extra or missing combinations")
    expected_count = (
        len(sources)
        * int(config["data"]["rule_use_probes_per_episode"])
        * len(config["rule_use"]["contexts"])
    )
    if len(expected_request_ids) != expected_count:
        raise ContractError("rule-use denominator differs from source design")
    if formal and expected_count != int(config["panels"]["rule_use"]["requests"]):
        raise ContractError("formal rule-use denominator differs from config")
    return {
        "pass": True,
        "formal": formal,
        "requests": expected_count,
        "roots": len(roots),
        "source_main_response_set_sha256": source_set_hash,
    }
