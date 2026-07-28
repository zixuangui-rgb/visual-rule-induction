"""Deterministic inference-only controls and symbolic rule-use probes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import canonical_json, selected_visual_profile
from .core import (
    ALL_RULES,
    Action,
    Color,
    RuleConfig,
    WorldState,
    compatible_rules,
    rule_from_mapping,
    spec_from_mapping,
    state_from_mapping,
    step,
)
from .dataset import public_input_sha256, read_jsonl
from .modeling import final_answer_text
from .prompts import prompt_bundle_sha256
from .renderer import encode_png_rgb
from .scoring import try_parse_rule


DONOR_CONFIG: dict[str, str] = {
    "C0": "C3",
    "C1": "C2",
    "C2": "C1",
    "C3": "C0",
}


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def _stable_group_subset(
    group_rows: Sequence[Mapping[str, Any]],
    *,
    count: int,
    seed: int,
) -> tuple[str, ...]:
    if count > len(group_rows):
        raise ValueError("diagnostic group count exceeds source split")
    ranked = sorted(
        group_rows,
        key=lambda row: hashlib.sha256(
            f"{seed}|{row['scenario_group_id']}".encode("utf-8")
        ).hexdigest(),
    )
    return tuple(str(row["scenario_group_id"]) for row in ranked[:count])


def _deranged_actions(
    actions: Sequence[str],
    *,
    seed: int,
    episode_id: str,
) -> tuple[str, ...]:
    if len(actions) < 2:
        raise ValueError("action shuffle needs at least two actions")
    candidates: list[tuple[str, ...]] = []
    original = tuple(actions)
    for shift in range(1, len(actions)):
        candidate = original[shift:] + original[:shift]
        if sum(left != right for left, right in zip(original, candidate)) >= 2:
            candidates.append(candidate)
    reversed_candidate = tuple(reversed(original))
    if sum(
        left != right
        for left, right in zip(original, reversed_candidate)
    ) >= 2:
        candidates.append(reversed_candidate)
    if not candidates:
        raise ValueError("could not construct a nontrivial token action shuffle")
    digest = hashlib.sha256(f"{seed}|{episode_id}".encode("utf-8")).digest()
    return candidates[int.from_bytes(digest[:8], "big") % len(candidates)]


def materialize_controls(
    config: Mapping[str, Any],
    dataset_dir: str | Path,
) -> dict[str, Any]:
    """Create the six preregistered controls from one frozen OOD subset."""

    dataset = Path(dataset_dir)
    split = config["diagnostics"]["control_source_split"]
    public_rows = read_jsonl(dataset / "public" / f"{split}.jsonl")
    scorer_rows = read_jsonl(dataset / "scorer_only" / f"{split}.jsonl")
    group_rows = read_jsonl(
        dataset / "scorer_only" / "groups" / f"{split}.jsonl"
    )
    group_ids = set(
        _stable_group_subset(
            group_rows,
            count=int(config["diagnostics"]["control_groups"]),
            seed=int(config["data"]["seeds"]["controls"]),
        )
    )
    public_by_id = {row["episode_id"]: row for row in public_rows}
    selected_private = [
        row for row in scorer_rows if row["scenario_group_id"] in group_ids
    ]
    if len(selected_private) != len(group_ids) * 4:
        raise ValueError("control subset is not made of complete four-rule groups")

    profile = selected_visual_profile(config)
    blank_rgb = bytes([246, 246, 240]) * (
        profile["resolution"] * profile["resolution"]
    )
    blank_png = encode_png_rgb(blank_rgb, profile["resolution"])
    blank_hash = hashlib.sha256(blank_png).hexdigest()
    blank_relative = f"controls/images/{blank_hash}.png"
    blank_path = dataset / blank_relative
    blank_path.parent.mkdir(parents=True, exist_ok=True)
    if blank_path.exists() and blank_path.read_bytes() != blank_png:
        raise ValueError("blank image hash collision")
    blank_path.write_bytes(blank_png)

    conditions: dict[str, list[dict[str, Any]]] = {
        name: []
        for name in config["diagnostics"]["control_conditions"]
    }
    labels: dict[str, list[dict[str, Any]]] = {
        name: []
        for name in config["diagnostics"]["control_conditions"]
    }
    by_group_and_rule = {
        (row["scenario_group_id"], row["rule_config_id"]): row
        for row in selected_private
    }

    for private in selected_private:
        episode_id = private["episode_id"]
        normal = public_by_id[episode_id]
        source = normal["input"]
        base_label = {
            "episode_id": episode_id,
            "scenario_group_id": private["scenario_group_id"],
            "root_family_id": private["root_family_id"],
            "target": private["target"],
        }

        normal_record = {
            **normal,
            "input_type": "rgb_history",
            "condition": "normal_rgb",
        }
        conditions["normal_rgb"].append(normal_record)
        labels["normal_rgb"].append(
            {
                **base_label,
                "condition": "normal_rgb",
                "input_sha256": public_input_sha256(normal_record),
            }
        )

        oracle_record = {
            "episode_id": episode_id,
            "input_type": "oracle_symbolic",
            "condition": "oracle_symbolic",
            "world_spec": private["world_spec"],
            "states": private["states"],
            "actions": private["actions"],
        }
        conditions["oracle_symbolic"].append(oracle_record)
        labels["oracle_symbolic"].append(
            {
                **base_label,
                "condition": "oracle_symbolic",
                "input_sha256": public_input_sha256(oracle_record),
            }
        )

        blank_record = {
            "schema_version": normal["schema_version"],
            "episode_id": episode_id,
            "input_type": "rgb_history",
            "condition": "blank_image",
            "input": {
                "frame_paths": [blank_relative] * len(source["frame_paths"]),
                "actions": list(source["actions"]),
            },
        }
        conditions["blank_image"].append(blank_record)
        labels["blank_image"].append(
            {
                **base_label,
                "condition": "blank_image",
                "input_sha256": public_input_sha256(blank_record),
            }
        )

        final_record = {
            "schema_version": normal["schema_version"],
            "episode_id": episode_id,
            "input_type": "rgb_history",
            "condition": "final_frame_only",
            "input": {
                "frame_paths": [source["frame_paths"][-1]],
                "actions": [],
            },
        }
        conditions["final_frame_only"].append(final_record)
        labels["final_frame_only"].append(
            {
                **base_label,
                "condition": "final_frame_only",
                "input_sha256": public_input_sha256(final_record),
            }
        )

        shuffled = _deranged_actions(
            source["actions"],
            seed=int(config["data"]["seeds"]["controls"]),
            episode_id=str(private["scenario_group_id"]),
        )
        states = tuple(state_from_mapping(item) for item in private["states"])
        spec = spec_from_mapping(private["world_spec"])
        compatible_after_shuffle = [
            rule.config_id.value
            for rule in compatible_rules(
                spec,
                tuple(Action(item) for item in shuffled),
                states,
            )
        ]
        shuffled_record = {
            "schema_version": normal["schema_version"],
            "episode_id": episode_id,
            "input_type": "rgb_history",
            "condition": "action_shuffle",
            "input": {
                "frame_paths": list(source["frame_paths"]),
                "actions": list(shuffled),
            },
        }
        conditions["action_shuffle"].append(shuffled_record)
        labels["action_shuffle"].append(
            {
                **base_label,
                "condition": "action_shuffle",
                "input_sha256": public_input_sha256(shuffled_record),
                "diagnostic_only": True,
                "compatible_rule_ids_after_corruption": compatible_after_shuffle,
            }
        )

        donor_id = DONOR_CONFIG[private["rule_config_id"]]
        donor_private = by_group_and_rule[
            (private["scenario_group_id"], donor_id)
        ]
        donor_public = public_by_id[donor_private["episode_id"]]
        if donor_private["target"] == private["target"]:
            raise ValueError("cross-episode donor rule did not change")
        cross_record = {
            **donor_public,
            "episode_id": episode_id,
            "input_type": "rgb_history",
            "condition": "cross_episode",
            "donor_episode_id": donor_private["episode_id"],
        }
        conditions["cross_episode"].append(cross_record)
        labels["cross_episode"].append(
            {
                **base_label,
                "condition": "cross_episode",
                "input_sha256": public_input_sha256(cross_record),
                "donor_episode_id": donor_private["episode_id"],
                "donor_target": donor_private["target"],
            }
        )

    for condition, rows in conditions.items():
        if len(rows) != len(selected_private):
            raise ValueError(f"{condition} denominator differs")
        _write_jsonl(
            dataset / "controls" / "public" / f"{condition}.jsonl",
            rows,
        )
        _write_jsonl(
            dataset / "controls" / "scorer_only" / f"{condition}.jsonl",
            labels[condition],
        )
    result = {
        "source_split": split,
        "scenario_groups": len(group_ids),
        "episodes_per_condition": len(selected_private),
        "conditions": list(conditions),
        "action_shuffle_role": "diagnostic_only",
        "cross_episode_has_recipient_and_donor_targets": True,
    }
    (dataset / "controls" / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def _next_state_target(state: WorldState) -> dict[str, Any]:
    return {
        "agent": state.agent.to_dict(),
        "red_door": "open" if state.red_door_open else "closed",
        "blue_door": "open" if state.blue_door_open else "closed",
        "terminated": state.terminated,
    }


def _wrong_rule(rule: RuleConfig) -> RuleConfig:
    target_id = DONOR_CONFIG[rule.config_id.value]
    return next(item for item in ALL_RULES if item.config_id.value == target_id)


def materialize_rule_use_requests(
    config: Mapping[str, Any],
    dataset_dir: str | Path,
    *,
    main_prediction_rows: Sequence[Mapping[str, Any]],
    model_run_id: str,
    source_prediction_rows_sha256: str,
) -> dict[str, Any]:
    """Create two fixed symbolic probes under four rule-context conditions."""

    if (
        not isinstance(source_prediction_rows_sha256, str)
        or len(source_prediction_rows_sha256) != 64
        or any(
            character not in "0123456789abcdef"
            for character in source_prediction_rows_sha256
        )
    ):
        raise ValueError("rule-use source prediction hash is invalid")
    source_digest = hashlib.sha256()
    for row in main_prediction_rows:
        source_digest.update(canonical_json(row).encode("utf-8"))
        source_digest.update(b"\n")
    if source_digest.hexdigest() != source_prediction_rows_sha256:
        raise ValueError("rule-use source prediction rows differ from their hash")
    dataset = Path(dataset_dir)
    split = config["diagnostics"]["control_source_split"]
    scorer_rows = read_jsonl(dataset / "scorer_only" / f"{split}.jsonl")
    group_rows = read_jsonl(
        dataset / "scorer_only" / "groups" / f"{split}.jsonl"
    )
    groups = set(
        _stable_group_subset(
            group_rows,
            count=int(config["diagnostics"]["rule_use"]["groups"]),
            seed=int(config["data"]["seeds"]["controls"]) + 1,
        )
    )
    selected = [row for row in scorer_rows if row["scenario_group_id"] in groups]
    prediction_rows_by_id: dict[str, Mapping[str, Any]] = {}
    predictions = {}
    for row in main_prediction_rows:
        raw_text = row.get("raw_text")
        answer_text = row.get("answer_text")
        if (
            row.get("thinking") is not False
            or not isinstance(raw_text, str)
            or not isinstance(answer_text, str)
            or answer_text != final_answer_text(raw_text, thinking=False)
        ):
            raise ValueError(
                "rule-use source answer is not bound to its raw generation"
            )
        episode_id = row.get("episode_id")
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError("main prediction has an invalid episode id")
        if episode_id in predictions:
            raise ValueError("main predictions contain duplicate episode ids")
        prediction_rows_by_id[episode_id] = row
        predictions[episode_id] = try_parse_rule(
            row.get("answer_text", row.get("raw_text", ""))
        )
    scorer_episode_ids = {row["episode_id"] for row in scorer_rows}
    extra_predictions = set(predictions) - scorer_episode_ids
    if extra_predictions:
        raise ValueError("main predictions contain unregistered episode ids")
    selected_by_id = {row["episode_id"]: row for row in selected}
    missing_selected = set(selected_by_id) - set(prediction_rows_by_id)
    if missing_selected:
        raise ValueError(
            "rule-use source run is incomplete for the selected panel; "
            "invalid model answers must still have prediction rows"
        )
    config_sha256 = hashlib.sha256(
        canonical_json(config).encode("utf-8")
    ).hexdigest()
    identity_fields = (
        "model_id",
        "revision",
        "seed",
        "adapter_sha256",
        "adapter_training_identity",
        "protocol_id",
        "visual_condition_id",
        "config_sha256",
        "prompt_bundle_sha256",
        "processor_interface_sha256",
        "model_config_sha256",
        "dataset_audit_identity",
        "thinking",
        "inference_mode",
    )
    source_model_identity: dict[str, Any] | None = None
    source_inference_mode: str | None = None
    for episode_id, private in selected_by_id.items():
        row = prediction_rows_by_id[episode_id]
        if (
            row.get("input_sha256") != private.get("input_sha256")
            or row.get("input_condition") != "normal_rgb"
        ):
            raise ValueError(
                "rule-use source prediction is not bound to normal RGB input"
            )
        frame_hashes = row.get("frame_content_sha256")
        if (
            not isinstance(frame_hashes, list)
            or not frame_hashes
            or any(
                not isinstance(value, str) or len(value) != 64
                for value in frame_hashes
            )
        ):
            raise ValueError(
                "rule-use source has no verified RGB frame-content record"
            )
        if (
            row.get("model_id") != config["model"]["model_id"]
            or row.get("revision") != config["model"]["revision"]
            or row.get("protocol_id") != config["protocol_id"]
            or row.get("visual_condition_id")
            != config["visual_profile_selection"]["selected_condition_id"]
            or row.get("config_sha256") != config_sha256
            or row.get("prompt_bundle_sha256") != prompt_bundle_sha256()
            or not isinstance(row.get("processor_interface_sha256"), str)
            or len(row["processor_interface_sha256"]) != 64
            or not isinstance(row.get("model_config_sha256"), str)
            or len(row["model_config_sha256"]) != 64
            or not isinstance(row.get("loader_environment_sha256"), str)
            or len(row["loader_environment_sha256"]) != 64
            or row.get("thinking") is not False
            or row.get("condition_id") != model_run_id
        ):
            raise ValueError(
                "rule-use source prediction identity differs from the run"
            )
        mode = row.get("inference_mode")
        if mode not in {"bare-off", "lora-off"}:
            raise ValueError(
                "rule-use source must be a matched primary bare/LoRA run"
            )
        seed = int(row.get("seed", -1))
        if mode == "bare-off":
            if (
                seed
                != int(config["bare_evaluation"]["matched_primary"]["seed"])
                or row.get("adapter_sha256") is not None
                or row.get("adapter_training_identity") is not None
            ):
                raise ValueError("invalid bare source identity for rule-use")
        elif (
            seed not in config["lora"]["final_training_seeds"]
            or not isinstance(row.get("adapter_sha256"), str)
            or not isinstance(row.get("adapter_training_identity"), Mapping)
        ):
            raise ValueError("invalid final LoRA source identity for rule-use")
        identity = {key: row.get(key) for key in identity_fields}
        if source_model_identity is None:
            source_model_identity = identity
            source_inference_mode = str(mode)
        elif (
            identity != source_model_identity
            or str(mode) != source_inference_mode
        ):
            raise ValueError("rule-use source file mixes model runs")
    if source_model_identity is None:
        raise ValueError("rule-use source panel is empty")
    public_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    contexts = config["diagnostics"]["rule_use"]["contexts"]
    for private in selected:
        spec = spec_from_mapping(private["world_spec"])
        true_rule = rule_from_mapping(private["target"])
        prediction_present = private["episode_id"] in predictions
        parsed = predictions.get(private["episode_id"])
        predicted_rule = (
            rule_from_mapping(parsed.rule)
            if parsed is not None and parsed.valid and parsed.rule is not None
            else None
        )
        probe_states = (
            WorldState(
                agent=spec.switch_map[Color.RED],
                red_door_open=False,
                blue_door_open=False,
            ),
            WorldState(
                agent=spec.switch_map[Color.RED],
                red_door_open=True,
                blue_door_open=True,
            ),
        )
        for probe_index, before in enumerate(probe_states):
            true_after = step(spec, before, Action.INTERACT, true_rule)
            for context in contexts:
                supplied: RuleConfig | None
                if context == "oracle_rule":
                    supplied = true_rule
                elif context == "predicted_rule":
                    supplied = predicted_rule
                elif context == "wrong_rule":
                    supplied = _wrong_rule(true_rule)
                elif context == "no_rule":
                    supplied = None
                else:
                    raise ValueError(f"unknown rule-use context: {context}")
                request_id = (
                    f"{model_run_id}__{private['episode_id']}__"
                    f"p{probe_index}__{context}"
                )
                public_record = {
                    "input_type": "rule_use",
                    "request_id": request_id,
                    "episode_id": private["episode_id"],
                    "context": context,
                    "world_spec": private["world_spec"],
                    "state": before.to_dict(),
                    "action": Action.INTERACT.value,
                    "rule": (
                        supplied.public_dict() if supplied is not None else None
                    ),
                    "main_prediction_present": prediction_present,
                    "main_prediction_valid": (
                        parsed.valid if parsed is not None else False
                    ),
                    "source_prediction_rows_sha256": (
                        source_prediction_rows_sha256
                    ),
                }
                public_rows.append(public_record)
                supplied_after = (
                    step(spec, before, Action.INTERACT, supplied)
                    if supplied is not None
                    else None
                )
                label_rows.append(
                    {
                        "request_id": request_id,
                        "episode_id": private["episode_id"],
                        "scenario_group_id": private["scenario_group_id"],
                        "root_family_id": private["root_family_id"],
                        "context": context,
                        "input_sha256": public_input_sha256(public_record),
                        "main_prediction_present": prediction_present,
                        "main_prediction_valid": (
                            parsed.valid if parsed is not None else False
                        ),
                        "source_prediction_rows_sha256": (
                            source_prediction_rows_sha256
                        ),
                        "expected_model_identity": source_model_identity,
                        "expected_under_supplied_rule": (
                            _next_state_target(supplied_after)
                            if supplied_after is not None
                            else None
                        ),
                        "expected_under_true_rule": _next_state_target(true_after),
                    }
                )
    destination = dataset / "rule_use" / model_run_id
    _write_jsonl(destination / "public.jsonl", public_rows)
    _write_jsonl(destination / "scorer_only.jsonl", label_rows)
    result = {
        "model_run_id": model_run_id,
        "groups": len(groups),
        "episodes": len(selected),
        "probes_per_episode": 2,
        "contexts": list(contexts),
        "requests": len(public_rows),
        "source_prediction_rows_sha256": source_prediction_rows_sha256,
        "invalid_predicted_rule_contexts_keep_fixed_denominator": True,
        "missing_source_rows_are_infrastructure_errors": True,
    }
    (destination / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result
