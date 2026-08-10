"""Callable suite plugin for the single J6.5 treatment recipe."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import DEFAULT_CONFIG, PACKAGE_ROOT, config_sha256, load_config
from .core_adapter import shared_core, shared_runner
from .objectives import J65AlignmentObjective
from .semantic_atoms import load_target_template, render_target_prompt

RECIPE_ID = "j65.semantic_embedding"


class PluginError(ValueError):
    pass


def _annotations(request: Any, config: Mapping[str, Any]) -> list[dict[str, Any]]:
    core = shared_core()
    template = load_target_template(
        Path(__file__).resolve().parents[2] / config["semantic_target"]["prompt_file"]
    )
    allowed = set(core.OBSERVABLE_ATOM_FIELDS)
    records = {record.record_key: record for record in request.alignment_records}
    if len(records) != len(request.alignment_records):
        raise PluginError("core alignment training keys are duplicated")
    private = re.compile(
        r"(?<![A-Za-z0-9])C[0-3](?![A-Za-z0-9])|switch_mapping|"
        r"door_response|same_color|cross_color|open_only|"
        r"(?<![A-Za-z0-9])toggle(?![A-Za-z0-9])",
        flags=re.IGNORECASE,
    )
    result: list[dict[str, Any]] = []
    for record_key in sorted(records):
        record = records[record_key]
        payload = record.model_input_payload()
        lookup = record.latent_lookup_payload()
        if set(payload) != {"frame_indices", "incoming_actions", "question"}:
            raise PluginError("core model-input payload exposes private metadata")
        if set(lookup) != {"frame_ids"} or tuple(lookup["frame_ids"]) != tuple(
            record.frame_ids
        ):
            raise PluginError(
                "core host latent lookup differs from the training record"
            )
        if tuple(payload["frame_indices"]) != tuple(
            range(len(record.frame_ids))
        ) or tuple(payload["incoming_actions"]) != ("START", *record.actions):
            raise PluginError("core local time/action conditioning differs")
        audited = " ".join(
            (
                str(payload["question"]),
                *(str(value) for value in payload["incoming_actions"]),
                *(str(value) for value in record.frame_ids),
                record.target_text,
                *(atom.field for atom in record.semantic_atoms),
                *(atom.value for atom in record.semantic_atoms),
            )
        )
        if private.search(audited):
            raise PluginError("core observable record contains a hidden rule label")
        candidates = tuple(record.candidate_texts)
        expected_candidate_count = 1 + sum(
            len(atom.allowed_values) - 1 for atom in record.semantic_atoms
        )
        if (
            not candidates
            or candidates[0] != record.target_text
            or len(candidates) != expected_candidate_count
            or len(candidates) != len(set(candidates))
            or any(candidate in str(payload["question"]) for candidate in candidates)
            or any(private.search(candidate) for candidate in candidates)
        ):
            raise PluginError("observable candidate set or question isolation differs")
        for atom_index, atom in enumerate(record.semantic_atoms):
            if atom.field not in allowed:
                raise PluginError(f"unregistered core semantic field: {atom.field}")
            local_indices = list(atom.evidence_frame_indices)
            if (
                not local_indices
                or len(local_indices) != len(set(local_indices))
                or any(
                    not 0 <= index < len(record.frame_ids) for index in local_indices
                )
            ):
                raise PluginError("atom evidence is outside the record input")
            target_prompt, span = render_target_prompt(
                template, field=atom.field, value=atom.value
            )
            result.append(
                {
                    "host_record_key": record_key,
                    "latent_lookup_payload": lookup,
                    "model_input_payload": payload,
                    "supervision": {
                        "atom_id": f"{record_key}:atom:{atom_index}",
                        "field": atom.field,
                        "value": atom.value,
                        "evidence_frame_indices": local_indices,
                        "target_prompt": target_prompt,
                        "value_character_span": list(span),
                    },
                    "loss_group": {
                        "balance_root_key": record.balance_root_key,
                        "family": record.family,
                    },
                }
            )
    return result


def _check_suite(config: Mapping[str, Any], suite: Mapping[str, Any]) -> None:
    reference = config["shared_suite_contract"]
    expected_treatment = {
        "stage": "J6.5",
        "bridge": "global16_learned_query",
        "alignment_objectives": ["broad_generation", "semantic_embedding"],
        "alignment_trainable_scope": ["projector", "semantic_head"],
        "rule_trainable_scope": ["rank16_lora"],
        "projector_frozen_during_rule_sft": True,
    }
    expected_control = {
        "stage": "common",
        "bridge": "global16_learned_query",
        "alignment_objectives": ["broad_generation"],
        "alignment_trainable_scope": ["projector"],
        "rule_trainable_scope": ["rank16_lora"],
        "projector_frozen_during_rule_sft": True,
    }
    expected_visible = {
        "observed_latents": True,
        "ordinary_text_actions": True,
        "rgb_pixels": False,
        "structured_state": False,
        "rule_labels": False,
        "root_split_or_hash_identifiers": False,
        "predicted_latents": False,
    }
    if (
        suite.get("protocol_id") != reference["protocol_id"]
        or suite.get("core_protocol_id") != reference["core_protocol_id"]
        or suite.get("recipe_contracts", {}).get(RECIPE_ID) != expected_treatment
        or suite.get("recipe_contracts", {}).get(reference["control_recipe_id"])
        != expected_control
        or RECIPE_ID not in suite.get("training", {}).get("checkpoint_recipes", ())
        or suite.get("training", {}).get("paired_initialization_and_data_order")
        is not True
        or suite.get("training", {}).get("performance_gate") is not None
        or suite.get("model_visible_input") != expected_visible
        or suite.get("evaluation", {}).get("open_confirmation_once_after_all_21_frozen")
        is not True
        or suite.get("evaluation", {}).get(
            "missing_or_invalid_predictions_remain_in_denominator"
        )
        is not True
    ):
        raise PluginError("shared suite does not satisfy the J6.5 method reference")


def _method_options(config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "protocol_id": config["protocol_id"],
        "recipe_id": RECIPE_ID,
        "treatment_arm": config["arms"]["generation_plus_semantic_embedding"],
        "semantic_annotations": config["semantic_annotations"],
        "semantic_target": config["semantic_target"],
        "semantic_head": config["semantic_head"],
    }


def _verify_train_only_head_discarded(receipt: Mapping[str, Any]) -> None:
    try:
        alignment_meta = json.loads(
            (
                Path(str(receipt["alignment_checkpoint_path"])) / "alignment_meta.json"
            ).read_text(encoding="utf-8")
        )
        alignment_flag = alignment_meta["method_metadata"]["train_only_heads_exported"]
        final_flag = receipt["runner_audit"]["method_metadata"][
            "train_only_heads_exported"
        ]
    except (KeyError, OSError, TypeError, json.JSONDecodeError) as exc:
        raise PluginError(
            "checkpoint lacks the semantic-head exclusion receipt"
        ) from exc
    if alignment_flag is not False or final_flag is not False:
        raise PluginError("train-only semantic head reached an exported checkpoint")


class J65Plugin:
    recipe_id = RECIPE_ID

    def __init__(self) -> None:
        self._alignment_annotations: dict[str, tuple[Mapping[str, Any], ...]] = {}

    @staticmethod
    def build_projector(
        *, llm_hidden_size: int, suite_config: Mapping[str, Any]
    ) -> Any:
        return shared_core().build_global16_projector(llm_hidden_size, suite_config)

    @staticmethod
    def build_alignment_objective(*, llm_hidden_size: int) -> J65AlignmentObjective:
        return J65AlignmentObjective(
            load_config(DEFAULT_CONFIG),
            "generation_plus_semantic_embedding",
            llm_hidden_size,
        )

    def alignment_annotations(self, record_key: str) -> tuple[Mapping[str, Any], ...]:
        try:
            return self._alignment_annotations[record_key]
        except KeyError as exc:
            raise PluginError(f"unknown alignment record key: {record_key}") from exc

    def _runtime_spec(self, config: Mapping[str, Any]) -> Any:
        return shared_runner().MethodRuntimeSpec(
            recipe_id=RECIPE_ID,
            method_hooks=self,
            method_config=_method_options(config),
            lineage={
                "method_config_identity": config_sha256(config),
                "semantic_target_prompt_sha256": hashlib.sha256(
                    (
                        PACKAGE_ROOT / config["semantic_target"]["prompt_file"]
                    ).read_bytes()
                ).hexdigest(),
            },
        )

    def train(self, request: Any) -> Mapping[str, Any]:
        config = load_config(DEFAULT_CONFIG)
        _check_suite(config, request.suite_config)
        grouped: dict[str, list[Mapping[str, Any]]] = {}
        for item in _annotations(request, config):
            grouped.setdefault(str(item["host_record_key"]), []).append(item)
        self._alignment_annotations = {
            key: tuple(values) for key, values in grouped.items()
        }
        if set(self._alignment_annotations) != {
            record.record_key for record in request.alignment_records
        }:
            raise PluginError("prepared J6.5 annotations changed the denominator")
        runner = shared_runner()
        method = self._runtime_spec(config)
        backend = runner.load_tensor_backend(
            request.runtime, suite_config=request.suite_config, method=method
        )
        receipt = runner.run_two_stage_training(request, backend=backend, method=method)
        _verify_train_only_head_discarded(receipt)
        return receipt

    def evaluate(self, request: Any) -> Sequence[Mapping[str, Any]]:
        config = load_config(DEFAULT_CONFIG)
        _check_suite(config, request.suite_config)
        runner = shared_runner()
        method = self._runtime_spec(config)
        backend = runner.load_tensor_backend(
            request.runtime, suite_config=request.suite_config, method=method
        )
        return runner.run_candidate_evaluation(request, backend=backend, method=method)


def build_plugin() -> J65Plugin:
    return J65Plugin()
