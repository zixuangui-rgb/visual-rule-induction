"""Callable suite plugin for the single J6.4 treatment recipe."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import DEFAULT_CONFIG, config_sha256, load_config
from .core_adapter import shared_core, shared_runner
from .objectives import J64AlignmentObjective

RECIPE_ID = "j64.multitask_qformer"


class PluginError(ValueError):
    pass


def _semantic_key(family: str, atoms: Mapping[str, str]) -> str:
    payload = json.dumps(
        {"family": family, "atoms": dict(atoms)},
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _annotations(request: Any, *, seed: int) -> list[dict[str, Any]]:
    core = shared_core()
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
        mutations = tuple(record.eligible_mutations)
        if len(mutations) != expected_candidate_count - 1:
            raise PluginError("core single-fact mutation set is incomplete")
        atoms_by_path = {atom.fact_path: atom for atom in record.semantic_atoms}
        if len(atoms_by_path) != len(record.semantic_atoms):
            raise PluginError("observable fact paths are duplicated")
        for candidate_mutation in mutations:
            atom = atoms_by_path.get(candidate_mutation.fact_path)
            if (
                atom is None
                or candidate_mutation.field != atom.field
                or candidate_mutation.original_value != atom.value
                or candidate_mutation.alternative_value == atom.value
                or candidate_mutation.alternative_value not in atom.allowed_values
                or not atom.evidence_frame_indices
                or any(
                    not 0 <= index < len(record.frame_ids)
                    for index in atom.evidence_frame_indices
                )
            ):
                raise PluginError(
                    "hard negative is not input-resolvable single-fact data"
                )
        digest = hashlib.sha256(f"{seed}:{record_key}".encode()).digest()
        mutation = mutations[int.from_bytes(digest[:8], "big") % len(mutations)]
        negative_text = core.render_mutated_target(record, mutation)
        if negative_text not in candidates[1:] or private.search(negative_text):
            raise PluginError(
                "selected hard negative is not a registered observable candidate"
            )
        atoms = {atom.field: atom.value for atom in record.semantic_atoms}
        if len(atoms) != len(record.semantic_atoms):
            raise PluginError("semantic key cannot collapse duplicate atom fields")
        result.append(
            {
                "host_record_key": record_key,
                "latent_lookup_payload": lookup,
                "model_input_payload": payload,
                "supervision": {
                    "semantic_key": _semantic_key(record.family, atoms),
                    "positive_text": record.target_text,
                    "negative_text": negative_text,
                    "mutated_field": mutation.field,
                    "mutated_fact_path": mutation.fact_path,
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
        "stage": "J6.4",
        "bridge": "global16_learned_query",
        "alignment_objectives": ["broad_generation", "itc", "itm"],
        "alignment_trainable_scope": ["projector", "itc_head", "itm_head"],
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
        raise PluginError("shared suite does not satisfy the J6.4 method reference")


def _method_options(config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "protocol_id": config["protocol_id"],
        "recipe_id": RECIPE_ID,
        "treatment_arm": config["arms"]["generation_plus_itc_itm"],
        "hard_negatives": config["hard_negatives"],
        "multi_positive_itc": config["multi_positive_itc"],
        "itm": config["itm"],
    }


def _verify_train_only_heads_discarded(receipt: Mapping[str, Any]) -> None:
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
            "checkpoint lacks the auxiliary-head exclusion receipt"
        ) from exc
    if alignment_flag is not False or final_flag is not False:
        raise PluginError("train-only ITC/ITM heads reached an exported checkpoint")


class J64Plugin:
    recipe_id = RECIPE_ID

    def __init__(self) -> None:
        self._alignment_annotations: dict[str, Mapping[str, Any]] = {}

    @staticmethod
    def build_projector(
        *, llm_hidden_size: int, suite_config: Mapping[str, Any]
    ) -> Any:
        return shared_core().build_global16_projector(llm_hidden_size, suite_config)

    @staticmethod
    def build_alignment_objective(*, llm_hidden_size: int) -> J64AlignmentObjective:
        return J64AlignmentObjective(
            load_config(DEFAULT_CONFIG), "generation_plus_itc_itm", llm_hidden_size
        )

    def alignment_annotation(self, record_key: str) -> Mapping[str, Any]:
        try:
            return self._alignment_annotations[record_key]
        except KeyError as exc:
            raise PluginError(f"unknown alignment record key: {record_key}") from exc

    def _runtime_spec(self, config: Mapping[str, Any]) -> Any:
        return shared_runner().MethodRuntimeSpec(
            recipe_id=RECIPE_ID,
            method_hooks=self,
            method_config=_method_options(config),
            lineage={"method_config_identity": config_sha256(config)},
        )

    def train(self, request: Any) -> Mapping[str, Any]:
        config = load_config(DEFAULT_CONFIG)
        _check_suite(config, request.suite_config)
        prepared = _annotations(request, seed=request.seed)
        self._alignment_annotations = {
            str(item["host_record_key"]): item for item in prepared
        }
        if len(self._alignment_annotations) != len(request.alignment_records):
            raise PluginError("prepared J6.4 annotations changed the denominator")
        runner = shared_runner()
        method = self._runtime_spec(config)
        backend = runner.load_tensor_backend(
            request.runtime, suite_config=request.suite_config, method=method
        )
        receipt = runner.run_two_stage_training(request, backend=backend, method=method)
        _verify_train_only_heads_discarded(receipt)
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


def build_plugin() -> J64Plugin:
    return J64Plugin()
