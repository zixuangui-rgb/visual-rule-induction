from __future__ import annotations

from pathlib import Path
import math
from typing import Any, Mapping

from .common import ContractError, package_root, read_json, sha256_json


PROTOCOL_ID = "switchdoor-j5a-fresh-rule-to-action-v1"
ALLOWED_STRUCTURED_PATHS = {
    "structured_observed_support",
    "structured_predicted_query",
}
INTERMEDIATE_SELECTION_STATUS = "selected_observed_awaiting_j4c_report_binding"
INTERMEDIATE_ACTIVATION_STATUS = "pending_j4c_report_and_frontend_binding"
OBSERVED_FRONTEND_BINDING_PREFIX = "structured-observed-support-sha256:"
EXPECTED_TASKS = {"mapping_critical", "response_critical"}
EXPECTED_CONDITIONS = {
    "selected_structured_rule",
    "direct_rgb_rule",
    "gold_rule_oracle",
    "gold_single_factor_flipped",
    "constant_rule_c0_baseline",
}
EXPECTED_J4C_MODEL_BINDING = {
    "model_id": "Qwen/Qwen3.5-9B",
    "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "adapter": None,
    "new_training": False,
    "precision": "bfloat16",
    "quantization": "none",
}
EXPECTED_J4C_GENERATION_PROFILE = {
    "enable_thinking": True,
    "do_sample": True,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "presence_penalty": 1.5,
    "max_new_tokens": 8192,
    "budget_semantics": "single_combined_generation_cap",
    "truncation_rule": "output_tokens_greater_than_or_equal_to_max_new_tokens",
    "base_seed": 2026080422,
    "request_seed_method": "uint32_from_sha256_of_base_seed_nul_sample_id",
    "request_order_salt": "switchdoor-j4c-request-order-v1",
    "answer_extraction": "suffix_after_last_think_end_marker_else_complete_decoded_suffix",
    "fresh_context_per_request": True,
    "single_completion": True,
    "content_based_retry": False,
}
EXPECTED_J4C_PROMPT_SHA256 = {
    "direct_rgb_rule_task.txt": "7748aaad5302e45f95bdd8e69e7b3703638e896d94a4c576b5b8e9c1895a37d2",
    "rule_contract.txt": "5e15185a64d5d5ad4614cf7d1aa3e0f012bc6e77ee5aa4e5c3885bfbf2446eba",
    "structured_rule_task.txt": "d061d0d4970fd5d0ece92665e621dbcc303dcd042d23d9c309e2f344f6cd6afd",
    "visual_operational.txt": "a72cb5949a71d45239db855cafed44cf86cd92820a4b6e4d533a053fe228b1de",
}
EXPECTED_J4C_SOURCE_RECEIPT_SHA256 = (
    "e43350bba30fe6d32d220798a07a6dffc694c604e6465b7ea5b5cf495de6d2c4"
)


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def reported_candidate_estimates(selection: Mapping[str, Any]) -> dict[str, float] | None:
    """Validate optional human-reported J4C counts and return their rates.

    The counts are only an intermediate, explicitly unverified expectation.  A
    formal freeze still requires the scorer-produced J4C report and binds its
    byte hash.  Keeping the values in the machine config lets the freeze command
    fail closed if the subsequently supplied report is not the result that was
    reviewed.
    """

    counts = selection.get("reported_candidate_counts")
    if counts is None:
        return None
    if not isinstance(counts, Mapping) or set(counts) != ALLOWED_STRUCTURED_PATHS:
        raise ContractError("reported J4C candidate counts differ")
    estimates: dict[str, float] = {}
    totals: set[int] = set()
    for path_id in sorted(ALLOWED_STRUCTURED_PATHS):
        row = counts[path_id]
        if not isinstance(row, Mapping) or set(row) != {"exact", "total"}:
            raise ContractError("reported J4C candidate count fields differ")
        exact = row.get("exact")
        total = row.get("total")
        if (
            isinstance(exact, bool)
            or not isinstance(exact, int)
            or isinstance(total, bool)
            or not isinstance(total, int)
            or total <= 0
            or exact < 0
            or exact > total
        ):
            raise ContractError("reported J4C candidate counts are invalid")
        totals.add(total)
        estimates[path_id] = exact / total
    if len(totals) != 1:
        raise ContractError("reported J4C candidates must use one paired denominator")
    return estimates


def observed_frontend_spec_sha256(selection: Mapping[str, Any]) -> str | None:
    """Validate the immutable observed-support front-end contract and hash it.

    Runtime paths and devices deliberately do not appear here.  The spec binds
    the scientific implementation semantics and immutable artifact identities;
    the server exporter separately verifies the actual files against it.
    """

    spec = selection.get("structured_frontend_spec")
    if spec is None:
        return None
    if not isinstance(spec, Mapping) or set(spec) != {
        "schema_version",
        "path_id",
        "encoder",
        "preprocessing",
        "probes",
        "producer",
    }:
        raise ContractError("observed front-end scientific spec fields differ")
    if (
        spec.get("schema_version") != 1
        or spec.get("path_id") != "structured_observed_support"
    ):
        raise ContractError("observed front-end scientific spec identity differs")

    encoder = spec.get("encoder")
    if not isinstance(encoder, Mapping) or set(encoder) != {
        "model_id",
        "architecture",
        "source_commit",
        "checkpoint_sha256",
        "checkpoint_key",
        "model_input_size",
        "native_patch_grid",
        "feature_dim",
        "frozen",
    }:
        raise ContractError("observed encoder spec fields differ")
    if (
        encoder.get("model_id") != "facebookresearch/vjepa2_1_vit_base_384"
        or encoder.get("architecture") != "ViT-B/16"
        or encoder.get("source_commit")
        != "204698b45b3712590f06245fbfba32d3be539812"
        or encoder.get("checkpoint_sha256")
        != "848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d"
        or encoder.get("checkpoint_key") != "ema_encoder"
        or encoder.get("model_input_size") != 384
        or encoder.get("native_patch_grid") != [24, 24]
        or encoder.get("feature_dim") != 768
        or encoder.get("frozen") is not True
    ):
        raise ContractError("observed encoder scientific identity differs")

    preprocessing = spec.get("preprocessing")
    if not isinstance(preprocessing, Mapping) or set(preprocessing) != {
        "input_format",
        "input_color_mode",
        "input_resolution",
        "resize_short_edge",
        "resize_interpolation",
        "center_crop",
        "to_tensor",
        "normalize_mean",
        "normalize_std",
        "pooling_device",
        "pooling_operation",
        "pool_grid",
        "cache_dtype",
        "probe_input_dtype",
        "door_decode",
        "tie_break",
    }:
        raise ContractError("observed preprocessing spec fields differ")
    if (
        preprocessing.get("input_format") != "PNG"
        or preprocessing.get("input_color_mode") != "RGB"
        or preprocessing.get("input_resolution") != [896, 896]
        or preprocessing.get("resize_short_edge") != 384
        or preprocessing.get("resize_interpolation") != "bilinear"
        or preprocessing.get("center_crop") != [384, 384]
        or preprocessing.get("to_tensor") is not True
        or preprocessing.get("normalize_mean") != [0.485, 0.456, 0.406]
        or preprocessing.get("normalize_std") != [0.229, 0.224, 0.225]
        or preprocessing.get("pooling_device") != "cpu"
        or preprocessing.get("pooling_operation") != "adaptive_avg_pool2d"
        or preprocessing.get("pool_grid") != [7, 7]
        or preprocessing.get("cache_dtype") != "float16"
        or preprocessing.get("probe_input_dtype") != "float32"
        or preprocessing.get("door_decode")
        != "joint_position_x_binary_state_argmax"
        or preprocessing.get("tie_break") != "first_flattened_index"
    ):
        raise ContractError("observed preprocessing semantics differ")

    probes = spec.get("probes")
    expected_probes = {
        2026072901: "e89f36f97c726838909ec093d8ccd26e6826058a99d8115a497d4579e9f860df",
        2026072902: "dba8a3776ff262d3d321096033474034357dfe8bc96a332a5d835d5ecc05afad",
        2026072903: "27bee18d81050672b4bbc939d771c4c9ab004e200123aca30176abbc6bd788b2",
    }
    if not isinstance(probes, list) or len(probes) != 3:
        raise ContractError("observed probe spec must contain exactly three heads")
    parsed_probes: dict[int, str] = {}
    for item in probes:
        if not isinstance(item, Mapping) or set(item) != {"seed", "sha256"}:
            raise ContractError("observed probe spec fields differ")
        seed = item.get("seed")
        digest = item.get("sha256")
        if (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or not _is_sha256(digest)
            or seed in parsed_probes
        ):
            raise ContractError("observed probe identity is invalid or duplicated")
        parsed_probes[seed] = str(digest)
    if parsed_probes != expected_probes:
        raise ContractError("observed probe scientific identities differ")

    producer = spec.get("producer")
    if not isinstance(producer, Mapping) or set(producer) != {
        "contract_id",
        "support_frames",
        "observer_count",
        "one_complete_record_per_probe",
        "q0_hash_role",
        "payload_schema",
        "parity_contract",
    }:
        raise ContractError("observed evidence producer spec fields differ")
    if (
        producer.get("contract_id") != "j4c_structured_observed_support_v1"
        or producer.get("support_frames") != ["H0", "H1", "H2"]
        or producer.get("observer_count") != 3
        or producer.get("one_complete_record_per_probe") is not True
        or producer.get("q0_hash_role")
        != "answer_neutral_record_order_only_not_observed_input"
        or producer.get("payload_schema") != "anonymous_low_level_readings_v1"
        or producer.get("parity_contract")
        != "exact_model_visible_payload_against_j4c_observed_support_reference"
    ):
        raise ContractError("observed evidence producer semantics differ")
    return sha256_json(spec)


def load_config(base: str | Path | None = None) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    value = read_json(root / "config/experiment.json")
    if not isinstance(value, dict):
        raise ContractError("experiment config must be one JSON object")
    validate_config(value)
    return value


def validate_config(config: Mapping[str, Any], *, require_frozen: bool = False) -> None:
    if (
        config.get("schema_version") != 1
        or config.get("protocol_id") != PROTOCOL_ID
        or config.get("stage") != "J5A"
    ):
        raise ContractError("J5A config identity differs")
    data = config.get("data")
    tasks = config.get("tasks")
    selection = config.get("j4c_selection")
    model_run = config.get("model_run")
    evaluation = config.get("evaluation")
    if not all(isinstance(item, Mapping) for item in (data, tasks, selection, model_run, evaluation)):
        raise ContractError("J5A config sections must be objects")
    splits = data.get("splits")
    if not isinstance(splits, Mapping) or set(splits) != {"development", "confirmation"}:
        raise ContractError("J5A split contract differs")
    for split, role in (
        ("development", "engineering_integration_only"),
        ("confirmation", "untouched_formal_evaluation"),
    ):
        value = splits[split]
        if (
            not isinstance(value, Mapping)
            or isinstance(value.get("root_count"), bool)
            or not isinstance(value.get("root_count"), int)
            or value["root_count"] <= 0
            or isinstance(value.get("seed"), bool)
            or not isinstance(value.get("seed"), int)
            or value.get("role") != role
        ):
            raise ContractError(f"invalid split contract: {split}")
    if (
        data.get("rules_per_root") != 4
        or data.get("functional_tasks_per_rule") != 2
        or data.get("support_transitions") != 2
        or data.get("support_action") != "INTERACT"
        or data.get("renderer") != "salient"
        or data.get("render_resolution") != 896
        or data.get("exclude_d4_and_global_color_exchange_orbits") is not True
        or data.get("exact_png_overlap_forbidden") is not True
        or data.get("public_row_order") != "ascending_opaque_sample_id"
        or data.get("root_bundle_layouts")
        != ["support_evidence", "mapping_rollout", "response_rollout"]
        or data.get("support_switch_schedule")
        != "root_index_parity_red_blue_balanced"
    ):
        raise ContractError("J5A data semantics differ")
    task_specs = {key for key in tasks if key.endswith("_critical")}
    if task_specs != EXPECTED_TASKS:
        raise ContractError("J5A functional task list differs")
    if (
        tasks.get("primary_execution_mode")
        != "commit_once_then_execute_in_true_environment"
        or tasks.get("secondary_execution_mode")
        != "replan_each_step_with_frozen_rule"
        or tasks.get("planner_action_order")
        != ["MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT", "INTERACT"]
        or isinstance(tasks.get("safety_action_cap"), bool)
        or not isinstance(tasks.get("safety_action_cap"), int)
        or tasks["safety_action_cap"] <= 0
    ):
        raise ContractError("J5A execution contract differs")
    conditions = config.get("conditions")
    if (
        not isinstance(conditions, list)
        or len(conditions) != len(EXPECTED_CONDITIONS)
        or set(conditions) != EXPECTED_CONDITIONS
    ):
        raise ContractError("J5A condition list differs")
    artifact = config.get("artifact_contract")
    if (
        not isinstance(artifact, Mapping)
        or artifact.get("exact_keys") != ["switch_mapping", "door_response"]
        or set(artifact.get("switch_mapping_values", []))
        != {"same_color", "cross_color"}
        or set(artifact.get("door_response_values", []))
        != {"open_only", "toggle"}
        or artifact.get("semantic_repair") is not False
        or artifact.get("extra_text_allowed") is not False
        or artifact.get("invalid_artifact_fallback") is not None
        or artifact.get(
            "one_model_produced_artifact_per_evidence_sample_reused_across_both_tasks"
        )
        is not True
    ):
        raise ContractError("J5A artifact contract differs")
    if (
        evaluation.get("independent_unit") != "root_id"
        or evaluation.get("primary_metric")
        != "root_macro_full_rule_gold_optimal_operational_success"
        or evaluation.get("primary_contrast")
        != "selected_structured_rule_minus_direct_rgb_rule_on_gold_optimal_operational_success"
        or evaluation.get("full_rule_gold_optimal_operational_success")
        != "mapping_gold_optimal_operational_success_and_response_gold_optimal_operational_success"
        or evaluation.get("cluster_bootstrap_unit") != "root_id"
        or evaluation.get("performance_gate") is not None
    ):
        raise ContractError("J5A evaluation contract differs")
    allowed = set(selection.get("allowed_structured_paths", []))
    if allowed != ALLOWED_STRUCTURED_PATHS:
        raise ContractError("J5A structured candidate paths differ")
    selected = selection.get("selected_structured_path")
    reported_estimates = reported_candidate_estimates(selection)
    frontend_spec_sha256 = observed_frontend_spec_sha256(selection)
    frozen = model_run.get("activation_status") == "frozen_for_formal_run"
    if (
        model_run.get(
            "same_model_state_rule_contract_and_generation_profile_across_selected_and_direct"
        )
        is not True
        or model_run.get("path_specific_evidence_instruction_is_the_only_prompt_difference")
        is not True
        or model_run.get("prompt_sha256") != EXPECTED_J4C_PROMPT_SHA256
        or model_run.get("model_binding") != EXPECTED_J4C_MODEL_BINDING
        or model_run.get("generation_profile")
        != EXPECTED_J4C_GENERATION_PROFILE
    ):
        raise ContractError("J5A inherited J4C model/generation contract differs")
    if selected is not None and selected not in ALLOWED_STRUCTURED_PATHS:
        raise ContractError("selected structured path is unsupported")
    if (
        selection.get("selection_metric") != "root_macro_full_rule_exact"
        or selection.get("source_data_receipt_sha256")
        != EXPECTED_J4C_SOURCE_RECEIPT_SHA256
        or selection.get("selection_rule")
        != "higher_candidate_point_estimate_else_registered_exact_tie_fallback"
        or selection.get("fallback_on_exact_point_estimate_tie")
        != "structured_predicted_query"
        or selection.get("selection_must_be_frozen_before_any_confirmation_inference")
        is not True
        or selection.get("j5_results_may_not_change_selection") is not True
    ):
        raise ContractError("J4C-to-J5 selection rule differs")
    if require_frozen or frozen:
        receipt = selection.get("source_result_receipt")
        frontend = selection.get("structured_frontend_binding")
        if (
            config.get("status") != "frozen_for_formal_run"
            or selected not in ALLOWED_STRUCTURED_PATHS
            or not isinstance(receipt, Mapping)
            or not isinstance(frontend, Mapping)
            or not isinstance(model_run.get("model_binding"), Mapping)
            or not isinstance(model_run.get("generation_profile"), Mapping)
        ):
            raise ContractError("J5A formal run is not fully frozen from J4C")
        generation = model_run["generation_profile"]
        if (
            not model_run["model_binding"]
            or not generation
            or not isinstance(generation.get("base_seed"), int)
            or isinstance(generation.get("base_seed"), bool)
            or not isinstance(generation.get("request_order_salt"), str)
            or not generation["request_order_salt"]
            or not isinstance(generation.get("enable_thinking"), bool)
            or generation.get("answer_extraction")
            != "suffix_after_last_think_end_marker_else_complete_decoded_suffix"
            or generation.get("single_completion") is not True
            or generation.get("content_based_retry") is not False
        ):
            raise ContractError("frozen J4C model/generation binding is incomplete")
        expected_receipt_fields = {
            "schema_version",
            "protocol_id",
            "report_sha256",
            "selection_metric",
            "candidate_point_estimates",
            "selection_rule",
            "selected_structured_path",
        }
        estimates = receipt.get("candidate_point_estimates")
        if (
            set(receipt) != expected_receipt_fields
            or receipt.get("schema_version") != 1
            or receipt.get("protocol_id") != selection.get("source_protocol_id")
            or not _is_sha256(receipt.get("report_sha256"))
            or receipt.get("selection_metric") != selection.get("selection_metric")
            or receipt.get("selection_rule") != selection.get("selection_rule")
            or receipt.get("selected_structured_path") != selected
            or not isinstance(estimates, Mapping)
            or set(estimates) != ALLOWED_STRUCTURED_PATHS
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not 0 <= float(value) <= 1
                for value in estimates.values()
            )
        ):
            raise ContractError("J4C result selection receipt differs")
        observed = float(estimates["structured_observed_support"])
        predicted = float(estimates["structured_predicted_query"])
        expected_selected = (
            "structured_observed_support"
            if observed > predicted
            else "structured_predicted_query"
        )
        if selected != expected_selected:
            raise ContractError("selected path does not follow the frozen point-estimate rule")
        if reported_estimates is not None and any(
            not math.isclose(
                float(estimates[path_id]),
                reported_estimates[path_id],
                rel_tol=0.0,
                abs_tol=1e-12,
            )
            for path_id in ALLOWED_STRUCTURED_PATHS
        ):
            raise ContractError("frozen J4C receipt differs from reported candidate counts")
        if (
            set(frontend)
            != {
                "schema_version",
                "path_id",
                "binding_id",
                "spec_sha256",
                "source_j4c_report_sha256",
            }
            or frontend.get("schema_version") != 1
            or frontend.get("path_id") != selected
            or frontend_spec_sha256 is None
            or frontend.get("spec_sha256") != frontend_spec_sha256
            or frontend.get("binding_id")
            != OBSERVED_FRONTEND_BINDING_PREFIX + frontend_spec_sha256
            or frontend.get("source_j4c_report_sha256") != receipt["report_sha256"]
        ):
            raise ContractError("selected structured front-end binding differs")
    else:
        status = config.get("status")
        activation = model_run.get("activation_status")
        receipt = selection.get("source_result_receipt")
        frontend = selection.get("structured_frontend_binding")
        if status == "draft_awaiting_j4c_result_freeze":
            if (
                activation != "pending_j4c_freeze"
                or selected is not None
                or receipt is not None
                or frontend is not None
            ):
                raise ContractError("draft J5A selection state differs")
        elif status == INTERMEDIATE_SELECTION_STATUS:
            if (
                activation != INTERMEDIATE_ACTIVATION_STATUS
                or selected != "structured_observed_support"
                or receipt is not None
                or frontend is not None
                or reported_estimates is None
                or frontend_spec_sha256 is None
            ):
                raise ContractError("intermediate J4C selection state differs")
            expected_selected = (
                "structured_observed_support"
                if reported_estimates["structured_observed_support"]
                > reported_estimates["structured_predicted_query"]
                else "structured_predicted_query"
            )
            if selected != expected_selected:
                raise ContractError(
                    "intermediate path does not follow the registered point-estimate rule"
                )
        else:
            raise ContractError("J5A selection/freeze status differs")


def contract_summary(base: str | Path | None = None) -> dict[str, Any]:
    config = load_config(base)
    selection = config["j4c_selection"]
    model_run = config["model_run"]
    return {
        "protocol_id": config["protocol_id"],
        "stage": config["stage"],
        "status": config["status"],
        "research_question": config["research_question"],
        "selected_structured_path": selection["selected_structured_path"],
        "formal_run_ready": model_run["activation_status"] == "frozen_for_formal_run",
        "primary_metric": config["evaluation"]["primary_metric"],
        "performance_gate": None,
    }
