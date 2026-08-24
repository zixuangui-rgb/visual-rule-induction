"""Load and validate the sole machine-readable Stage 2 scientific contract."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import PROTOCOL_ID
from .contracts import ContractError

_CANONICAL_CONFIG_SHA256 = "193daa65747afe7f74d195be37acd93be5b5d1c741d635a4d74b273102b8c310"


def experiment_root() -> Path:
    return Path(__file__).resolve().parents[2]


def canonical_config_path() -> Path:
    return experiment_root() / "config" / "experiment.json"


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_json_once(path: str | Path, value: Any) -> None:
    """Create an immutable JSON result, allowing only semantically identical retries."""

    target = Path(path)
    if target.exists():
        if read_json(target) != value:
            raise ContractError(f"refusing to overwrite changed formal result: {target}")
        return
    write_json(target, value)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ContractError(f"blank JSONL row at {source}:{line_number}")
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ContractError(f"non-object JSONL row at {source}:{line_number}")
            rows.append(value)
    return rows


def write_jsonl(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")


def write_jsonl_once(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Create an immutable JSONL result, allowing only byte-identical retries."""

    target = Path(path)
    payload = "".join(
        json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    ).encode("utf-8")
    if target.exists():
        if target.read_bytes() != payload:
            raise ContractError(f"refusing to overwrite changed formal result: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_value(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256_bytes(payload)


def _require_mapping(value: Any, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} must be a mapping")
    return value


def _positive_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ContractError(f"{label} must be a positive integer")
    return value


def validate_config(config: Mapping[str, Any]) -> None:
    if config.get("protocol_id") != PROTOCOL_ID:
        raise ContractError("protocol_id differs from the package")
    design = _require_mapping(config.get("design"), label="design")
    panels = _require_mapping(design.get("decision_panels"), label="decision_panels")
    expected_panels = {
        "mapping_direct",
        "response_direct",
        "history_direct",
        "neutral_specificity",
    }
    if set(panels) != expected_panels:
        raise ContractError("decision panel set differs")
    panel_counts = {
        name: _positive_int(
            _require_mapping(panels[name], label=f"panel {name}").get("records_per_root"),
            label=f"{name}.records_per_root",
        )
        for name in sorted(panels)
    }
    if set(panel_counts.values()) != {4}:
        raise ContractError("each registered decision panel must retain four rows per root")
    panel_total = sum(panel_counts[name] for name in sorted(panels))
    if panel_total != _positive_int(design.get("decisions_per_root"), label="decisions_per_root"):
        raise ContractError("panel rows do not sum to decisions_per_root")
    if design.get("unique_public_inputs_per_root") != 12:
        raise ContractError("root public-input repeat structure differs")

    splits = _require_mapping(design.get("splits"), label="splits")
    if set(splits) != {"preflight", "train", "dev", "confirmation"}:
        raise ContractError("split set differs")
    registered_splits = {
        "preflight": {"roots": 64, "seed": 2026082411},
        "train": {"roots": 2048, "seed": 2026082412},
        "dev": {"roots": 256, "seed": 2026082413},
        "confirmation": {"roots": 512, "seed": 2026082414},
    }
    split_seeds: set[int] = set()
    for split, raw in splits.items():
        entry = _require_mapping(raw, label=f"split {split}")
        _positive_int(entry.get("roots"), label=f"{split}.roots")
        seed = _positive_int(entry.get("seed"), label=f"{split}.seed")
        if {
            "roots": entry.get("roots"),
            "seed": seed,
        } != registered_splits[split]:
            raise ContractError(f"{split} formal root denominator or seed differs")
        if seed in split_seeds:
            raise ContractError("split generation seeds must be unique")
        split_seeds.add(seed)

    sources = _require_mapping(config.get("scientific_sources"), label="scientific_sources")
    if (
        sources.get("physics") != "visual_rule_baseline.core.step"
        or sources.get("renderer") != "visual_rule_baseline.renderer.render_png"
    ):
        raise ContractError("physics or renderer source differs")
    rule_schema = _require_mapping(sources.get("rule_schema"), label="rule_schema")
    if (
        rule_schema.get("switch_mapping") != ["same_color", "cross_color"]
        or rule_schema.get("door_response") != ["open_only", "toggle"]
        or rule_schema.get("model_visible_rule_id") is not False
    ):
        raise ContractError("typed rule schema differs")
    actions = tuple(sources.get("actions", ()))
    expected_actions = (
        "MOVE_UP",
        "MOVE_DOWN",
        "MOVE_LEFT",
        "MOVE_RIGHT",
        "INTERACT",
    )
    if actions != expected_actions:
        raise ContractError("canonical action order differs")
    inference = _require_mapping(config.get("inference"), label="inference")
    if tuple(inference.get("candidate_actions", ())) != expected_actions:
        raise ContractError("inference action order differs")

    recipes = _require_mapping(config.get("recipes"), label="recipes")
    expected_recipes = {
        "qwen_full",
        "qwen_rule_blind",
        "qwen_rule_shuffled",
        "qwen_history_blind",
        "qwen_visual_blind",
        "qwen_c3_composition",
        "compact_full",
    }
    if set(recipes) != expected_recipes:
        raise ContractError("training recipe set differs")
    training = _require_mapping(config.get("training"), label="training")
    seeds = training.get("seeds")
    if (
        not isinstance(seeds, list)
        or len(seeds) != 3
        or len(set(seeds)) != 3
        or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds)
    ):
        raise ContractError("training requires three unique integer seeds")
    if training.get("checkpoint_count") != len(recipes) * len(seeds):
        raise ContractError("checkpoint_count differs from recipes times seeds")
    if seeds != [2026082401, 2026082402, 2026082403]:
        raise ContractError("registered training seeds differ")
    if training.get("epochs") != 3 or training.get("global_effective_batch_size") != 32:
        raise ContractError("formal epoch or effective-batch contract differs")
    if training.get("early_stopping") is not False:
        raise ContractError("formal training must not early-stop")
    if training.get("expected_rule_records_per_root") != {
        "C0": 5,
        "C1": 3,
        "C2": 5,
        "C3": 3,
    }:
        raise ContractError("formal train rule-record composition differs")

    evaluation = _require_mapping(config.get("evaluation"), label="evaluation")
    if evaluation.get("primary_panel") != "mapping_direct":
        raise ContractError("mapping_direct must remain the primary panel")
    if evaluation.get("primary_recipe") != "qwen_full":
        raise ContractError("qwen_full must remain the primary recipe")
    if evaluation.get("primary_comparator") != "qwen_rule_blind":
        raise ContractError("qwen_rule_blind must remain the primary comparator")
    if (
        evaluation.get("bootstrap_replicates") != 10000
        or evaluation.get("confidence_level") != 0.95
    ):
        raise ContractError("registered uncertainty calculation differs")
    if config.get("stopping", {}).get("performance_never_stops_registered_arms") is not True:
        raise ContractError("performance must not stop registered arms")

    episode = _require_mapping(design.get("episode_panel"), label="episode_panel")
    if episode.get("name") != "response_episode" or episode.get("recipes") != ["qwen_full"]:
        raise ContractError("natural episode panel must evaluate qwen_full only")
    if episode.get("environment_always_uses_gold_rule") is not True:
        raise ContractError("episode environment must always use the gold rule")
    if tuple(episode.get("conditions", ())) != (
        "correct_rule",
        "paired_response_flipped_rule",
    ):
        raise ContractError("episode supplied-rule conditions differ")
    if (
        episode.get("goal")
        != "interact with each switch at least twice, finish with both doors open and reach the goal"
        or episode.get("scenarios_per_root") != 4
        or episode.get("action_cap") != 32
    ):
        raise ContractError("natural response episode goal/denominator differs")
    if tuple(design.get("blocking", ())) != (
        "target-door color",
        "mapping factor",
        "response factor",
        "gold interaction-versus-movement action class",
    ):
        raise ContractError("registered blocking factors differ")
    if tuple(design.get("randomized_nuisance_factors", ())) != (
        "D4 orientation",
        "barrier topology",
    ):
        raise ContractError("randomized nuisance-factor contract differs")
    randomization = _require_mapping(design.get("randomization"), label="randomization")
    if {
        key: randomization.get(key)
        for key in (
            "root_order_seed",
            "recipe_run_order_seed",
            "rule_shuffle_seed",
            "bootstrap_seed",
        )
    } != {
        "root_order_seed": 2026082421,
        "recipe_run_order_seed": 2026082422,
        "rule_shuffle_seed": 2026082423,
        "bootstrap_seed": 2026082424,
    }:
        raise ContractError("registered randomization seeds differ")

    public = _require_mapping(config.get("public_input"), label="public_input")
    if public.get("maximum_actions") != episode.get("action_cap"):
        raise ContractError("public history budget differs from episode cap")
    if public.get("rule_fields") != ["switch_mapping", "door_response"]:
        raise ContractError("public rule field whitelist differs")
    if public.get("goal_fields") != [
        "must_reach_goal",
        "minimum_switch_interactions",
        "exact_total_switch_interactions",
        "required_final_doors",
    ]:
        raise ContractError("public goal field whitelist differs")

    encoder = _require_mapping(config.get("encoder"), label="encoder")
    if encoder.get("pooled_shape") != [49, 768] or encoder.get("frozen") is not True:
        raise ContractError("encoder latent shape/freeze contract differs")
    projector = _require_mapping(config.get("projector"), label="projector")
    if (
        projector.get("patch_count") != 49
        or projector.get("latent_dim") != 768
        or projector.get("soft_tokens_per_frame") != 4
    ):
        raise ContractError("projector input/output contract differs")
    language = _require_mapping(config.get("language_model"), label="language_model")
    if {
        "model_id": language.get("model_id"),
        "revision": language.get("revision"),
        "text_hidden_size": language.get("text_hidden_size"),
        "num_hidden_layers": language.get("num_hidden_layers"),
        "full_attention_layers": language.get("full_attention_layers"),
        "thinking": language.get("thinking"),
    } != {
        "model_id": "Qwen/Qwen3.5-9B",
        "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "text_hidden_size": 4096,
        "num_hidden_layers": 32,
        "full_attention_layers": [3, 7, 11, 15, 19, 23, 27, 31],
        "thinking": False,
    } or any(
        language.get(field) is not True
        for field in ("base_weights_frozen", "token_embeddings_frozen", "lm_head_frozen")
    ):
        raise ContractError("registered language-model identity, architecture or scope differs")
    lora = _require_mapping(training.get("lora"), label="training.lora")
    if (
        lora.get("rank") != 16
        or lora.get("alpha") != 32
        or lora.get("dropout") != 0.05
        or lora.get("bias") != "none"
    ):
        raise ContractError("registered LoRA contract differs")

    expected_states = {
        "CONTRACT_INVALID",
        "VALID_RULE_IGNORED_OR_SHORTCUT",
        "VALID_QWEN_INTERFACE_FAILURE_COMPACT_POSITIVE",
        "VALID_MAPPING_ONLY_RESPONSE_FAILURE",
        "VALID_HISTORY_OR_VISUAL_BOTTLENECK",
        "VALID_DECISION_ONLY_ROLLOUT_FAILURE",
        "VALID_NEGATIVE_ACTION_INTERFACE",
        "VALID_INCONCLUSIVE",
        "QUALIFIED_STAGE2_DIRECT_RULE_ACTION",
    }
    if set(config.get("result_states", ())) != expected_states:
        raise ContractError("result-state set differs")

    composition = _require_mapping(
        evaluation.get("composition_challenge"), label="evaluation.composition_challenge"
    )
    if (
        composition.get("role") != "DIAGNOSTIC"
        or composition.get("blocks_qualification") is not False
    ):
        raise ContractError("composition challenge must remain non-blocking diagnostic evidence")

    adjudication = _require_mapping(evaluation.get("adjudication"), label="evaluation.adjudication")
    ci_rules = _require_mapping(adjudication.get("ci_rules"), label="adjudication.ci_rules")
    if ci_rules != {
        "positive_effect": {
            "pass": "ci95_lower_gt_0",
            "fail": "ci95_upper_lte_0",
            "otherwise": "INDETERMINATE",
        }
    }:
        raise ContractError("registered CI direction rule differs")
    criteria = adjudication.get("criteria")
    if not isinstance(criteria, list) or any(not isinstance(row, Mapping) for row in criteria):
        raise ContractError("adjudication criteria must be a list of mappings")
    expected_criteria = {
        "primary_mapping_rule_effect": "QUALIFYING",
        "response_rule": "QUALIFYING",
        "history_content": "QUALIFYING",
        "visual_content": "QUALIFYING",
        "correct_rule_alignment": "QUALIFYING",
        "neutral_specificity": "QUALIFYING",
        "natural_response_rollout": "QUALIFYING",
        "compact_headroom": "DIAGNOSTIC",
    }
    observed_criteria: dict[str, str] = {}
    allowed_source_kinds = {
        "primary_contrast",
        "recipe_contrast",
        "specificity_contrast",
        "paired_contrast",
    }
    for row in criteria:
        criterion_id = str(row.get("criterion_id", ""))
        source = _require_mapping(row.get("source"), label=f"criterion {criterion_id}.source")
        if criterion_id in observed_criteria or row.get("ci_rule") != "positive_effect":
            raise ContractError("adjudication criterion is duplicated or uses another CI rule")
        if (
            source.get("object") not in {"decision_score", "episode_score"}
            or source.get("kind") not in allowed_source_kinds
        ):
            raise ContractError("adjudication criterion source differs")
        observed_criteria[criterion_id] = str(row.get("role", ""))
    if observed_criteria != expected_criteria:
        raise ContractError("registered adjudication criteria or roles differ")
    expected_seed_offsets = {
        "primary_mapping_rule_effect": 0,
        "response_rule": 4,
        "history_content": 1,
        "visual_content": 2,
        "correct_rule_alignment": 3,
        "neutral_specificity": 20,
        "natural_response_rollout": 1,
        "compact_headroom": 5,
    }
    if evaluation.get("bootstrap_seed_offsets") != expected_seed_offsets:
        raise ContractError("registered bootstrap seed domains differ")

    priority = adjudication.get("state_priority")
    if not isinstance(priority, list) or not priority:
        raise ContractError("adjudication state priority is empty")
    if (
        priority[0].get("state") != "CONTRACT_INVALID"
        or priority[-1].get("state") != "QUALIFIED_STAGE2_DIRECT_RULE_ACTION"
    ):
        raise ContractError("adjudication priority endpoints differ")
    states_in_priority: set[str] = set()
    for index, raw_rule in enumerate(priority):
        rule = _require_mapping(raw_rule, label=f"state_priority[{index}]")
        state = str(rule.get("state", ""))
        if state not in expected_states:
            raise ContractError("state priority references an unregistered state")
        states_in_priority.add(state)
        when = _require_mapping(rule.get("when"), label=f"state_priority[{index}].when")
        if set(when) - {"contract", "all", "any"}:
            raise ContractError("state priority contains an unsupported condition")
        if "contract" in when and when["contract"] not in {"VALID", "INVALID"}:
            raise ContractError("state priority contract condition differs")
        for mode in ("all", "any"):
            if mode not in when:
                continue
            statuses = _require_mapping(when[mode], label=f"state_priority[{index}].{mode}")
            if not statuses or any(
                criterion not in expected_criteria
                or status not in {"PASS", "FAIL", "INDETERMINATE"}
                for criterion, status in statuses.items()
            ):
                raise ContractError("state priority criterion condition differs")
    if states_in_priority != expected_states:
        raise ContractError("state priority does not cover every registered result state")

    reporting = _require_mapping(config.get("reporting"), label="reporting")
    required_checks = reporting.get("required_validity_check_ids")
    expected_checks = {
        "scientific_source_identity",
        "split_isolation",
        "decision_pair_contracts",
        "causal_history_boundary",
        "public_private_firewall",
        "episode_gold_rule",
        "recipe_parameter_and_initialization",
        "freeze_before_confirmation",
        "fixed_denominator_and_root_first",
        "scorer_parity_and_finite",
        "protocol_deviation_free",
    }
    if (
        not isinstance(required_checks, list)
        or set(required_checks) != expected_checks
        or len(required_checks) != len(expected_checks)
    ):
        raise ContractError("registered validity-check IDs differ")
    required_artifacts = reporting.get("required_artifact_roles")
    if not isinstance(required_artifacts, list) or len(required_artifacts) != len(
        set(required_artifacts)
    ):
        raise ContractError("required artifact roles are missing or duplicated")
    claim_policy = _require_mapping(
        reporting.get("supported_claim_policy"), label="reporting.supported_claim_policy"
    )
    if set(claim_policy) != expected_states or any(
        value
        != ("scope.highest_claim" if state == "QUALIFIED_STAGE2_DIRECT_RULE_ACTION" else "none")
        for state, value in claim_policy.items()
    ):
        raise ContractError("state-to-claim policy differs")
    if sha256_value(dict(config)) != _CANONICAL_CONFIG_SHA256:
        raise ContractError("config differs from the canonical Stage 2 semantic digest")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    source = canonical_config_path() if path is None else Path(path)
    value = read_json(source)
    if not isinstance(value, dict):
        raise ContractError("experiment config must be a JSON object")
    validate_config(value)
    return value


def config_sha256(path: str | Path | None = None) -> str:
    source = canonical_config_path() if path is None else Path(path)
    config = load_config(source)
    return sha256_value(config)


def registered_checkpoint_keys(config: Mapping[str, Any]) -> tuple[str, ...]:
    recipes = sorted(_require_mapping(config.get("recipes"), label="recipes"))
    seeds = tuple(_require_mapping(config.get("training"), label="training")["seeds"])
    return tuple(f"{recipe}__seed_{seed}" for recipe in recipes for seed in seeds)


def registered_run_order(config: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the registered deterministic 21-cell submission order."""

    cells = list(registered_checkpoint_keys(config))
    random.Random(int(config["design"]["randomization"]["recipe_run_order_seed"])).shuffle(cells)
    return tuple(cells)


__all__ = [
    "ContractError",
    "canonical_config_path",
    "config_sha256",
    "experiment_root",
    "load_config",
    "read_json",
    "read_jsonl",
    "registered_checkpoint_keys",
    "registered_run_order",
    "sha256_bytes",
    "sha256_file",
    "sha256_value",
    "validate_config",
    "write_json",
    "write_json_once",
    "write_jsonl",
    "write_jsonl_once",
]
