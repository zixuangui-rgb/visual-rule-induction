"""Fixed-denominator, root-clustered scoring and concise report generation."""

from __future__ import annotations

from collections import Counter, defaultdict
import random
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

from visual_rule_baseline.evaluation import parse_next_state_completion
from visual_rule_baseline.scoring import RulePanelScore, score_rule_panel, try_parse_rule

from .common import ContractError, load_json, read_jsonl, sha256_value, write_json
from .config import config_sha256, load_config
from .data import audit_confirmation_data
from .identity import reject_persisted_credentials, validate_runtime_binding
from .inference import RESPONSE_FIELDS
from .rule_use import audit_rule_use_panel


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ContractError("cannot take a quantile of an empty sample")
    location = (len(ordered) - 1) * probability
    lower = int(location)
    upper = min(lower + 1, len(ordered) - 1)
    weight = location - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _cluster_interval(
    values: Mapping[str, float], *, iterations: int, confidence: float, seed: int
) -> dict[str, Any]:
    roots = sorted(values)
    if not roots:
        raise ContractError("root-cluster bootstrap has no roots")
    rng = random.Random(seed)
    boot = [
        mean(values[rng.choice(roots)] for _ in roots) for _ in range(iterations)
    ]
    alpha = (1.0 - confidence) / 2.0
    return {
        "estimate": mean(values.values()),
        "lower": _quantile(boot, alpha),
        "upper": _quantile(boot, 1.0 - alpha),
        "confidence_level": confidence,
        "resamples": iterations,
        "independent_roots": len(roots),
    }


def _score_panel(
    labels: Sequence[Mapping[str, Any]], responses: Sequence[Mapping[str, Any]]
) -> RulePanelScore:
    expected = len(labels)
    if len(responses) != expected:
        raise ContractError(
            f"inference is incomplete: expected {expected} response rows, got {len(responses)}"
        )
    response_ids = {row.get("episode_id") for row in responses}
    label_ids = {row.get("episode_id") for row in labels}
    if len(response_ids) != len(responses) or response_ids != label_ids:
        raise ContractError("response IDs differ from the fixed scoring denominator")
    return score_rule_panel(
        prediction_rows=responses,
        label_rows=labels,
        expected_denominator=expected,
        require_complete_groups=True,
    )


def _root_values(score: RulePanelScore, field: str = "exact") -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in score.per_episode:
        grouped[row.root_family_id].append(float(bool(getattr(row, field))))
    if any(len(values) != 4 for values in grouped.values()):
        raise ContractError("a scored root does not contain four paired rules")
    return {root: mean(values) for root, values in grouped.items()}


def _paired_root_delta(
    left: RulePanelScore, right: RulePanelScore
) -> dict[str, float]:
    left_rows = {row.episode_id: row for row in left.per_episode}
    right_rows = {row.episode_id: row for row in right.per_episode}
    if set(left_rows) != set(right_rows):
        raise ContractError("paired panels do not share episode IDs")
    grouped: dict[str, list[float]] = defaultdict(list)
    for episode_id in sorted(left_rows):
        lhs, rhs = left_rows[episode_id], right_rows[episode_id]
        if lhs.root_family_id != rhs.root_family_id:
            raise ContractError("paired panels disagree on root identity")
        grouped[lhs.root_family_id].append(float(lhs.exact) - float(rhs.exact))
    return {root: mean(values) for root, values in grouped.items()}


def _history_pair_metrics(
    labels: Sequence[Mapping[str, Any]], responses: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    response_by_episode = {str(row["episode_id"]): row for row in responses}
    by_root: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for label in labels:
        by_root[str(label["root_family_id"])][str(label["config_id"])] = label
    definitions = {
        "mapping": (("C0", "C2"), ("C1", "C3")),
        "response": (("C0", "C1"), ("C2", "C3")),
    }
    result: dict[str, Any] = {}
    for field, pairs in definitions.items():
        total = sensitive = preserved = localized = jointly_correct = 0
        for members in by_root.values():
            if set(members) != {"C0", "C1", "C2", "C3"}:
                raise ContractError("history-pair root lacks C0-C3")
            for left_id, right_id in pairs:
                left_label, right_label = members[left_id], members[right_id]
                left = try_parse_rule(
                    response_by_episode[str(left_label["episode_id"])].get("answer_text")
                )
                right = try_parse_rule(
                    response_by_episode[str(right_label["episode_id"])].get("answer_text")
                )
                total += 1
                if left.rule is not None and right.rule is not None:
                    key = "switch_mapping" if field == "mapping" else "door_response"
                    stable_key = "door_response" if field == "mapping" else "switch_mapping"
                    changed = left.rule[key] != right.rule[key]
                    stable = left.rule[stable_key] == right.rule[stable_key]
                    sensitive += int(changed)
                    preserved += int(stable)
                    localized += int(changed and stable)
                    jointly_correct += int(
                        left.rule == left_label["target"]
                        and right.rule == right_label["target"]
                    )
        result[field] = {
            "paired_histories": total,
            "prediction_sensitivity": sensitive / total,
            "unchanged_field_preservation": preserved / total,
            "localized_change": localized / total,
            "joint_pair_correct": jointly_correct / total,
        }
    return result


def _rule_use_intervention_metrics(
    labels: Sequence[Mapping[str, Any]],
    responses: Sequence[Mapping[str, Any]],
    *,
    iterations: int,
    confidence: float,
    seed: int,
) -> dict[str, Any]:
    response_by_id = {str(row["request_id"]): row for row in responses}
    label_by_key: dict[tuple[str, int, str], Mapping[str, Any]] = {}
    for label in labels:
        key = (
            str(label["source_episode_id"]),
            int(label["probe_index"]),
            str(label["context"]),
        )
        if key in label_by_key:
            raise ContractError("duplicate rule-use intervention label")
        label_by_key[key] = label
    definitions = {
        "mapping": (0, "flip_mapping_rule"),
        "response": (1, "flip_response_rule"),
    }
    result: dict[str, Any] = {}
    sources = sorted({key[0] for key in label_by_key})
    for offset, (field, (probe, intervention)) in enumerate(definitions.items()):
        by_root: dict[str, list[float]] = defaultdict(list)
        output_change = 0
        pair_count = 0
        for source_episode in sources:
            oracle_label = label_by_key[(source_episode, probe, "oracle_rule")]
            intervention_label = label_by_key[(source_episode, probe, intervention)]
            parsed: list[dict[str, Any] | None] = []
            correct: list[bool] = []
            for label in (oracle_label, intervention_label):
                response = response_by_id[str(label["request_id"])]
                try:
                    state = parse_next_state_completion(
                        response.get("answer_text", response.get("raw_text"))
                    )
                except ValueError:
                    state = None
                parsed.append(state)
                correct.append(
                    state is not None
                    and state == label["expected_under_supplied_rule"]
                )
            changed = parsed[0] is not None and parsed[1] is not None and parsed[0] != parsed[1]
            consistent = all(correct) and changed
            root = str(oracle_label["root_family_id"])
            by_root[root].append(float(consistent))
            output_change += int(changed)
            pair_count += 1
        root_values = {root: mean(values) for root, values in by_root.items()}
        result[field] = {
            "paired_interventions": pair_count,
            "output_change_rate": output_change / pair_count,
            "joint_supplied_rule_consistency": sum(
                sum(values) for values in by_root.values()
            )
            / pair_count,
            "root_cluster_interval": _cluster_interval(
                root_values,
                iterations=iterations,
                confidence=confidence,
                seed=seed + offset,
            ),
        }
    return result


def _score_rule_use(
    responses: Sequence[Mapping[str, Any]],
    labels: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score next-state outputs without assuming a model-specific reasoning mode."""

    response_by_id = {str(row["request_id"]): row for row in responses}
    label_by_id = {str(row["request_id"]): row for row in labels}
    if len(response_by_id) != len(responses) or len(label_by_id) != len(labels):
        raise ContractError("rule-use rows contain duplicate request IDs")
    if set(response_by_id) != set(label_by_id):
        raise ContractError("rule-use responses differ from the fixed denominator")
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    errors: dict[str, Counter[str]] = defaultdict(Counter)
    for request_id, label in label_by_id.items():
        context = str(label["context"])
        counts[context]["denominator"] += 1
        if context == "predicted_rule" and label.get("main_prediction_valid") is not True:
            errors[context]["invalid_main_rule_prediction"] += 1
            continue
        response = response_by_id[request_id]
        expected_identity = label.get("expected_model_identity")
        if not isinstance(expected_identity, Mapping):
            raise ContractError("rule-use label lacks source model identity")
        if any(response.get(key) != value for key, value in expected_identity.items()):
            raise ContractError("rule-use response model identity differs from its source")
        try:
            parsed = parse_next_state_completion(response.get("answer_text"))
        except ValueError as exc:
            errors[context][str(exc)] += 1
            continue
        counts[context]["parse"] += 1
        counts[context]["true_rule_utility"] += int(
            parsed == label["expected_under_true_rule"]
        )
        supplied = label["expected_under_supplied_rule"]
        if supplied is not None:
            counts[context]["supplied_rule_denominator"] += 1
            counts[context]["supplied_rule_follow"] += int(parsed == supplied)
    contexts: dict[str, Any] = {}
    for context in sorted(counts):
        values = counts[context]
        denominator = values["denominator"]
        supplied_denominator = values["supplied_rule_denominator"]
        contexts[context] = {
            "denominator": denominator,
            "parse_rate": values["parse"] / denominator,
            "true_rule_utility": values["true_rule_utility"] / denominator,
            "supplied_rule_denominator": supplied_denominator,
            "supplied_rule_follow": (
                values["supplied_rule_follow"] / supplied_denominator
                if supplied_denominator
                else None
            ),
            "parser_errors": dict(sorted(errors[context].items())),
        }
    return {
        "contexts": contexts,
        "fixed_total_requests": len(labels),
        "independent_root_families": len(
            {str(row["root_family_id"]) for row in labels}
        ),
        "uncertainty_note": (
            "Requests, contexts, probes, and episodes sharing a root family "
            "are not independent replicates."
        ),
    }


def _validate_response_identity(
    responses: Sequence[Mapping[str, Any]],
    *,
    labels: Sequence[Mapping[str, Any]],
    panel: str,
    condition_role: str,
    binding: Mapping[str, Any],
    config: Mapping[str, Any],
    allow_mock: bool,
) -> dict[str, str]:
    key = "request_id" if panel == "rule_use" else "episode_id"
    label_by_key = {str(row[key]): row for row in labels}
    if len(label_by_key) != len(labels):
        raise ContractError("labels contain duplicate response identities")
    response_keys = [row.get(key) for row in responses]
    if (
        any(not isinstance(value, str) or not value for value in response_keys)
        or
        len(responses) != len(labels)
        or len(set(response_keys)) != len(response_keys)
        or set(response_keys) != set(label_by_key)
    ):
        raise ContractError("responses do not exactly cover the fixed denominator")
    conditions = binding.get("conditions")
    if not isinstance(conditions, Mapping) or not isinstance(
        conditions.get(condition_role), Mapping
    ):
        raise ContractError("runtime binding lacks response condition")
    condition_binding = conditions[condition_role]
    backend = condition_binding.get("backend")
    if not isinstance(backend, Mapping):
        raise ContractError("runtime binding condition lacks backend")
    expected_identity = {
        "backend_id": backend.get("id"),
        "backend_sha256": condition_binding.get("backend_sha256"),
        "model_identity_sha256": condition_binding.get("identity_sha256"),
        "inference_interface_sha256": condition_binding.get(
            "inference_interface_sha256"
        ),
        "generation_profile_sha256": binding.get("generation_profile_sha256"),
    }
    if not isinstance(expected_identity["backend_id"], str) or not expected_identity[
        "backend_id"
    ]:
        raise ContractError("runtime binding has no backend identity")
    for field, value in expected_identity.items():
        if field != "backend_id" and not _is_sha256(value):
            raise ContractError(f"runtime binding has invalid {field}")
    for row in responses:
        if set(row) != RESPONSE_FIELDS:
            raise ContractError("response fields differ from the exact schema")
        response_key = row.get(key)
        if not isinstance(response_key, str) or response_key not in label_by_key:
            raise ContractError("response identity is outside the registered panel")
        label = label_by_key[response_key]
        if (
            row.get("request_id") != label.get("request_id")
            or row.get("episode_id")
            != (
                label.get("request_id")
                if panel == "rule_use"
                else label.get("episode_id")
            )
            or row.get("panel") != panel
            or row.get("input_sha256") != label.get("input_sha256")
            or row.get("observed_input_sha256") != label.get("input_sha256")
        ):
            raise ContractError("response request/panel/input identity differs")
        if allow_mock:
            if row.get("mock") is not True or row.get("evidence_eligible") is not False:
                raise ContractError("allow_mock accepts only explicitly ineligible mock rows")
        elif row.get("mock") is not False or row.get("evidence_eligible") is not True:
            raise ContractError("formal response is mock or not evidence eligible")
        if row.get("schema_version") != "rgb-model-confirmation-response-v1":
            raise ContractError("response schema version differs")
        if row.get("condition_role") != condition_role:
            raise ContractError("response condition differs from its registered role")
        if not isinstance(row.get("raw_text"), str) or not isinstance(
            row.get("answer_text"), str
        ):
            raise ContractError("response raw_text/answer_text must be text")
        reject_persisted_credentials(
            row.get("backend_metadata"), location="response.backend_metadata"
        )
        expected_tokens = int(
            config["inference_contract"][
                "max_output_tokens_rule_use"
                if panel == "rule_use"
                else "max_output_tokens_rule"
            ]
        )
        if row.get("max_output_tokens") != expected_tokens:
            raise ContractError("response output-token budget differs from protocol")
        expected_images = label.get("expected_image_count")
        if (
            not isinstance(expected_images, int)
            or isinstance(expected_images, bool)
            or not isinstance(row.get("expected_image_count"), int)
            or isinstance(row.get("expected_image_count"), bool)
            or not isinstance(row.get("observed_image_count"), int)
            or isinstance(row.get("observed_image_count"), bool)
            or row.get("expected_image_count") != expected_images
            or row.get("observed_image_count") != expected_images
        ):
            raise ContractError("response image count differs from registered request")
        expected_prompt = (
            {"rule_use": config["prompts"]["sha256"]["rule_use"]}
            if panel == "rule_use"
            else {
                "visual": config["prompts"]["sha256"]["visual"],
                "rule_inference": config["prompts"]["sha256"]["rule_inference"],
            }
        )
        if row.get("prompt_components_sha256") != expected_prompt:
            raise ContractError("response prompt identity differs from protocol")
        expected_visual = (
            None if panel == "rule_use" else config["visual_interface"]["condition_id"]
        )
        if row.get("visual_condition_id") != expected_visual:
            raise ContractError("response visual condition differs from protocol")
        if any(row.get(field) != value for field, value in expected_identity.items()):
            raise ContractError("response runtime identity differs from binding")
    return {key: str(value) for key, value in expected_identity.items()}


def score_experiment(
    *,
    dataset_root: str | Path,
    responses_root: str | Path,
    runtime_binding_path: str | Path,
    output_json: str | Path,
    output_markdown: str | Path,
    allow_smoke: bool = False,
    allow_mock: bool = False,
) -> dict[str, Any]:
    config = load_config()
    data_root = Path(dataset_root).expanduser().resolve()
    response_root = Path(responses_root).expanduser().resolve()
    binding = load_json(runtime_binding_path)
    summary = load_json(data_root / "dataset_summary.json")
    formal = summary.get("formal") is True
    if not formal and not allow_smoke:
        raise ContractError("formal scoring refuses a smoke dataset")
    if allow_mock and (formal or not allow_smoke):
        raise ContractError("mock scoring is allowed only for an explicit smoke run")
    audit = audit_confirmation_data(data_root)
    if not isinstance(binding, Mapping):
        raise ContractError("runtime binding is malformed")
    validate_runtime_binding(binding)
    if summary.get("runtime_binding_sha256") != binding.get("binding_sha256"):
        raise ContractError("dataset and scoring runtime bindings differ")
    if summary.get("source_index_sha256") != binding.get("source_index_sha256"):
        raise ContractError("dataset and binding source-index identities differ")
    if summary.get("source_index_content_sha256") != binding.get(
        "source_index_content_sha256"
    ):
        raise ContractError("dataset and binding source-index contents differ")
    if (
        binding.get("experiment_config_sha256") != config_sha256(config)
        or summary.get("experiment_config_sha256") != config_sha256(config)
        or binding.get("prompt_sha256") != config["prompts"]["sha256"]
        or binding.get("visual_condition_id")
        != config["visual_interface"]["condition_id"]
        or binding.get("required_selection_before_data") is not True
    ):
        raise ContractError("binding/data scientific config differs from this package")
    panels: dict[str, dict[str, RulePanelScore]] = defaultdict(dict)
    observed_identities: dict[str, dict[str, str]] = {}
    rule_panels = (
        "fresh_main",
        "visual_ood",
        "final_frame_only",
        "empty_visual_evidence",
    )
    for panel in rule_panels:
        labels = read_jsonl(data_root / "scorer_only" / f"{panel}.jsonl")
        for condition_role in config["panels"][panel]["conditions"]:
            response_path = response_root / f"{panel}__{condition_role}.jsonl"
            responses = read_jsonl(response_path)
            identity = _validate_response_identity(
                responses,
                labels=labels,
                panel=panel,
                condition_role=condition_role,
                binding=binding,
                config=config,
                allow_mock=allow_mock,
            )
            if condition_role in observed_identities and observed_identities[
                condition_role
            ] != identity:
                raise ContractError("one condition mixes runtime identities across panels")
            observed_identities[condition_role] = identity
            panels[panel][condition_role] = _score_panel(labels, responses)

    boot = config["analysis"]["bootstrap"]
    iterations = int(boot["resamples"])
    confidence = float(boot["confidence_level"])
    seed = int(boot["seed"])
    primary_values = _root_values(panels["fresh_main"]["candidate_model"])
    source_snapshot = load_json(
        data_root / "scorer_only" / "source_overlap_index.snapshot.json"
    )
    results: dict[str, Any] = {
        "protocol_id": config["protocol_id"],
        "run_complete": True,
        "formal": formal,
        "evidence_eligible": formal and not allow_mock,
        "performance_gate": None,
        "runtime_binding_sha256": binding["binding_sha256"],
        "provenance": {
            "conditions": {
                role: {
                    "identity": binding["conditions"][role]["identity"],
                    "identity_sha256": binding["conditions"][role][
                        "identity_sha256"
                    ],
                    "inference_interface_sha256": binding["conditions"][role][
                        "inference_interface_sha256"
                    ],
                    "backend_id": binding["conditions"][role]["backend"]["id"],
                    "backend_sha256": binding["conditions"][role][
                        "backend_sha256"
                    ],
                    "identity_receipt_present": binding["conditions"][role].get(
                        "identity_receipt_sha256"
                    )
                    is not None,
                }
                for role in ("candidate_model", "reference_model")
            },
            "generation_profile_sha256": binding["generation_profile_sha256"],
            "source_index_episode_count": source_snapshot["episode_count"],
            "source_index_manifest_count": len(source_snapshot["manifests"]),
            "source_training_receipt_present": binding.get(
                "source_training_receipt_sha256"
            )
            is not None,
            "source_data_complete_attested": binding.get(
                "source_data_complete_attested"
            )
            is True,
            "source_index_live_rebuilt_at_binding": True,
            "machine_verified_training_lineage": False,
            "runtime_identity_assurance": "executor_attested",
            "freshness_claim_boundary": (
                "Freshness is machine-checked relative to the indexed source data; "
                "the claim that those sources exhaust everything seen during candidate "
                "training/selection remains conditioned on the executor attestation."
            ),
        },
        "data_audit": audit,
        "primary": {
            "name": config["analysis"]["primary_estimand"],
            **_cluster_interval(
                primary_values,
                iterations=iterations,
                confidence=confidence,
                seed=seed,
            ),
        },
        "panels": {
            panel: {
                model: score.to_dict(include_per_episode=False)
                for model, score in models.items()
            }
            for panel, models in panels.items()
        },
    }
    if "reference_model" in panels["fresh_main"]:
        results["paired_candidate_minus_reference_fresh_main"] = _cluster_interval(
            _paired_root_delta(
                panels["fresh_main"]["candidate_model"],
                panels["fresh_main"]["reference_model"],
            ),
            iterations=iterations,
            confidence=confidence,
            seed=seed + 1,
        )
    results["paired_visual_ood_minus_main"] = _cluster_interval(
        _paired_root_delta(
            panels["visual_ood"]["candidate_model"],
            _subset_score(
                panels["fresh_main"]["candidate_model"],
                {
                    row.episode_id
                    for row in panels["visual_ood"]["candidate_model"].per_episode
                },
            ),
        ),
        iterations=iterations,
        confidence=confidence,
        seed=seed + 2,
    )
    main_labels = read_jsonl(data_root / "scorer_only" / "fresh_main.jsonl")
    main_responses = read_jsonl(
        response_root / "fresh_main__candidate_model.jsonl"
    )
    history_roots = set(
        load_json(data_root / "scorer_only" / "subsets.json")[
            "history_diagnostic_roots"
        ]
    )
    history_labels = [row for row in main_labels if row["root_family_id"] in history_roots]
    history_episodes = {row["episode_id"] for row in history_labels}
    history_responses = [row for row in main_responses if row["episode_id"] in history_episodes]
    results["matched_history"] = _history_pair_metrics(history_labels, history_responses)

    rule_use_labels_path = data_root / "scorer_only" / "rule_use.jsonl"
    rule_use_responses_path = response_root / "rule_use__candidate_model.jsonl"
    if rule_use_labels_path.is_file() and rule_use_responses_path.is_file():
        rule_use_audit = audit_rule_use_panel(
            source_labels_path=data_root / "scorer_only" / "rule_use_sources.jsonl",
            main_candidate_responses_path=response_root
            / "fresh_main__candidate_model.jsonl",
            public_path=data_root / "public" / "rule_use.jsonl",
            private_path=rule_use_labels_path,
            formal=formal,
        )
        rule_labels = read_jsonl(rule_use_labels_path)
        rule_responses = read_jsonl(rule_use_responses_path)
        if len(rule_labels) != len(rule_responses):
            raise ContractError("rule-use inference is incomplete")
        rule_use_identity = _validate_response_identity(
            rule_responses,
            labels=rule_labels,
            panel="rule_use",
            condition_role="candidate_model",
            binding=binding,
            config=config,
            allow_mock=allow_mock,
        )
        if rule_use_identity != observed_identities.get("candidate_model"):
            raise ContractError("rule-use runtime identity differs from rule inference")
        results["rule_use"] = _score_rule_use(rule_responses, rule_labels)
        results["rule_use"]["audit"] = rule_use_audit
        results["rule_use"]["intervention_consistency"] = (
            _rule_use_intervention_metrics(
                rule_labels,
                rule_responses,
                iterations=iterations,
                confidence=confidence,
                seed=seed + 10,
            )
        )
        results["rule_use"]["no_rule_note"] = (
            "No supplied rule makes the hidden next state non-identifiable; "
            "true-rule utility there is label agreement/default behavior, not "
            "a uniquely solvable accuracy task."
        )
    else:
        raise ContractError("rule-use labels/responses are required for the complete report")

    write_json(output_json, results)
    markdown = render_markdown_report(results)
    destination = Path(output_markdown)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(markdown, encoding="utf-8")
    return results


def _subset_score(score: RulePanelScore, episode_ids: set[str]) -> RulePanelScore:
    """Return a scoring-compatible view restricted to a paired subset."""

    selected = tuple(row for row in score.per_episode if row.episode_id in episode_ids)
    if len(selected) != len(episode_ids):
        raise ContractError("main panel does not cover the OOD paired subset")
    # Only per_episode is consumed by paired-root delta. Re-score-like fields are
    # copied to avoid a second parse path; they are not reported from this view.
    return RulePanelScore(
        denominator=len(selected),
        condition=score.condition,
        seed=score.seed,
        parse_count=sum(row.parse_valid for row in selected),
        exact_count=sum(row.exact for row in selected),
        switch_mapping_correct=sum(row.switch_mapping_correct for row in selected),
        door_response_correct=sum(row.door_response_correct for row in selected),
        confusion_matrix=score.confusion_matrix,
        field_confusion=score.field_confusion,
        prediction_distribution=score.prediction_distribution,
        parser_errors=score.parser_errors,
        per_episode=selected,
    )


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100.0 * value:.1f}%"


def render_markdown_report(results: Mapping[str, Any]) -> str:
    primary = results["primary"]
    provenance = results["provenance"]
    candidate = provenance["conditions"]["candidate_model"]
    reference = provenance["conditions"]["reference_model"]
    candidate_name = candidate["identity"].get(
        "display_name", candidate["identity_sha256"][:12]
    )
    reference_name = reference["identity"].get(
        "display_name", reference["identity_sha256"][:12]
    )
    lines = [
        "# Switch-Door RGB 模型新鲜数据确认实验报告",
        "",
    ]
    if results.get("evidence_eligible") is not True:
        lines.extend(
            [
                "> **仅限链路自检：这是 smoke/mock 报告，不是实验性能证据。**",
                "",
            ]
        )
    lines.extend(
        [
        "本报告由固定分母评分器生成。低分不会中止流程，也不会被隐藏。",
        "",
        "## 数据与运行身份边界",
        "",
        f"- Candidate：`{candidate_name}`；identity `{candidate['identity_sha256']}`；"
        f"backend `{candidate['backend_id']}`。",
        f"- Reference：`{reference_name}`；identity `{reference['identity_sha256']}`；"
        f"backend `{reference['backend_id']}`。",
        f"- Shared generation profile：`{provenance['generation_profile_sha256']}`。",
        "- Runtime identity assurance：`executor_attested`。scorer 能验证响应与运行前声明一致，"
        "但不能脱离可信 backend 独立证明实际加载的 checkpoint。",
        f"- Source index：{provenance['source_index_episode_count']} 条 episode，"
        f"{provenance['source_index_manifest_count']} 个 manifest；绑定时已从声明 roots 现场重建。",
        f"- Training receipt：{'已提供' if provenance['source_training_receipt_present'] else '未提供'}。",
        "- 新鲜性结论是“相对已索引 source 为零重叠”；source 是否穷尽 candidate 训练、"
        "选择与旧评测见过的全部数据，仍以执行者的完整性声明为条件，不是机器完备的训练 lineage 证明。",
        "",
        "## 主要结果",
        "",
        f"- 新鲜主集 root-macro exact：{_pct(primary['estimate'])}（"
        f"{int(primary['confidence_level'] * 100)}% root-cluster bootstrap CI: "
        f"{_pct(primary['lower'])}–{_pct(primary['upper'])}；"
        f"{primary['independent_roots']} 个独立 root）",
        "",
        "## 各条件",
        "",
        "| 条件 | 模型 | exact / 原标签一致率* | mapping | response | parse |",
        "|---|---|---:|---:|---:|---:|",
        ]
    )
    for panel, models in results["panels"].items():
        for model, metrics in models.items():
            lines.append(
                "| "
                + " | ".join(
                    [
                        panel,
                        model,
                        _pct(metrics["rule_exact"]),
                        _pct(metrics["switch_mapping_accuracy"]),
                        _pct(metrics["door_response_accuracy"]),
                        _pct(metrics["parse_rate"]),
                    ]
                )
                + " |"
            )
    lines.extend(
        [
            "",
            "## 配对诊断",
            "",
            f"- Candidate − reference（新鲜主集）：{_pct(results['paired_candidate_minus_reference_fresh_main']['estimate'])}",
            f"- 视觉 OOD − 原图（同 root）：{_pct(results['paired_visual_ood_minus_main']['estimate'])}",
            f"- mapping 匹配历史成对全对：{_pct(results['matched_history']['mapping']['joint_pair_correct'])}",
            f"- response 匹配历史成对全对：{_pct(results['matched_history']['response']['joint_pair_correct'])}",
            f"- mapping 干预成对一致：{_pct(results['rule_use']['intervention_consistency']['mapping']['joint_supplied_rule_consistency'])}",
            f"- response 干预成对一致：{_pct(results['rule_use']['intervention_consistency']['response']['joint_supplied_rule_consistency'])}",
            "",
            "## 规则使用",
            "",
            "| 上下文 | true-rule utility | supplied-rule follow | parse |",
            "|---|---:|---:|---:|",
        ]
    )
    for context, metrics in results["rule_use"]["contexts"].items():
        lines.append(
            f"| {context} | {_pct(metrics['true_rule_utility'])} | "
            f"{_pct(metrics['supplied_rule_follow'])} | {_pct(metrics['parse_rate'])} |"
        )
    lines.extend(
        [
            "",
            "## 结论边界",
            "",
            "这些结果只回答固定 Switch-Door DSL 中，运行前冻结的 candidate 是否能从 RGB 动态历史识别并使用规则。",
            "它们不直接证明 ARC-AGI-3 泛化、开放式程序归纳、长程规划或 JEPA 的必要性。",
            "所有次要区间均为描述性结果。",
            "percentile bootstrap 是对已观察 root 的经验重采样；全对时区间可能退化为 100%–100%，这不表示总体泛化概率没有不确定性。",
            "final-frame-only 与 empty-evidence 的 exact 只是与原隐藏标签的一致率；这些输入本身不能唯一识别规则。",
            "no-rule 的 true-rule utility 同样只是与隐藏后果的一致率，不是可解任务准确率。",
            "",
        ]
    )
    return "\n".join(lines)
