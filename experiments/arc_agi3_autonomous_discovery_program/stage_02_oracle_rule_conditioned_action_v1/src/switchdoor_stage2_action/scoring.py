"""Root-first scoring for fixed decisions and natural response episodes."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from visual_rule_baseline.core import Action, RuleConfig, WorldSpec
from visual_rule_baseline.renderer import render_png

from . import PROTOCOL_ID
from .config import ContractError, sha256_bytes, sha256_value
from .contracts import CANONICAL_ACTIONS, GoalSpec
from .data import DecisionRecord, EpisodeScenario
from .planning import public_statuses, replay_task, response_flip, task_success


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ContractError("cannot average an empty sequence")
    if any(not math.isfinite(float(value)) for value in values):
        raise ContractError("aggregate contains a non-finite value")
    return sum(float(value) for value in values) / len(values)


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ContractError("cannot take an empty quantile")
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _distribution_summary(values: Sequence[float]) -> dict[str, float | int]:
    if not values:
        raise ContractError("cannot summarize an empty distribution")
    return {
        "count": len(values),
        "mean": _mean(values),
        "minimum": min(float(value) for value in values),
        "q25": _quantile(values, 0.25),
        "median": _quantile(values, 0.5),
        "q75": _quantile(values, 0.75),
        "maximum": max(float(value) for value in values),
    }


def paired_root_bootstrap(
    left: Mapping[str, float],
    right: Mapping[str, float],
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    """Bootstrap independent roots while retaining every within-root repeat."""

    if set(left) != set(right) or not left:
        raise ContractError("paired bootstrap root sets differ or are empty")
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates <= 0:
        raise ContractError("bootstrap replicate count must be positive")
    roots = sorted(left)
    deltas = [float(left[root]) - float(right[root]) for root in roots]
    rng = random.Random(seed)
    draws = [_mean([deltas[rng.randrange(len(deltas))] for _ in roots]) for _ in range(replicates)]
    return {
        "estimate": _mean(deltas),
        "ci95": [_quantile(draws, 0.025), _quantile(draws, 0.975)],
        "roots": len(roots),
        "replicates": replicates,
        "seed": seed,
    }


def _softmax(scores: Mapping[str, float]) -> dict[str, float]:
    maximum = max(scores.values())
    exponentials = {action: math.exp(value - maximum) for action, value in scores.items()}
    denominator = sum(exponentials.values())
    return {action: exponentials[action] / denominator for action in CANONICAL_ACTIONS}


def _valid_prediction(row: Mapping[str, Any] | None) -> tuple[str | None, dict[str, float] | None]:
    if row is None or row.get("status", "OK") != "OK":
        return None, None
    raw = row.get("candidate_log_scores")
    if not isinstance(raw, Mapping) or set(raw) != set(CANONICAL_ACTIONS):
        return None, None
    try:
        scores = {action: float(raw[action]) for action in CANONICAL_ACTIONS}
    except (TypeError, ValueError):
        return None, None
    if any(not math.isfinite(value) for value in scores.values()):
        return None, None
    predicted = max(
        CANONICAL_ACTIONS, key=lambda action: (scores[action], -CANONICAL_ACTIONS.index(action))
    )
    if row.get("predicted_action") != predicted:
        return None, None
    return predicted, _softmax(scores)


def score_decisions(
    labels: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    *,
    split: str = "confirmation",
) -> dict[str, Any]:
    """Score the complete recipe/seed grid; missing rows stay incorrect."""

    recipes = tuple(sorted(config["recipes"]))
    seeds = tuple(int(seed) for seed in config["training"]["seeds"])
    actions = tuple(config["scientific_sources"]["actions"])
    if actions != CANONICAL_ACTIONS:
        raise ContractError("config action order differs from scorer")

    label_index: dict[str, Mapping[str, Any]] = {}
    record_index: dict[str, DecisionRecord] = {}
    records_by_root: dict[str, list[DecisionRecord]] = defaultdict(list)
    pairs: dict[tuple[str, str], list[str]] = defaultdict(list)
    for raw_label in labels:
        if raw_label.get("split") != split:
            continue
        record = DecisionRecord.from_private_dict(
            raw_label,
            max_actions=int(config["public_input"]["maximum_actions"]),
        )
        label = record.to_private_dict()
        sample_id = str(label.get("sample_id", ""))
        if not sample_id or sample_id in label_index:
            raise ContractError("decision labels have a missing or duplicate sample_id")
        panel = str(label.get("panel", ""))
        if panel not in config["design"]["decision_panels"]:
            raise ContractError(f"unregistered decision panel: {panel}")
        optimal = label.get("optimal_actions")
        if not isinstance(optimal, list) or len(optimal) != 1 or optimal[0] not in actions:
            raise ContractError("formal decision label is not one unique canonical action")
        label_index[sample_id] = label
        record_index[sample_id] = record
        records_by_root[record.root_id].append(record)
        pairs[(panel, str(label.get("pair_id", "")))].append(sample_id)
    expected_labels = int(config["design"]["splits"][split]["roots"]) * int(
        config["design"]["decisions_per_root"]
    )
    if len(label_index) != expected_labels:
        raise ContractError(
            f"fixed decision denominator differs: {len(label_index)} != {expected_labels}"
        )
    expected_roots = int(config["design"]["splits"][split]["roots"])
    if len(records_by_root) != expected_roots:
        raise ContractError("decision independent-root denominator differs")
    expected_panel_counts = {
        panel: int(spec["records_per_root"])
        for panel, spec in config["design"]["decision_panels"].items()
    }
    expected_rule_counts = dict(config["training"]["expected_rule_records_per_root"])
    for root_records in records_by_root.values():
        if (
            len(root_records) != int(config["design"]["decisions_per_root"])
            or dict(Counter(record.panel for record in root_records)) != expected_panel_counts
            or dict(Counter(record.rule.config_id.value for record in root_records))
            != expected_rule_counts
        ):
            raise ContractError("decision root/panel/rule composition differs")
        action_classes = Counter(
            "interaction" if record.target_action is Action.INTERACT else "movement"
            for record in root_records
        )
        if action_classes != Counter({"interaction": 8, "movement": 8}):
            raise ContractError("decision root gold action-class balance differs")
        pairs_per_panel = Counter((record.panel, record.pair_id) for record in root_records)
        if any(count != 2 for count in pairs_per_panel.values()) or Counter(
            panel for panel, _ in pairs_per_panel
        ) != Counter({panel: 2 for panel in expected_panel_counts}):
            raise ContractError("decision root pair composition differs")
    for (panel, pair_id), sample_ids in pairs.items():
        if not pair_id or len(sample_ids) != 2:
            raise ContractError(f"decision pair is incomplete: {panel}/{pair_id}")
        endpoints = {str(label_index[sample_id].get("endpoint")) for sample_id in sample_ids}
        if endpoints != {"left", "right"}:
            raise ContractError("decision pair endpoints differ")
        left_id = next(
            sample_id for sample_id in sample_ids if label_index[sample_id]["endpoint"] == "left"
        )
        right_id = next(
            sample_id for sample_id in sample_ids if label_index[sample_id]["endpoint"] == "right"
        )
        left, right = record_index[left_id], record_index[right_id]
        if left.root_id != right.root_id or left.panel != right.panel or left.spec != right.spec:
            raise ContractError("decision pair root, panel or world differs")
        same_target = left.target_action is right.target_action
        if left.panel in {"mapping_direct", "response_direct", "neutral_specificity"} and (
            left.prefix_actions != right.prefix_actions
            or left.trace != right.trace
            or left.goal != right.goal
        ):
            raise ContractError("rule pair differs outside its supplied rule")
        if left.panel == "mapping_direct" and (
            left.rule.door_response is not right.rule.door_response
            or left.rule.switch_mapping is right.rule.switch_mapping
            or same_target
        ):
            raise ContractError("mapping pair causal contract differs")
        if left.panel == "response_direct" and (
            left.rule.switch_mapping is not right.rule.switch_mapping
            or left.rule.door_response is right.rule.door_response
            or same_target
        ):
            raise ContractError("response pair causal contract differs")
        if left.panel == "neutral_specificity" and (
            left.rule.switch_mapping is not right.rule.switch_mapping
            or left.rule.door_response is right.rule.door_response
            or not same_target
        ):
            raise ContractError("neutral pair causal contract differs")
        if left.panel == "history_direct" and (
            left.rule != right.rule
            or left.goal != right.goal
            or left.current.world != right.current.world
            or left.prefix_actions == right.prefix_actions
            or same_target
        ):
            raise ContractError("history pair causal contract differs")

    prediction_index: dict[tuple[str, str, int], Mapping[str, Any]] = {}
    extras = 0
    for row in predictions:
        if row.get("split") != split:
            continue
        sample_id = str(row.get("sample_id", ""))
        recipe = str(row.get("recipe", ""))
        try:
            seed = int(row.get("seed"))
        except (TypeError, ValueError):
            extras += 1
            continue
        key = (sample_id, recipe, seed)
        if key in prediction_index:
            raise ContractError(f"duplicate prediction row: {key}")
        if sample_id not in label_index or recipe not in recipes or seed not in seeds:
            extras += 1
            continue
        if row.get("protocol_id") != PROTOCOL_ID:
            raise ContractError("prediction protocol differs")
        prediction_index[key] = row
    if extras:
        raise ContractError(f"prediction file has {extras} rows outside the registered grid")

    scored: dict[tuple[str, int, str], dict[str, Any]] = {}
    confusion: dict[str, Counter[str]] = {recipe: Counter() for recipe in recipes}
    missing_or_invalid: Counter[str] = Counter()
    probability_mass: dict[str, list[float]] = defaultdict(list)
    for recipe in recipes:
        for seed in seeds:
            for sample_id, label in label_index.items():
                raw = prediction_index.get((sample_id, recipe, seed))
                predicted, probabilities = _valid_prediction(raw)
                gold = str(label["optimal_actions"][0])
                exact = predicted == gold
                if predicted is None:
                    missing_or_invalid[recipe] += 1
                    mass = 0.0
                else:
                    confusion[recipe][f"{gold}->{predicted}"] += 1
                    assert probabilities is not None
                    mass = probabilities[gold]
                probability_mass[recipe].append(mass)
                scored[(recipe, seed, sample_id)] = {
                    "exact": exact,
                    "predicted": predicted,
                    "optimal_mass": mass,
                }

    root_panel_values: dict[tuple[str, int, str, str], list[float]] = defaultdict(list)
    root_panel_nonflip_values: dict[tuple[str, int, str, str], list[float]] = defaultdict(list)
    root_panel_endpoint_values: dict[tuple[str, int, str, str], list[float]] = defaultdict(list)
    root_panel_flip_values: dict[tuple[str, int, str, str], list[float]] = defaultdict(list)
    pair_rows: list[dict[str, Any]] = []
    for (panel, pair_id), sample_ids in sorted(pairs.items()):
        ordered = sorted(sample_ids, key=lambda item: str(label_index[item]["endpoint"]))
        root_id = str(label_index[ordered[0]]["root_id"])
        for recipe in recipes:
            for seed in seeds:
                endpoints = [scored[(recipe, seed, sample_id)] for sample_id in ordered]
                joint = float(all(endpoint["exact"] for endpoint in endpoints))
                predictions_for_pair = [endpoint["predicted"] for endpoint in endpoints]
                valid_pair = all(prediction is not None for prediction in predictions_for_pair)
                nonflip = float(valid_pair and predictions_for_pair[0] == predictions_for_pair[1])
                prediction_flip = float(
                    valid_pair and predictions_for_pair[0] != predictions_for_pair[1]
                )
                root_panel_values[(recipe, seed, panel, root_id)].append(joint)
                root_panel_nonflip_values[(recipe, seed, panel, root_id)].append(nonflip)
                root_panel_endpoint_values[(recipe, seed, panel, root_id)].append(
                    _mean([float(endpoint["exact"]) for endpoint in endpoints])
                )
                root_panel_flip_values[(recipe, seed, panel, root_id)].append(prediction_flip)
                pair_rows.append(
                    {
                        "pair_id": pair_id,
                        "root_id": root_id,
                        "panel": panel,
                        "recipe": recipe,
                        "seed": seed,
                        "joint_exact": joint,
                        "endpoint_exact": _mean(
                            [float(endpoint["exact"]) for endpoint in endpoints]
                        ),
                        "prediction_nonflip": nonflip,
                        "prediction_flip": prediction_flip,
                        "valid_pair": valid_pair,
                    }
                )

    by_recipe: dict[str, Any] = {}
    root_seed_panel: dict[str, dict[int, dict[str, dict[str, float]]]] = {}
    root_seed_panel_nonflip: dict[str, dict[int, dict[str, dict[str, float]]]] = {}
    for recipe in recipes:
        root_seed_panel[recipe] = {}
        root_seed_panel_nonflip[recipe] = {}
        panels_out: dict[str, Any] = {}
        for seed in seeds:
            root_seed_panel[recipe][seed] = {}
            root_seed_panel_nonflip[recipe][seed] = {}
            for panel in config["design"]["decision_panels"]:
                values = {
                    root_id: _mean(pair_values)
                    for (
                        cell_recipe,
                        cell_seed,
                        cell_panel,
                        root_id,
                    ), pair_values in root_panel_values.items()
                    if (cell_recipe, cell_seed, cell_panel) == (recipe, seed, panel)
                }
                root_seed_panel[recipe][seed][panel] = values
                root_seed_panel_nonflip[recipe][seed][panel] = {
                    root_id: _mean(pair_values)
                    for (
                        cell_recipe,
                        cell_seed,
                        cell_panel,
                        root_id,
                    ), pair_values in root_panel_nonflip_values.items()
                    if (cell_recipe, cell_seed, cell_panel) == (recipe, seed, panel)
                }
        for panel in config["design"]["decision_panels"]:
            per_seed = {
                str(seed): _mean(list(root_seed_panel[recipe][seed][panel].values()))
                for seed in seeds
            }
            per_root = {
                root_id: _mean([root_seed_panel[recipe][seed][panel][root_id] for seed in seeds])
                for root_id in sorted(root_seed_panel[recipe][seeds[0]][panel])
            }
            per_root_nonflip = {
                root_id: _mean(
                    [root_seed_panel_nonflip[recipe][seed][panel][root_id] for seed in seeds]
                )
                for root_id in sorted(root_seed_panel_nonflip[recipe][seeds[0]][panel])
            }
            per_root_endpoint = {
                root_id: _mean(
                    [
                        value
                        for seed in seeds
                        for value in root_panel_endpoint_values[(recipe, seed, panel, root_id)]
                    ]
                )
                for root_id in sorted(root_seed_panel[recipe][seeds[0]][panel])
            }
            per_root_flip = {
                root_id: _mean(
                    [
                        value
                        for seed in seeds
                        for value in root_panel_flip_values[(recipe, seed, panel, root_id)]
                    ]
                )
                for root_id in sorted(root_seed_panel[recipe][seeds[0]][panel])
            }
            panel_pairs = [
                row for row in pair_rows if row["recipe"] == recipe and row["panel"] == panel
            ]
            panels_out[panel] = {
                "root_macro_paired_rule_action_joint_exact": _mean(list(per_root.values())),
                "root_macro_endpoint_exact": _mean(list(per_root_endpoint.values())),
                "per_seed": per_seed,
                "roots": len(per_root),
                "pairs": len(panel_pairs),
                "prediction_nonflip": _mean(
                    [float(row["prediction_nonflip"]) for row in panel_pairs]
                ),
                "root_macro_prediction_nonflip": _mean(list(per_root_nonflip.values())),
                "root_macro_prediction_flip": _mean(list(per_root_flip.values())),
                "invalid_pair_fraction": 1.0
                - _mean([float(row["valid_pair"]) for row in panel_pairs]),
                "root_distribution": _distribution_summary(list(per_root.values())),
                "nonflip_root_distribution": _distribution_summary(list(per_root_nonflip.values())),
                "root_values": per_root,
                "root_values_nonflip": per_root_nonflip,
            }
        by_recipe[recipe] = {
            "panels": panels_out,
            "optimal_action_probability_mass": _mean(probability_mass[recipe]),
            "missing_or_invalid_predictions": int(missing_or_invalid[recipe]),
            "confusion": dict(sorted(confusion[recipe].items())),
        }

    primary_panel = str(config["evaluation"]["primary_panel"])
    bootstrap_seed = int(config["design"]["randomization"]["bootstrap_seed"])
    seed_offsets = config["evaluation"]["bootstrap_seed_offsets"]
    full = by_recipe["qwen_full"]["panels"][primary_panel]["root_values"]
    blind = by_recipe["qwen_rule_blind"]["panels"][primary_panel]["root_values"]
    bootstrap = paired_root_bootstrap(
        full,
        blind,
        replicates=int(config["evaluation"]["bootstrap_replicates"]),
        seed=bootstrap_seed + int(seed_offsets["primary_mapping_rule_effect"]),
    )

    def averaged_roots(recipe: str, panel: str) -> dict[str, float]:
        return {
            root_id: _mean([root_seed_panel[recipe][seed][panel][root_id] for seed in seeds])
            for root_id in sorted(root_seed_panel[recipe][seeds[0]][panel])
        }

    contrast_specs = (
        ("history_content", "qwen_full", "qwen_history_blind", "history_direct"),
        ("visual_content", "qwen_full", "qwen_visual_blind", primary_panel),
        ("correct_rule_alignment", "qwen_full", "qwen_rule_shuffled", primary_panel),
        ("response_rule", "qwen_full", "qwen_rule_blind", "response_direct"),
        ("compact_headroom", "compact_full", "qwen_rule_blind", primary_panel),
    )
    recipe_contrasts = []
    for contrast_id, left_recipe, right_recipe, panel in contrast_specs:
        recipe_contrasts.append(
            {
                "contrast_id": contrast_id,
                "left": left_recipe,
                "right": right_recipe,
                "panel": panel,
                "paired_root_bootstrap": paired_root_bootstrap(
                    averaged_roots(left_recipe, panel),
                    averaged_roots(right_recipe, panel),
                    replicates=int(config["evaluation"]["bootstrap_replicates"]),
                    seed=bootstrap_seed + int(seed_offsets[contrast_id]),
                ),
            }
        )

    def averaged_nonflip_roots(recipe: str, panel: str) -> dict[str, float]:
        return {
            root_id: _mean(
                [root_seed_panel_nonflip[recipe][seed][panel][root_id] for seed in seeds]
            )
            for root_id in sorted(root_seed_panel_nonflip[recipe][seeds[0]][panel])
        }

    specificity_contrast = {
        "contrast_id": "neutral_specificity_nonflip_minus_mapping_nonflip",
        "left_panel": "neutral_specificity",
        "right_panel": primary_panel,
        "recipe": "qwen_full",
        "paired_root_bootstrap": paired_root_bootstrap(
            averaged_nonflip_roots("qwen_full", "neutral_specificity"),
            averaged_nonflip_roots("qwen_full", primary_panel),
            replicates=int(config["evaluation"]["bootstrap_replicates"]),
            seed=bootstrap_seed + int(seed_offsets["neutral_specificity"]),
        ),
    }

    c3_by_root: dict[str, list[float]] = defaultdict(list)
    for sample_id, label in label_index.items():
        if label.get("private_rule_class") != "C3":
            continue
        for seed in seeds:
            c3_by_root[str(label["root_id"])].append(
                float(scored[("qwen_c3_composition", seed, sample_id)]["exact"])
            )
    c3_roots = {root: _mean(values) for root, values in sorted(c3_by_root.items())}
    if not c3_roots:
        raise ContractError("confirmation labels contain no fixed C3 composition cells")
    return {
        "protocol_id": PROTOCOL_ID,
        "split": split,
        "registered_prediction_rows": len(label_index) * len(recipes) * len(seeds),
        "observed_prediction_rows": len(prediction_index),
        "label_roots": len(records_by_root),
        "label_root_ids_sha256": sha256_value(sorted(records_by_root)),
        "recipes": by_recipe,
        "primary": {
            "panel": primary_panel,
            "endpoint": config["evaluation"]["primary_endpoint"],
            "qwen_full": _mean(list(full.values())),
            "qwen_rule_blind": _mean(list(blind.values())),
            "qwen_full_minus_qwen_rule_blind": bootstrap,
        },
        "recipe_contrasts": recipe_contrasts,
        "specificity_contrast": specificity_contrast,
        "composition_challenge": {
            "recipe": "qwen_c3_composition",
            "held_out_rule": "C3",
            "root_macro_endpoint_exact": _mean(list(c3_roots.values())),
            "roots": len(c3_roots),
            "root_values": c3_roots,
            "role": "secondary_only",
        },
        "performance_gate": None,
    }


def _parse_episode_label(label: Mapping[str, Any]) -> tuple[WorldSpec, GoalSpec, RuleConfig]:
    try:
        spec = WorldSpec.from_mapping(label["world_spec"])
        goal = GoalSpec.from_payload(label["goal"])
        rule = RuleConfig.from_public_mapping(label["transition_rule"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError("episode label is malformed") from exc
    return spec, goal, rule


def score_episodes(
    labels: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    *,
    split: str = "confirmation",
) -> dict[str, Any]:
    """Replay selected actions under the gold rule and compare supplied-rule conditions."""

    seeds = tuple(int(seed) for seed in config["training"]["seeds"])
    conditions = ("correct_rule", "paired_response_flipped_rule")
    cap = int(config["design"]["episode_panel"]["action_cap"])
    label_index: dict[str, Mapping[str, Any]] = {}
    scenarios_by_root: dict[str, list[EpisodeScenario]] = defaultdict(list)
    for raw_label in labels:
        if raw_label.get("split") != split:
            continue
        scenario = EpisodeScenario.from_private_dict(
            raw_label,
            max_actions=int(config["design"]["episode_panel"]["action_cap"]),
        )
        label = scenario.to_private_dict()
        episode_id = str(label.get("episode_id", ""))
        if not episode_id or episode_id in label_index:
            raise ContractError("episode labels have a missing or duplicate ID")
        label_index[episode_id] = label
        scenarios_by_root[scenario.root_id].append(scenario)
    expected = int(config["design"]["splits"][split]["roots"]) * int(
        config["design"]["episode_panel"]["scenarios_per_root"]
    )
    if len(label_index) != expected:
        raise ContractError(f"episode denominator differs: {len(label_index)} != {expected}")
    expected_roots = int(config["design"]["splits"][split]["roots"])
    if len(scenarios_by_root) != expected_roots:
        raise ContractError("episode independent-root denominator differs")
    for scenarios in scenarios_by_root.values():
        if len(scenarios) != int(config["design"]["episode_panel"]["scenarios_per_root"]) or {
            scenario.rule.config_id.value for scenario in scenarios
        } != {"C0", "C1", "C2", "C3"}:
            raise ContractError("episode root/rule composition differs")
        if (
            len({sha256_value(scenario.spec.to_dict()) for scenario in scenarios}) != 1
            or len({sha256_value(scenario.goal.to_payload()) for scenario in scenarios}) != 1
        ):
            raise ContractError("episode root scenarios differ outside the supplied rule")

    indexed: dict[tuple[str, int, str], Mapping[str, Any]] = {}
    for row in rows:
        if row.get("split") != split:
            continue
        key = (str(row.get("episode_id", "")), int(row.get("seed")), str(row.get("condition", "")))
        if key in indexed:
            raise ContractError(f"duplicate episode result: {key}")
        if key[0] not in label_index or key[1] not in seeds or key[2] not in conditions:
            raise ContractError("episode result lies outside the registered grid")
        if row.get("protocol_id") != PROTOCOL_ID or row.get("recipe") != "qwen_full":
            raise ContractError("episode result is bound to the wrong protocol/recipe")
        indexed[key] = row

    root_values: dict[str, dict[str, list[float]]] = {
        condition: defaultdict(list) for condition in conditions
    }
    successes: Counter[str] = Counter()
    invalid: Counter[str] = Counter()
    failure_counts: dict[str, Counter[str]] = {condition: Counter() for condition in conditions}
    seed_costs: dict[tuple[str, int], list[float]] = defaultdict(list)
    seed_regrets: dict[tuple[str, int], list[float]] = defaultdict(list)
    seed_successes: Counter[tuple[str, int]] = Counter()
    scored_rows: list[dict[str, Any]] = []
    for episode_id, label in label_index.items():
        spec, goal, gold_rule = _parse_episode_label(label)
        oracle_cost = int(label["gold_action_count"])
        for seed in seeds:
            for condition in conditions:
                row = indexed.get((episode_id, seed, condition))
                valid = False
                success = False
                actions: tuple[Action, ...] = ()
                if row is None:
                    failure_counts[condition]["missing_row"] += 1
                else:
                    row_status = row.get("status")
                    if row_status not in {"OK", "MODEL_FAILURE"}:
                        raise ContractError("episode result status is not registered")
                    if row_status == "MODEL_FAILURE" and (
                        not isinstance(row.get("failure_type"), str)
                        or not row["failure_type"].strip()
                    ):
                        raise ContractError("episode model failure lacks a failure type")
                    try:
                        raw_actions = row.get("actions")
                        if not isinstance(raw_actions, list) or len(raw_actions) > cap:
                            raise ValueError
                        actions = tuple(Action(action) for action in raw_actions)
                        raw_trace = row.get("candidate_score_trace")
                        if not isinstance(raw_trace, list) or len(raw_trace) != len(actions):
                            raise ValueError
                        for step_index, (trace_row, action) in enumerate(
                            zip(raw_trace, actions, strict=True)
                        ):
                            if (
                                not isinstance(trace_row, Mapping)
                                or trace_row.get("step") != step_index
                            ):
                                raise ValueError
                            predicted, _ = _valid_prediction(
                                {
                                    "status": "OK",
                                    "candidate_log_scores": trace_row.get("candidate_log_scores"),
                                    "predicted_action": trace_row.get("predicted_action"),
                                }
                            )
                            if predicted != action.value:
                                raise ValueError
                        supplied = RuleConfig.from_public_mapping(row["supplied_transition_rule"])
                        expected_rule = (
                            gold_rule if condition == "correct_rule" else response_flip(gold_rule)
                        )
                        if supplied != expected_rule:
                            raise ValueError
                        environment_rule = RuleConfig.from_public_mapping(
                            row["environment_transition_rule"]
                        )
                        if (
                            environment_rule != gold_rule
                            or row.get("environment_uses_gold_rule") is not True
                        ):
                            raise ValueError
                    except (KeyError, TypeError, ValueError) as exc:
                        raise ContractError(
                            f"episode trace receipt is malformed: {episode_id}/{seed}/{condition}"
                        ) from exc
                    trace = replay_task(spec, goal, gold_rule, actions)
                    replay_success = task_success(trace[-1], goal)
                    expected_digests = []
                    for state in trace:
                        _, png = render_png(
                            spec,
                            state.world,
                            renderer="salient",
                            resolution=896,
                        )
                        expected_digests.append(sha256_bytes(png))
                    if (
                        row.get("factual_statuses") != list(public_statuses(trace))
                        or row.get("trace_world_states")
                        != [state.world.to_dict() for state in trace]
                        or row.get("observed_frame_png_sha256") != expected_digests
                        or row.get("observed_success") is not replay_success
                    ):
                        raise ContractError(
                            f"episode trace receipt differs from independent gold replay: "
                            f"{episode_id}/{seed}/{condition}"
                        )
                    if row_status == "MODEL_FAILURE" and replay_success:
                        raise ContractError("episode model failure occurs after registered success")
                    valid = row_status == "OK"
                    success = replay_success if valid else False
                    if not valid:
                        failure_counts[condition]["model_failure"] += 1
                cost = len(actions) if success else cap
                regret = float(cost - oracle_cost)
                if not valid:
                    invalid[condition] += 1
                if success:
                    successes[condition] += 1
                    seed_successes[(condition, seed)] += 1
                elif valid:
                    failure_counts[condition]["capped_without_success"] += 1
                seed_costs[(condition, seed)].append(float(cost))
                seed_regrets[(condition, seed)].append(regret)
                root_id = str(label["root_id"])
                root_values[condition][root_id].append(regret)
                scored_rows.append(
                    {
                        "episode_id": episode_id,
                        "root_id": root_id,
                        "seed": seed,
                        "condition": condition,
                        "valid": valid,
                        "success": success,
                        "capped_action_cost": cost,
                        "oracle_cost": oracle_cost,
                        "action_regret": regret,
                    }
                )

    condition_roots = {
        condition: {root: _mean(values) for root, values in sorted(root_values[condition].items())}
        for condition in conditions
    }
    correct = condition_roots["correct_rule"]
    flipped = condition_roots["paired_response_flipped_rule"]
    contrast = paired_root_bootstrap(
        flipped,
        correct,
        replicates=int(config["evaluation"]["bootstrap_replicates"]),
        seed=int(config["design"]["randomization"]["bootstrap_seed"])
        + int(config["evaluation"]["bootstrap_seed_offsets"]["natural_response_rollout"]),
    )
    denominator = len(label_index) * len(seeds)
    return {
        "protocol_id": PROTOCOL_ID,
        "split": split,
        "registered_rows": denominator * len(conditions),
        "observed_rows": len(indexed),
        "label_roots": len(scenarios_by_root),
        "label_root_ids_sha256": sha256_value(sorted(scenarios_by_root)),
        "conditions": {
            condition: {
                "root_macro_action_regret": _mean(list(condition_roots[condition].values())),
                "success_rate": successes[condition] / denominator,
                "mean_capped_action_cost": _mean(
                    [value for seed in seeds for value in seed_costs[(condition, seed)]]
                ),
                "capped_failure_rate": 1.0 - successes[condition] / denominator,
                "missing_or_invalid": invalid[condition],
                "failure_counts": dict(sorted(failure_counts[condition].items())),
                "per_seed": {
                    str(seed): {
                        "success_rate": seed_successes[(condition, seed)] / len(label_index),
                        "mean_capped_action_cost": _mean(seed_costs[(condition, seed)]),
                        "mean_action_regret": _mean(seed_regrets[(condition, seed)]),
                    }
                    for seed in seeds
                },
                "root_distribution": _distribution_summary(
                    list(condition_roots[condition].values())
                ),
                "root_values": condition_roots[condition],
            }
            for condition in conditions
        },
        "paired_response_flipped_minus_correct_action_regret": contrast,
        "trace_receipt": {
            "observed_rows": len(indexed),
            "verified_ok_rows": sum(1 for row in scored_rows if row["valid"]),
            "invalid_trace_receipts": sum(
                failure_counts[condition]["invalid_trace_receipt"] for condition in conditions
            ),
            "gold_environment_rule_checked_by_independent_replay": True,
        },
        "scored_rows": scored_rows,
        "performance_gate": None,
    }


__all__ = [
    "paired_root_bootstrap",
    "score_decisions",
    "score_episodes",
]
