"""Root-first scorer for the private 2,048-snapshot development screen."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .config import PROTOCOL_ID, load_config, method_specs, scientific_config_sha256
from .contracts import ContractError, canonical_sha256, require_exact_fields, require_sha256
from .model_manifest import family_by_id, mean4_stack_sha256, validate_model_manifest
from .planner import (
    ModelOutputError,
    NodeProvider,
    NodeValue,
    SharedNodeCache,
    deterministic_seed,
    plan_action,
)
from .population import validate_snapshot_manifest

ROW_SCHEMA = "switchdoor-stage7p-screen-row-v1"
RECEIPT_SCHEMA = "switchdoor-stage7p-screen-shared-node-receipt-v1"
LOCK_SCHEMA = "switchdoor-stage7p-shortlist-lock-v1"
STACK_IDENTITY_SCHEMA = "switchdoor-stage7p-loaded-mean4-stack-identity-v1"
ROW_FIELDS = {
    "schema",
    "protocol_id",
    "row_id",
    "root_id",
    "snapshot_id",
    "method_id",
    "planner_replicate",
    "planner_seed",
    "model_manifest_sha256",
    "execution_stack_sha256",
    "selected_action",
    "exact_action_regret",
    "exact_optimal_action",
    "logical_node_count",
    "model_output_failure",
    "query_trace_sha256",
}
SUMMARY_FIELDS = {
    "root_count",
    "mean_exact_action_regret",
    "mean_exact_optimal_action_rate",
    "mean_logical_nodes",
    "mean_model_failure_rate",
}
RECEIPT_FIELDS = {
    "schema",
    "protocol_id",
    "snapshot_id",
    "root_id",
    "model_manifest_sha256",
    "execution_stack_sha256",
    "loaded_stack_identity",
    "current_real_latent_sha256",
    "encoder_model_output_failure",
    "node_registry",
    "node_registry_sha256",
    "receipt_sha256",
}
NODE_FIELDS = {"sequence", "latent_sha256", "member_costs"}
STACK_IDENTITY_FIELDS = {
    "schema",
    "source_revision",
    "encoder_checkpoint_sha256",
    "p0_model_state_sha256",
    "predictor_residual_scale",
    "vcost_model_state_sha256_by_slot",
    "eval_mode",
    "gradients_disabled",
}


def _fail(message: str) -> None:
    raise ContractError(message)


def screen_replicates(method_id: str) -> range:
    spec = method_specs()[method_id]
    return range(3 if spec["stochastic"] else 1)


def run_snapshot_methods(
    *,
    snapshot_identity: Mapping[str, Any],
    exact_action_costs: Sequence[int],
    provider_factory: Callable[[str, int], NodeProvider],
    model_manifest: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Planner receives only the provider and public identity, never exact labels."""

    required = {"snapshot_id", "root_id", "mapping", "level_id"}
    require_exact_fields(snapshot_identity, required, label="planner-visible snapshot identity")
    if len(exact_action_costs) != 5 or any(
        not isinstance(item, int) or isinstance(item, bool) or item <= 0
        for item in exact_action_costs
    ):
        _fail("scorer-private exact action costs are malformed")
    rows = []
    model = validate_model_manifest(model_manifest)
    stack_sha = mean4_stack_sha256(model, "c0")
    first_method_id = next(iter(method_specs()))
    shared_provider_seed = deterministic_seed(
        "screen",
        str(snapshot_identity["root_id"]),
        str(snapshot_identity["snapshot_id"]),
        first_method_id,
        0,
    )
    # One frozen provider and one physical cache serve every arm at this snapshot.
    # plan_action still creates a fresh method-local evaluator, so cache hits do
    # not make another method's logical node budget free.
    shared_physical_cache = SharedNodeCache(provider_factory(first_method_id, shared_provider_seed))
    for method_id in method_specs():
        for replicate in screen_replicates(method_id):
            seed = deterministic_seed(
                "screen",
                str(snapshot_identity["root_id"]),
                str(snapshot_identity["snapshot_id"]),
                method_id,
                replicate,
            )
            plan = plan_action(method_id, shared_physical_cache.get, seed=seed)
            selected = plan.selected_action
            identity = {
                "snapshot_id": snapshot_identity["snapshot_id"],
                "method_id": method_id,
                "planner_replicate": replicate,
            }
            rows.append(
                {
                    "schema": ROW_SCHEMA,
                    "protocol_id": PROTOCOL_ID,
                    "row_id": f"s7p_screen_{canonical_sha256(identity)[:24]}",
                    "root_id": snapshot_identity["root_id"],
                    "snapshot_id": snapshot_identity["snapshot_id"],
                    "method_id": method_id,
                    "planner_replicate": replicate,
                    "planner_seed": seed,
                    "model_manifest_sha256": model["model_manifest_sha256"],
                    "execution_stack_sha256": stack_sha,
                    "selected_action": selected,
                    "exact_action_regret": exact_action_costs[selected] - min(exact_action_costs),
                    "exact_optimal_action": exact_action_costs[selected] == min(exact_action_costs),
                    "logical_node_count": plan.logical_node_count,
                    "model_output_failure": plan.model_output_failure,
                    "query_trace_sha256": plan.query_trace_sha256,
                }
            )
    return rows


def _validated_loaded_c0_identity(
    value: Mapping[str, Any], *, model_manifest: Mapping[str, Any]
) -> dict[str, Any]:
    require_exact_fields(value, STACK_IDENTITY_FIELDS, label="S0 loaded c0 stack identity")
    model = validate_model_manifest(model_manifest)
    family = family_by_id(model, "c0")
    slots = value.get("vcost_model_state_sha256_by_slot")
    if not isinstance(slots, Mapping) or set(slots) != {"s0", "s1", "s2", "s3"}:
        _fail("S0 loaded c0 stack lacks the exact four V-cost members")
    for slot, digest in slots.items():
        require_sha256(digest, label=f"S0 loaded c0 V-cost {slot}")
    scale = value.get("predictor_residual_scale")
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not math.isfinite(float(scale))
    ):
        _fail("S0 loaded c0 predictor scale is invalid")
    if (
        value.get("schema") != STACK_IDENTITY_SCHEMA
        or value.get("source_revision") != model["source_revision"]
        or value.get("encoder_checkpoint_sha256") != family["vjepa_encoder_checkpoint_sha256"]
        or value.get("p0_model_state_sha256") != family["p0_model_state_sha256"]
        or float(scale) != float(family["predictor_residual_scale"])
        or dict(slots) != family["vcost_model_state_sha256_by_slot"]
        or value.get("eval_mode") is not True
        or value.get("gradients_disabled") is not True
    ):
        _fail("S0 receipt does not identify the registered loaded c0 stack")
    return dict(value)


def _normalized_node_registry(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        _fail("S0 shared node registry is not an array")
    normalized = []
    seen: set[tuple[int, ...]] = set()
    for item in value:
        if not isinstance(item, Mapping):
            _fail("S0 shared node registry entry is not an object")
        require_exact_fields(item, NODE_FIELDS, label="S0 shared node registry entry")
        raw_sequence = item.get("sequence")
        if (
            not isinstance(raw_sequence, list)
            or not raw_sequence
            or len(raw_sequence) > 12
            or any(
                not isinstance(action, int) or isinstance(action, bool) or not 0 <= action < 5
                for action in raw_sequence
            )
        ):
            _fail("S0 shared node registry contains a malformed sequence")
        sequence = tuple(raw_sequence)
        if sequence in seen:
            _fail("S0 shared node registry repeats a physical prefix")
        seen.add(sequence)
        latent_digest = require_sha256(item.get("latent_sha256"), label="S0 predicted node latent")
        raw_costs = item.get("member_costs")
        if (
            not isinstance(raw_costs, list)
            or len(raw_costs) != 4
            or any(
                isinstance(cost, bool)
                or not isinstance(cost, (int, float))
                or not math.isfinite(float(cost))
                for cost in raw_costs
            )
        ):
            _fail("S0 shared node registry contains malformed V-cost members")
        normalized.append(
            {
                "sequence": list(sequence),
                "latent_sha256": latent_digest,
                "member_costs": [float(cost) for cost in raw_costs],
            }
        )
    return normalized


def build_screen_receipt(
    *,
    snapshot_identity: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
    loaded_stack_identity: Mapping[str, Any],
    current_real_latent_sha256: str | None,
    encoder_model_output_failure: bool,
    node_registry: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Bind one snapshot's shared physical model execution without private labels."""

    require_exact_fields(
        snapshot_identity,
        {"snapshot_id", "root_id", "mapping", "level_id"},
        label="S0 receipt snapshot identity",
    )
    model = validate_model_manifest(model_manifest)
    stack_identity = _validated_loaded_c0_identity(loaded_stack_identity, model_manifest=model)
    if not isinstance(encoder_model_output_failure, bool):
        _fail("S0 encoder failure marker is not boolean")
    if encoder_model_output_failure:
        if current_real_latent_sha256 is not None or node_registry:
            _fail("failed S0 encoding cannot claim a real latent or predicted nodes")
    else:
        require_sha256(current_real_latent_sha256, label="S0 current real latent")
    registry = _normalized_node_registry(list(node_registry))
    result = {
        "schema": RECEIPT_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "snapshot_id": snapshot_identity["snapshot_id"],
        "root_id": snapshot_identity["root_id"],
        "model_manifest_sha256": model["model_manifest_sha256"],
        "execution_stack_sha256": mean4_stack_sha256(model, "c0"),
        "loaded_stack_identity": stack_identity,
        "current_real_latent_sha256": current_real_latent_sha256,
        "encoder_model_output_failure": encoder_model_output_failure,
        "node_registry": registry,
        "node_registry_sha256": canonical_sha256(registry),
    }
    result["receipt_sha256"] = canonical_sha256(result)
    return result


def _validate_screen_receipt(
    value: Mapping[str, Any],
    *,
    snapshot: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    require_exact_fields(value, RECEIPT_FIELDS, label="S0 shared node receipt")
    model = validate_model_manifest(model_manifest)
    if (
        value.get("schema") != RECEIPT_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("snapshot_id") != snapshot["snapshot_id"]
        or value.get("root_id") != snapshot["root_id"]
        or value.get("model_manifest_sha256") != model["model_manifest_sha256"]
        or value.get("execution_stack_sha256") != mean4_stack_sha256(model, "c0")
    ):
        _fail("S0 shared node receipt identity does not match the registered snapshot")
    loaded = value.get("loaded_stack_identity")
    if not isinstance(loaded, Mapping):
        _fail("S0 loaded stack identity is not an object")
    _validated_loaded_c0_identity(loaded, model_manifest=model)
    encoder_failure = value.get("encoder_model_output_failure")
    if not isinstance(encoder_failure, bool):
        _fail("S0 encoder failure marker is not boolean")
    current_digest = value.get("current_real_latent_sha256")
    registry = _normalized_node_registry(value.get("node_registry"))
    if encoder_failure:
        if current_digest is not None or registry:
            _fail("failed S0 encoding cannot contain a latent or node registry")
    else:
        require_sha256(current_digest, label="S0 current real latent")
    if value.get("node_registry_sha256") != canonical_sha256(registry):
        _fail("S0 node registry digest does not match its ordered content")
    receipt_digest = require_sha256(value.get("receipt_sha256"), label="S0 screen receipt")
    unsigned = dict(value)
    unsigned.pop("receipt_sha256", None)
    if canonical_sha256(unsigned) != receipt_digest:
        _fail("S0 screen receipt digest does not match its content")
    return dict(value)


def validate_screen_receipts(
    receipts: Sequence[Mapping[str, Any]],
    *,
    snapshot_manifest: Mapping[str, Any],
    root_manifest: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
) -> list[dict[str, Any]]:
    snapshots = validate_snapshot_manifest(snapshot_manifest, root_manifest=root_manifest)
    if len(receipts) != len(snapshots["snapshots"]):
        _fail("S0 receipt fixed denominator is incomplete")
    by_snapshot: dict[str, dict[str, Any]] = {}
    expected = {row["snapshot_id"]: row for row in snapshots["snapshots"]}
    for receipt in receipts:
        snapshot_id = receipt.get("snapshot_id")
        if snapshot_id not in expected or snapshot_id in by_snapshot:
            _fail("S0 receipt is missing, duplicate, or extra")
        by_snapshot[str(snapshot_id)] = _validate_screen_receipt(
            receipt,
            snapshot=expected[str(snapshot_id)],
            model_manifest=model_manifest,
        )
    return [by_snapshot[row["snapshot_id"]] for row in snapshots["snapshots"]]


def _expected_keys(snapshot_manifest: Mapping[str, Any]) -> dict[str, tuple[str, str, int]]:
    result = {}
    for snapshot in snapshot_manifest["snapshots"]:
        for method_id in method_specs():
            for replicate in screen_replicates(method_id):
                identity = {
                    "snapshot_id": snapshot["snapshot_id"],
                    "method_id": method_id,
                    "planner_replicate": replicate,
                }
                row_id = f"s7p_screen_{canonical_sha256(identity)[:24]}"
                result[row_id] = (snapshot["snapshot_id"], method_id, replicate)
    return result


def validate_screen_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    snapshot_manifest: Mapping[str, Any],
    root_manifest: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
) -> list[dict[str, Any]]:
    snapshots = validate_snapshot_manifest(snapshot_manifest, root_manifest=root_manifest)
    model = validate_model_manifest(model_manifest)
    expected_stack = mean4_stack_sha256(model, "c0")
    expected = _expected_keys(snapshots)
    if len(rows) != len(expected):
        _fail("offline screen fixed denominator is incomplete")
    observed: dict[str, dict[str, Any]] = {}
    snapshot_roots = {row["snapshot_id"]: row["root_id"] for row in snapshots["snapshots"]}
    exact_costs = {row["snapshot_id"]: row["exact_action_costs"] for row in snapshots["snapshots"]}
    for row in rows:
        require_exact_fields(row, ROW_FIELDS, label="offline screen row")
        row_id = row.get("row_id")
        if row.get("schema") != ROW_SCHEMA or row.get("protocol_id") != PROTOCOL_ID:
            _fail("offline screen row metadata is invalid")
        if row_id not in expected or row_id in observed:
            _fail("offline screen row is missing, duplicate, or extra")
        snapshot_id, method_id, replicate = expected[str(row_id)]
        if (
            row.get("snapshot_id") != snapshot_id
            or row.get("root_id") != snapshot_roots[snapshot_id]
            or row.get("method_id") != method_id
            or row.get("planner_replicate") != replicate
        ):
            _fail("offline screen row identity does not match the registered design")
        selected = row.get("selected_action")
        regret = row.get("exact_action_regret")
        nodes = row.get("logical_node_count")
        if (
            not isinstance(selected, int)
            or isinstance(selected, bool)
            or not 0 <= selected < 5
            or not isinstance(regret, int)
            or isinstance(regret, bool)
            or regret < 0
            or not isinstance(row.get("exact_optimal_action"), bool)
            or row["exact_optimal_action"] != (regret == 0)
            or not isinstance(nodes, int)
            or isinstance(nodes, bool)
            or not 0 <= nodes <= method_specs()[method_id]["max_nodes"]
            or not isinstance(row.get("model_output_failure"), bool)
            or row.get("model_manifest_sha256") != model["model_manifest_sha256"]
            or row.get("execution_stack_sha256") != expected_stack
        ):
            _fail("offline screen row has invalid score or budget values")
        require_sha256(row.get("query_trace_sha256"), label="screen query trace")
        seed = deterministic_seed("screen", str(row["root_id"]), snapshot_id, method_id, replicate)
        if row.get("planner_seed") != seed:
            _fail("offline screen RNG domain changed")
        costs = exact_costs[snapshot_id]
        expected_regret = costs[selected] - min(costs)
        if row["exact_action_regret"] != expected_regret or row["exact_optimal_action"] != (
            expected_regret == 0
        ):
            _fail("offline screen score does not rebuild from scorer-private exact labels")
        observed[str(row_id)] = dict(row)
    return [observed[row_id] for row_id in sorted(observed)]


def validate_screen_evidence(
    *,
    screen_rows: Sequence[Mapping[str, Any]],
    screen_receipts: Sequence[Mapping[str, Any]],
    snapshot_manifest: Mapping[str, Any],
    root_manifest: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Replay every registered S0 method from its shared physical-node receipt."""

    rows = validate_screen_rows(
        screen_rows,
        snapshot_manifest=snapshot_manifest,
        root_manifest=root_manifest,
        model_manifest=model_manifest,
    )
    receipts = validate_screen_receipts(
        screen_receipts,
        snapshot_manifest=snapshot_manifest,
        root_manifest=root_manifest,
        model_manifest=model_manifest,
    )
    snapshots = validate_snapshot_manifest(snapshot_manifest, root_manifest=root_manifest)
    row_by_snapshot: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        row_by_snapshot[row["snapshot_id"]].append(row)
    receipt_by_snapshot = {row["snapshot_id"]: row for row in receipts}
    for snapshot in snapshots["snapshots"]:
        receipt = receipt_by_snapshot[snapshot["snapshot_id"]]
        registry_rows = receipt["node_registry"]
        registry_order = [tuple(row["sequence"]) for row in registry_rows]
        registry = {
            tuple(row["sequence"]): NodeValue(
                tuple(row["sequence"]), tuple(float(item) for item in row["member_costs"])
            )
            for row in registry_rows
        }
        successful_physical_requests: list[tuple[int, ...]] = []

        def provider(
            sequence: tuple[int, ...],
            values: Mapping[tuple[int, ...], NodeValue] = registry,
            successful: list[tuple[int, ...]] = successful_physical_requests,
        ) -> NodeValue:
            if sequence not in values:
                # The actual shared cache stores model-output failures.  A prefix
                # absent from the successful registry deterministically replays
                # that cached failure; infrastructure failures never emit receipts.
                raise ModelOutputError("S0 receipt-recorded model-output failure")
            successful.append(sequence)
            return values[sequence]

        rebuilt = run_snapshot_methods(
            snapshot_identity={
                key: snapshot[key] for key in ("snapshot_id", "root_id", "mapping", "level_id")
            },
            exact_action_costs=snapshot["exact_action_costs"],
            provider_factory=lambda _method, _seed: provider,
            model_manifest=model_manifest,
        )
        if successful_physical_requests != registry_order:
            _fail("S0 receipt has an omitted, extra, or reordered successful physical prefix")
        supplied = sorted(row_by_snapshot[snapshot["snapshot_id"]], key=lambda row: row["row_id"])
        expected = sorted(rebuilt, key=lambda row: row["row_id"])
        if supplied != expected:
            _fail("S0 rows do not exactly reconstruct from the shared node receipt")
    return rows, receipts


def build_shortlist_lock(
    *,
    screen_rows: Sequence[Mapping[str, Any]],
    screen_receipts: Sequence[Mapping[str, Any]],
    snapshot_manifest: Mapping[str, Any],
    root_manifest: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    rows, receipts = validate_screen_evidence(
        screen_rows=screen_rows,
        screen_receipts=screen_receipts,
        snapshot_manifest=snapshot_manifest,
        root_manifest=root_manifest,
        model_manifest=model_manifest,
    )
    model = validate_model_manifest(model_manifest)
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["root_id"]), str(row["method_id"]))].append(row)
    root_method = []
    for (root_id, method_id), values in sorted(grouped.items()):
        root_method.append(
            {
                "root_id": root_id,
                "method_id": method_id,
                "mean_regret": statistics.fmean(
                    float(row["exact_action_regret"]) for row in values
                ),
                "optimal_rate": statistics.fmean(
                    float(row["exact_optimal_action"]) for row in values
                ),
                "mean_nodes": statistics.fmean(float(row["logical_node_count"]) for row in values),
                "model_failure_rate": statistics.fmean(
                    float(row["model_output_failure"]) for row in values
                ),
            }
        )
    by_method: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in root_method:
        by_method[str(row["method_id"])].append(row)
    summaries = {}
    for method_id, values in by_method.items():
        summaries[method_id] = {
            "root_count": len(values),
            "mean_exact_action_regret": statistics.fmean(row["mean_regret"] for row in values),
            "mean_exact_optimal_action_rate": statistics.fmean(
                row["optimal_rate"] for row in values
            ),
            "mean_logical_nodes": statistics.fmean(row["mean_nodes"] for row in values),
            "mean_model_failure_rate": statistics.fmean(
                row["model_failure_rate"] for row in values
            ),
        }
    expected_roots = load_config()["population"]["selection"]["roots"]
    if set(summaries) != set(method_specs()) or any(
        row["root_count"] != expected_roots for row in summaries.values()
    ):
        _fail("offline screen root-first aggregation is incomplete")
    family_candidates = load_config()["offline_screen"]["shortlist"]["families"]
    rankings = {}
    selected = {}
    for family, candidates in family_candidates.items():
        ranking = sorted(
            candidates,
            key=lambda method_id: (
                summaries[method_id]["mean_exact_action_regret"],
                -summaries[method_id]["mean_exact_optimal_action_rate"],
                summaries[method_id]["mean_logical_nodes"],
                method_id,
            ),
        )
        rankings[family] = ranking
        selected[family] = ranking[0]
    result = {
        "schema": LOCK_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "selection_root_manifest_sha256": root_manifest["root_manifest_sha256"],
        "snapshot_manifest_sha256": snapshot_manifest["snapshot_manifest_sha256"],
        "screen_row_set_sha256": canonical_sha256(rows),
        "screen_receipt_set_sha256": canonical_sha256(receipts),
        "model_manifest_sha256": model["model_manifest_sha256"],
        "execution_stack_sha256": mean4_stack_sha256(model, "c0"),
        "root_count": expected_roots,
        "method_summaries": summaries,
        "family_rankings": rankings,
        "selected_by_family": selected,
        "creates_final_selected_challenger": False,
    }
    result["shortlist_lock_sha256"] = canonical_sha256(result)
    return result


def validate_shortlist_lock(value: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "selection_root_manifest_sha256",
        "snapshot_manifest_sha256",
        "screen_row_set_sha256",
        "screen_receipt_set_sha256",
        "model_manifest_sha256",
        "execution_stack_sha256",
        "root_count",
        "method_summaries",
        "family_rankings",
        "selected_by_family",
        "creates_final_selected_challenger",
        "shortlist_lock_sha256",
    }
    require_exact_fields(value, required, label="offline shortlist lock")
    if (
        value.get("schema") != LOCK_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("root_count") != 64
        or value.get("creates_final_selected_challenger") is not False
    ):
        _fail("offline shortlist lock metadata is invalid")
    require_sha256(
        value.get("selection_root_manifest_sha256"), label="shortlist selection-root source"
    )
    require_sha256(value.get("snapshot_manifest_sha256"), label="shortlist snapshot source")
    require_sha256(value.get("screen_row_set_sha256"), label="shortlist row source")
    require_sha256(value.get("screen_receipt_set_sha256"), label="shortlist receipt source")
    require_sha256(value.get("model_manifest_sha256"), label="shortlist model manifest")
    require_sha256(value.get("execution_stack_sha256"), label="shortlist execution stack")
    expected_root_count = load_config()["population"]["selection"]["roots"]
    summaries = value.get("method_summaries")
    if not isinstance(summaries, Mapping) or set(summaries) != set(method_specs()):
        _fail("shortlist summaries do not cover the registered methods exactly")
    normalized_summaries: dict[str, Mapping[str, Any]] = {}
    for method_id, summary in summaries.items():
        if not isinstance(summary, Mapping):
            _fail("shortlist method summary is not an object")
        require_exact_fields(summary, SUMMARY_FIELDS, label=f"{method_id} shortlist summary")
        root_count = summary["root_count"]
        if (
            not isinstance(root_count, int)
            or isinstance(root_count, bool)
            or root_count != expected_root_count
        ):
            _fail("shortlist summary root denominator changed")
        regret = summary["mean_exact_action_regret"]
        optimal_rate = summary["mean_exact_optimal_action_rate"]
        mean_nodes = summary["mean_logical_nodes"]
        failure_rate = summary["mean_model_failure_rate"]
        numeric = (regret, optimal_rate, mean_nodes, failure_rate)
        if any(
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(float(item))
            for item in numeric
        ):
            _fail("shortlist summary contains a non-finite metric")
        if (
            float(regret) < 0.0
            or not 0.0 <= float(optimal_rate) <= 1.0
            or not 0.0 <= float(mean_nodes) <= method_specs()[method_id]["max_nodes"]
            or not 0.0 <= float(failure_rate) <= 1.0
        ):
            _fail("shortlist summary metric is outside its registered range")
        normalized_summaries[method_id] = summary

    families = load_config()["offline_screen"]["shortlist"]["families"]
    rankings = value.get("family_rankings")
    selected_by_family = value.get("selected_by_family")
    if (
        not isinstance(rankings, Mapping)
        or not isinstance(selected_by_family, Mapping)
        or set(rankings) != set(families)
        or set(selected_by_family) != set(families)
    ):
        _fail("shortlist method families changed")
    for family, candidates in families.items():
        ranking = rankings[family]
        expected_ranking = sorted(
            candidates,
            key=lambda method_id: (
                float(normalized_summaries[method_id]["mean_exact_action_regret"]),
                -float(normalized_summaries[method_id]["mean_exact_optimal_action_rate"]),
                float(normalized_summaries[method_id]["mean_logical_nodes"]),
                method_id,
            ),
        )
        if (
            not isinstance(ranking, list)
            or ranking != expected_ranking
            or selected_by_family[family] != expected_ranking[0]
        ):
            _fail("shortlist family selection is inconsistent")
    digest = require_sha256(value.get("shortlist_lock_sha256"), label="shortlist lock")
    unsigned = dict(value)
    unsigned.pop("shortlist_lock_sha256", None)
    if canonical_sha256(unsigned) != digest:
        _fail("shortlist lock digest does not match its content")
    return dict(value)


def validate_shortlist_lock_from_sources(
    value: Mapping[str, Any],
    *,
    screen_rows: Sequence[Mapping[str, Any]],
    screen_receipts: Sequence[Mapping[str, Any]],
    snapshot_manifest: Mapping[str, Any],
    root_manifest: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Rebuild the S0 decision; a self-consistent summary is not formal evidence."""

    validated = validate_shortlist_lock(value)
    expected = build_shortlist_lock(
        screen_rows=screen_rows,
        screen_receipts=screen_receipts,
        snapshot_manifest=snapshot_manifest,
        root_manifest=root_manifest,
        model_manifest=model_manifest,
    )
    if validated != expected:
        _fail("shortlist lock is not the exact decision rebuilt from supplied S0 sources")
    return validated
