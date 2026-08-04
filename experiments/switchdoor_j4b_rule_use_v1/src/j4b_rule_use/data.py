from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

from .common import (
    ContractError,
    package_root,
    read_json,
    read_jsonl,
    refuse_existing,
    sha256_file,
    stable_digest,
    unique_by,
    write_json,
    write_jsonl,
)
from .config import EXPECTED_PROBES, load_config
from .dsl import RULE_FIELDS, artifact_for_rule, flip_mapping, flip_response, normalize_rule
from .executor import apply_rule, validate_state


SOURCE_SAMPLES = Path("data/source/samples.jsonl")
SOURCE_PROBES = Path("data/source/probes.jsonl")
SOURCE_RECEIPT = Path("data/source/receipt.json")


def _source_paths(root: Path) -> tuple[Path, Path, Path]:
    return root / SOURCE_SAMPLES, root / SOURCE_PROBES, root / SOURCE_RECEIPT


def _rank(values: list[str], salt: str) -> list[str]:
    return sorted(values, key=lambda value: (stable_digest(salt, value), value))


def _probe_matches(
    probe: Mapping[str, Any], *, switch: str, door_value: str
) -> bool:
    query = probe.get("query")
    if not isinstance(query, Mapping) or query.get("action") != "interact":
        return False
    doors = query.get("doors")
    if doors != {"red": door_value, "blue": door_value}:
        return False
    chosen = query.get(f"{switch}_switch_cell")
    other = query.get(f"{'blue' if switch == 'red' else 'red'}_switch_cell")
    return query.get("agent_cell") == chosen and chosen != other


def import_j4a_source(
    j4a_package: str | Path, *, base: str | Path | None = None
) -> dict[str, Any]:
    """Freeze the label-independent 16-root J4B subset from J4A data."""

    root = package_root() if base is None else Path(base)
    config = load_config(root)
    source_root = Path(j4a_package)
    labels_path = source_root / "data/scorer_only/labels.jsonl"
    probes_path = source_root / "data/scorer_only/probes.jsonl"
    source_receipt_path = source_root / "data/subset_receipt.json"
    if not labels_path.is_file() or not probes_path.is_file():
        raise ContractError("J4A package lacks scorer-only labels/probes")
    labels = read_jsonl(labels_path)
    probes = read_jsonl(probes_path)
    source_receipt = read_json(source_receipt_path)
    if not isinstance(source_receipt, Mapping):
        raise ContractError("J4A subset receipt is malformed")

    labels_by_sample = unique_by(labels, "sample_id", label="J4A label")
    by_root: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for label in labels_by_sample.values():
        root_id = label.get("root_id")
        if not isinstance(root_id, str) or not root_id:
            raise ContractError("J4A label has invalid root_id")
        by_root[root_id].append(label)
    source = config["source"]
    if len(by_root) != int(source["source_root_count"]):
        raise ContractError("J4A source root count differs from J4B config")
    for root_id, rows in by_root.items():
        if len(rows) != 4 or {row.get("gold_rule_id") for row in rows} != set(
            RULE_FIELDS
        ):
            raise ContractError(f"J4A root is not C0-C3 complete: {root_id}")

    all_root_ids = sorted(by_root)
    selected_roots = _rank(all_root_ids, str(source["selection_salt"]))[
        : int(source["root_count"])
    ]
    switch_rank = _rank(selected_roots, str(source["switch_assignment_salt"]))
    midpoint = len(switch_rank) // 2
    red_roots = set(switch_rank[:midpoint])
    switch_by_root = {
        root_id: ("red" if root_id in red_roots else "blue")
        for root_id in selected_roots
    }

    probes_by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for probe in probes:
        sample_id = probe.get("sample_id")
        if isinstance(sample_id, str):
            probes_by_sample[sample_id].append(probe)

    sample_rows: list[dict[str, Any]] = []
    probe_rows: list[dict[str, Any]] = []
    for root_id in selected_roots:
        switch = switch_by_root[root_id]
        for label in sorted(by_root[root_id], key=lambda row: str(row["gold_rule_id"])):
            sample_id = str(label["sample_id"])
            rule_id = str(label["gold_rule_id"])
            artifact = normalize_rule(label["gold_artifact"])
            if artifact != artifact_for_rule(rule_id):
                raise ContractError("J4A label rule ID and artifact disagree")
            sample_rows.append(
                {
                    "schema_version": 1,
                    "sample_id": sample_id,
                    "root_id": root_id,
                    "gold_rule_id": rule_id,
                    "gold_artifact": artifact,
                    "agent_on_switch": switch,
                }
            )
            candidates = probes_by_sample.get(sample_id, [])
            definitions = (
                ("mapping_both_closed", "closed"),
                ("response_both_open", "open"),
            )
            for role, door_value in definitions:
                matches = [
                    probe
                    for probe in candidates
                    if _probe_matches(probe, switch=switch, door_value=door_value)
                ]
                if len(matches) != 1:
                    raise ContractError(
                        f"expected exactly one {role} probe for {sample_id}, got {len(matches)}"
                    )
                source_probe = matches[0]
                state = {
                    "agent_on_switch": switch,
                    "doors_before": {"red": door_value, "blue": door_value},
                }
                gold_next = source_probe.get("gold_next_doors")
                if not isinstance(gold_next, Mapping):
                    raise ContractError("J4A probe lacks gold_next_doors")
                expected = apply_rule(state, artifact)
                if dict(gold_next) != expected:
                    raise ContractError("J4A probe and fixed executor disagree")
                probe_rows.append(
                    {
                        "schema_version": 1,
                        "probe_id": f"{sample_id}__{role}",
                        "source_probe_id": str(source_probe["probe_id"]),
                        "sample_id": sample_id,
                        "root_id": root_id,
                        "probe_role": role,
                        "state": state,
                        "action": "INTERACT",
                        "gold_next_doors": expected,
                    }
                )

    samples_path, selected_probes_path, receipt_path = _source_paths(root)
    refuse_existing((samples_path, selected_probes_path, receipt_path))
    write_jsonl(samples_path, sample_rows)
    write_jsonl(selected_probes_path, probe_rows)
    receipt = {
        "schema_version": 1,
        "source_protocol_id": config["source"]["j4a_protocol_id"],
        "source_root_ids": all_root_ids,
        "selected_root_ids": selected_roots,
        "red_switch_root_ids": sorted(red_roots),
        "blue_switch_root_ids": sorted(set(selected_roots) - red_roots),
        "source_labels_sha256": sha256_file(labels_path),
        "source_probes_sha256": sha256_file(probes_path),
        "source_subset_receipt_sha256": sha256_file(source_receipt_path),
        "samples_sha256": sha256_file(samples_path),
        "probes_sha256": sha256_file(selected_probes_path),
        "counts": {
            "source_roots": len(all_root_ids),
            "selected_roots": len(selected_roots),
            "samples": len(sample_rows),
            "probes": len(probe_rows),
        },
    }
    write_json(receipt_path, receipt)
    return audit_source(base=root)


def audit_source(*, base: str | Path | None = None) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    samples_path, probes_path, receipt_path = _source_paths(root)
    samples = read_jsonl(samples_path)
    probes = read_jsonl(probes_path)
    receipt = read_json(receipt_path)
    if not isinstance(receipt, Mapping):
        raise ContractError("source receipt is malformed")
    source = config["source"]
    source_root_ids = receipt.get("source_root_ids")
    if (
        receipt.get("schema_version") != 1
        or receipt.get("source_protocol_id") != source["j4a_protocol_id"]
        or not isinstance(source_root_ids, list)
        or len(source_root_ids) != int(source["source_root_count"])
        or any(not isinstance(value, str) or not value for value in source_root_ids)
        or len(set(source_root_ids)) != len(source_root_ids)
    ):
        raise ContractError("source receipt identity/root population differs")
    expected_roots = _rank(
        list(source_root_ids), str(source["selection_salt"])
    )[: int(source["root_count"])]
    if receipt.get("selected_root_ids") != expected_roots:
        raise ContractError("selected roots do not match the registered hash selection")
    switch_rank = _rank(expected_roots, str(source["switch_assignment_salt"]))
    midpoint = len(switch_rank) // 2
    expected_red = set(switch_rank[:midpoint])
    expected_blue = set(expected_roots) - expected_red
    expected_samples = int(source["root_count"]) * int(source["rules_per_root"])
    expected_probes = expected_samples * int(source["probes_per_sample"])
    if (
        receipt.get("red_switch_root_ids") != sorted(expected_red)
        or receipt.get("blue_switch_root_ids") != sorted(expected_blue)
        or receipt.get("counts")
        != {
            "source_roots": int(source["source_root_count"]),
            "selected_roots": int(source["root_count"]),
            "samples": expected_samples,
            "probes": expected_probes,
        }
    ):
        raise ContractError("source receipt switch assignment/counts differ")
    if (
        receipt.get("samples_sha256") != sha256_file(samples_path)
        or receipt.get("probes_sha256") != sha256_file(probes_path)
    ):
        raise ContractError("frozen source files differ from their receipt")

    samples_by_id = unique_by(samples, "sample_id", label="source sample")
    probes_by_id = unique_by(probes, "probe_id", label="source probe")
    by_root: dict[str, list[dict[str, Any]]] = defaultdict(list)
    probes_by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples_by_id.values():
        root_id = sample.get("root_id")
        if not isinstance(root_id, str) or root_id not in expected_roots:
            raise ContractError("source sample lies outside selected roots")
        rule_id = sample.get("gold_rule_id")
        if rule_id not in RULE_FIELDS or normalize_rule(sample["gold_artifact"]) != artifact_for_rule(
            str(rule_id)
        ):
            raise ContractError("source sample has inconsistent rule label")
        if sample.get("agent_on_switch") not in {"red", "blue"}:
            raise ContractError("source sample has invalid switch assignment")
        by_root[root_id].append(sample)
    for probe in probes_by_id.values():
        sample_id = probe.get("sample_id")
        if not isinstance(sample_id, str) or sample_id not in samples_by_id:
            raise ContractError("source probe has no source sample")
        if probe.get("root_id") != samples_by_id[sample_id]["root_id"]:
            raise ContractError("source probe root differs from its sample")
        probes_by_sample[sample_id].append(probe)

    if len(by_root) != int(source["root_count"]):
        raise ContractError("frozen source root count differs")
    switches: dict[str, str] = {}
    for root_id, root_samples in by_root.items():
        if len(root_samples) != 4 or {row["gold_rule_id"] for row in root_samples} != set(
            RULE_FIELDS
        ):
            raise ContractError("a selected root is not C0-C3 complete")
        root_switches = {str(row["agent_on_switch"]) for row in root_samples}
        if len(root_switches) != 1:
            raise ContractError("switch assignment varies inside one root")
        switches[root_id] = root_switches.pop()
    if list(switches.values()).count("red") != len(switches) // 2:
        raise ContractError("selected roots are not balanced across switch colors")
    if {
        root_id for root_id, switch in switches.items() if switch == "red"
    } != expected_red or {
        root_id for root_id, switch in switches.items() if switch == "blue"
    } != expected_blue:
        raise ContractError("source samples differ from registered switch assignment")

    for sample_id, sample in samples_by_id.items():
        sample_probes = probes_by_sample.get(sample_id, [])
        if len(sample_probes) != int(source["probes_per_sample"]):
            raise ContractError("a source sample lacks the two registered probes")
        by_role = {str(probe.get("probe_role")): probe for probe in sample_probes}
        if set(by_role) != set(EXPECTED_PROBES):
            raise ContractError("source probe roles differ")
        gold = normalize_rule(sample["gold_artifact"])
        for role, probe in by_role.items():
            state = validate_state(probe["state"])
            expected_value = "closed" if role == "mapping_both_closed" else "open"
            if state["doors_before"] != {"red": expected_value, "blue": expected_value}:
                raise ContractError("probe initial door state differs from its role")
            if state["agent_on_switch"] != sample["agent_on_switch"]:
                raise ContractError("probe switch differs from its source sample")
            if probe.get("action") != "INTERACT":
                raise ContractError("J4B source probe action must be INTERACT")
            if probe.get("gold_next_doors") != apply_rule(state, gold):
                raise ContractError("source gold consequence differs from executor")
        mapping_state = by_role["mapping_both_closed"]["state"]
        if apply_rule(mapping_state, gold) == apply_rule(mapping_state, flip_mapping(gold)):
            raise ContractError("mapping intervention is not behaviorally discriminative")
        response_state = by_role["response_both_open"]["state"]
        if apply_rule(response_state, gold) == apply_rule(
            response_state, flip_response(gold)
        ):
            raise ContractError("response intervention is not behaviorally discriminative")

    if len(samples) != expected_samples or len(probes) != expected_probes:
        raise ContractError("frozen source denominator differs")
    return {
        "pass": True,
        "roots": len(by_root),
        "samples": len(samples),
        "probes": len(probes),
        "red_switch_roots": list(switches.values()).count("red"),
        "blue_switch_roots": list(switches.values()).count("blue"),
        "performance_gate": None,
    }
