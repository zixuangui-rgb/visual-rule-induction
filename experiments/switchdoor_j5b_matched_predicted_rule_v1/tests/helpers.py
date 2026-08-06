from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

from j5b_matched.common import sha256_file, sha256_json, write_json, write_jsonl
from j5b_matched.config import CONDITIONS, load_config
from j5b_matched.evidence import (
    OBSERVED,
    PREDICTED,
    _observer_record,
    build_bundle,
)


PACKAGE = Path(__file__).resolve().parents[1]


def digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def empty_registry(path: Path) -> Path:
    write_json(
        path,
        {
            "schema_version": 1,
            "algorithm": "d4_geometry_plus_global_red_blue_exchange_v1",
            "source_count": 0,
            "unique_orbit_count": 0,
            "unique_png_count": 0,
            "sources": [],
            "orbit_hashes": [],
            "png_hashes": [],
        },
    )
    return path


def decoded_rule(rule_id: str) -> list[dict[str, int]]:
    """Return one unambiguous two-INTERACT red-switch trajectory."""

    if rule_id not in {"C0", "C1", "C2", "C3"}:
        raise ValueError(rule_id)
    cross = rule_id in {"C2", "C3"}
    toggle = rule_id in {"C1", "C3"}
    first = (0, 1) if cross else (1, 0)
    second = (0, 0) if toggle else first
    door_states = ((0, 0), first, second)
    return [
        {
            "agent_position": 8,
            "red_switch_position": 8,
            "blue_switch_position": 9,
            "red_door_position": 15,
            "red_door_state": red,
            "blue_door_position": 16,
            "blue_door_state": blue,
        }
        for red, blue in door_states
    ]


def bundle_for_rule(rule_id: str, *, q0_sha256: str | None = None) -> dict[str, Any]:
    decoded = decoded_rule(rule_id)
    return build_bundle(
        {0: decoded, 1: decoded, 2: decoded},
        q0_sha256=q0_sha256 or digest(f"q0:{rule_id}"),
    )


def public_sample(sample_id: str, *, split: str, root_id: str) -> dict[str, Any]:
    # Q0 is root-bound so all C0-C3 samples within one root share the same
    # anonymous observer ordering, matching the formal generator.
    support = [digest(f"{sample_id}:h{index}") for index in range(3)]
    query = [
        digest(f"{root_id}:q0"),
        *[digest(f"{sample_id}:q{index}") for index in (1, 2)],
    ]

    def frame(value: str, time_index: int) -> dict[str, Any]:
        return {
            "t": time_index,
            "frame_id": value,
            "image_path": f"images/{value}.png",
            "png_sha256": value,
        }

    return {
        "schema_version": 1,
        "sample_id": sample_id,
        "split": split,
        "paths": {
            "latent_source_frames": {
                "payload": {
                    "schema_version": 1,
                    "support_history": {
                        "frames": [frame(value, index) for index, value in enumerate(support)],
                        "actions": ["interact", "interact"],
                    },
                    "query_context": {
                        "frames": [frame(value, index) for index, value in enumerate(query)],
                        "actions": ["interact", "interact"],
                    },
                }
            }
        },
    }


def source_hashes(sample: Mapping[str, Any], condition: str) -> list[str]:
    payload = sample["paths"]["latent_source_frames"]["payload"]
    support = payload["support_history"]["frames"]
    query = payload["query_context"]["frames"]
    if condition == PREDICTED:
        return [*[row["png_sha256"] for row in support], query[0]["png_sha256"]]
    if condition == OBSERVED:
        return [row["png_sha256"] for row in query]
    raise ValueError(condition)


def write_synthetic_evidence(
    evidence_dir: Path,
    *,
    data_dir: Path,
    split: str = "development",
    different_conditions: bool = False,
) -> list[dict[str, Any]]:
    """Write a schema-faithful, model-free evidence fixture.

    It deliberately exercises provenance, matched condition pairing and the
    same-root history-mask invariant without pretending to be V-JEPA output.
    """

    config = load_config(PACKAGE)
    samples = []
    labels = []
    root_id = "synthetic_root"
    for rule_id in ("C0", "C1", "C2", "C3"):
        sample_id = f"synthetic_{rule_id.lower()}"
        samples.append(public_sample(sample_id, split=split, root_id=root_id))
        labels.append(
            {
                "schema_version": 1,
                "sample_id": sample_id,
                "root_id": root_id,
                "split": split,
                "gold_rule_id": rule_id,
            }
        )
    write_jsonl(data_dir / "public" / f"{split}_samples.jsonl", samples)
    write_jsonl(data_dir / "scorer_only" / f"{split}_labels.jsonl", labels)

    frontend_id = "j5b-front-end-sha256:" + sha256_json(
        {
            "front_end": config["front_end"],
            "matching_contract": config["matching_contract"],
        }
    )
    evidence_rows = []
    diagnostics = []
    history_mask = bundle_for_rule(
        "C0", q0_sha256=digest(f"{root_id}:q0")
    )
    for sample, label in zip(samples, labels, strict=True):
        rule_id = str(label["gold_rule_id"])
        predicted = bundle_for_rule(rule_id, q0_sha256=digest(f"{root_id}:q0"))
        observed_rule = "C0" if different_conditions and rule_id != "C0" else rule_id
        observed = bundle_for_rule(observed_rule, q0_sha256=digest(f"{root_id}:q0"))
        for condition, payload in ((PREDICTED, predicted), (OBSERVED, observed)):
            evidence_rows.append(
                {
                    "schema_version": 1,
                    "sample_id": sample["sample_id"],
                    "condition": condition,
                    "frontend_id": frontend_id,
                    "source_frame_sha256": source_hashes(sample, condition),
                    "payload": payload,
                }
            )
        diagnostic_record = _observer_record(
            decoded_rule(rule_id), record_id="diagnostic"
        )
        diagnostics.append(
            {
                "schema_version": 1,
                "sample_id": sample["sample_id"],
                "q0_sha256": digest(f"{root_id}:q0"),
                "history_mask_payload": history_mask,
                "query_action_substitution": "MOVE_UP,MOVE_UP",
                "query_action_substitution_payload": predicted,
                "full_3x3_records": [
                    {
                        "predictor_seed": predictor_seed,
                        "probe_seed": probe_seed,
                        "record": diagnostic_record,
                    }
                    for predictor_seed in (2026073101, 2026073102, 2026073103)
                    for probe_seed in (2026072901, 2026072902, 2026072903)
                ],
            }
        )
    evidence_rows.sort(key=lambda row: (row["sample_id"], row["condition"]))
    diagnostics.sort(key=lambda row: row["sample_id"])
    write_jsonl(evidence_dir / "evidence.jsonl", evidence_rows)
    write_jsonl(evidence_dir / "diagnostics.jsonl", diagnostics)
    write_json(
        evidence_dir / "receipt.json",
        {
            "schema_version": 1,
            "protocol_id": config["protocol_id"],
            "split": split,
            "sample_count": 4,
            "evidence_rows": 8,
            "conditions": list(CONDITIONS),
            "records_per_condition": 3,
            "frontend_id": frontend_id,
            "evidence_sha256": sha256_file(evidence_dir / "evidence.jsonl"),
            "diagnostics_sha256": sha256_file(evidence_dir / "diagnostics.jsonl"),
            "warning_counts": {},
            "performance_gate": None,
        },
    )
    return labels
