from __future__ import annotations

import hashlib
import random
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from .common import (
    ContractError,
    canonical_json,
    package_root,
    read_json,
    read_jsonl,
    safe_resolve,
    sha256_file,
    sha256_json,
    unique_by,
    write_json,
    write_jsonl,
)
from .config import CONDITIONS, load_config
from .predictor import ACTION_INDEX, load_predictor, predict_two_step
from .vjepa_observer import VJEPAProbeObserver


PREDICTED = "predicted_query_matched"
OBSERVED = "observed_query_matched"
ALLOWED_WARNINGS = {
    "agent_switch_relation_unresolved",
    "object_position_collision",
}
FORBIDDEN_KEY_FRAGMENTS = (
    "answer",
    "condition",
    "gold",
    "label",
    "path",
    "root",
    "rule",
    "sample",
    "scorer",
    "source",
    "target",
    "task",
)
FORBIDDEN_ANSWER_VALUES = {
    "C0",
    "C1",
    "C2",
    "C3",
    "same_color",
    "cross_color",
    "open_only",
    "toggle",
}


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _cell(index: int) -> list[int]:
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < 49:
        raise ContractError("decoded cell index is outside the 7x7 grid")
    return [index // 7, index % 7]


def _observer_record(
    decoded: Sequence[Mapping[str, int]], *, record_id: str
) -> dict[str, Any]:
    if len(decoded) != 3:
        raise ContractError("one matched reading needs exactly Q0/Q1/Q2")
    q0 = decoded[0]
    expected_fields = {
        "agent_position",
        "red_switch_position",
        "blue_switch_position",
        "red_door_position",
        "red_door_state",
        "blue_door_position",
        "blue_door_state",
    }
    if any(set(state) != expected_fields for state in decoded):
        raise ContractError("decoded probe state fields differ")
    positions = {
        "red_switch": q0["red_switch_position"],
        "blue_switch": q0["blue_switch_position"],
        "red_door": q0["red_door_position"],
        "blue_door": q0["blue_door_position"],
    }
    warnings: list[str] = []
    if len(set(positions.values())) != 4:
        warnings.append("object_position_collision")
    on_red = q0["agent_position"] == positions["red_switch"]
    on_blue = q0["agent_position"] == positions["blue_switch"]
    if on_red == on_blue:
        warnings.append("agent_switch_relation_unresolved")
    return {
        "record_id": record_id,
        "actions": ["interact", "interact"],
        "low_level_warnings": sorted(warnings),
        "scene": {
            "red_switch_cell": _cell(positions["red_switch"]),
            "blue_switch_cell": _cell(positions["blue_switch"]),
            "red_door_cell": _cell(positions["red_door"]),
            "blue_door_cell": _cell(positions["blue_door"]),
        },
        "trajectory": [
            {
                "t": index,
                # INTERACT does not move. Reusing the Q0 localization matches
                # the frozen pre-LLM readout and prevents noisy position drift
                # from becoming a hidden condition difference.
                "agent_cell": _cell(q0["agent_position"]),
                "doors": {
                    "red": "open" if state["red_door_state"] else "closed",
                    "blue": "open" if state["blue_door_state"] else "closed",
                },
            }
            for index, state in enumerate(decoded)
        ],
    }


def _shared_order(q0_sha256: str) -> list[int]:
    if not _is_sha256(q0_sha256):
        raise ContractError("Q0 identity must be a SHA-256")
    order = [0, 1, 2]
    digest = hashlib.sha256(f"{q0_sha256}|j5b-matched-order-v1".encode()).digest()
    random.Random(int.from_bytes(digest[:8], "big")).shuffle(order)
    return order


def build_bundle(
    decoded_by_pair: Mapping[int, Sequence[Mapping[str, int]]],
    *,
    q0_sha256: str,
) -> dict[str, Any]:
    if set(decoded_by_pair) != {0, 1, 2}:
        raise ContractError("matched bundle needs pair indices 0,1,2")
    order = _shared_order(q0_sha256)
    bundle = {
        "schema_version": 1,
        "observer_count": 3,
        "observer_records": [
            _observer_record(
                decoded_by_pair[pair_index], record_id=f"reading_{visible_index:02d}"
            )
            for visible_index, pair_index in enumerate(order)
        ],
    }
    validate_bundle(bundle)
    assert_model_payload_safe(bundle)
    return bundle


def _validate_cell(value: Any, *, label: str) -> None:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
        or any(not 0 <= item < 7 for item in value)
    ):
        raise ContractError(f"invalid 7x7 cell: {label}")


def validate_bundle(value: Mapping[str, Any]) -> dict[str, Any]:
    if set(value) != {"schema_version", "observer_count", "observer_records"}:
        raise ContractError("matched evidence bundle fields differ")
    records = value.get("observer_records")
    if (
        value.get("schema_version") != 1
        or value.get("observer_count") != 3
        or not isinstance(records, list)
        or len(records) != 3
    ):
        raise ContractError("matched evidence record count differs")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping) or set(record) != {
            "record_id", "actions", "low_level_warnings", "scene", "trajectory"
        }:
            raise ContractError(f"matched evidence record fields differ: {index}")
        if record.get("record_id") != f"reading_{index:02d}":
            raise ContractError("anonymous record order differs")
        if record.get("actions") != ["interact", "interact"]:
            raise ContractError("matched evidence action sequence differs")
        warnings = record.get("low_level_warnings")
        if (
            not isinstance(warnings, list)
            or warnings != sorted(warnings)
            or len(set(warnings)) != len(warnings)
            or not set(warnings).issubset(ALLOWED_WARNINGS)
        ):
            raise ContractError("matched evidence warning contract differs")
        scene = record.get("scene")
        if not isinstance(scene, Mapping) or set(scene) != {
            "red_switch_cell", "blue_switch_cell", "red_door_cell", "blue_door_cell"
        }:
            raise ContractError("matched evidence scene fields differ")
        for key, cell in scene.items():
            _validate_cell(cell, label=f"record[{index}].scene.{key}")
        trajectory = record.get("trajectory")
        if not isinstance(trajectory, list) or len(trajectory) != 3:
            raise ContractError("matched evidence trajectory length differs")
        for time_index, state in enumerate(trajectory):
            if (
                not isinstance(state, Mapping)
                or set(state) != {"t", "agent_cell", "doors"}
                or state.get("t") != time_index
            ):
                raise ContractError("matched evidence trajectory state differs")
            _validate_cell(state.get("agent_cell"), label="trajectory.agent_cell")
            doors = state.get("doors")
            if (
                not isinstance(doors, Mapping)
                or set(doors) != {"red", "blue"}
                or any(item not in {"open", "closed"} for item in doors.values())
            ):
                raise ContractError("matched evidence door state differs")
    return dict(value)


def assert_model_payload_safe(value: Any, *, path: str = "payload") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            lowered = str(key).lower()
            if any(fragment in lowered for fragment in FORBIDDEN_KEY_FRAGMENTS):
                raise ContractError(f"model payload contains forbidden key: {path}.{key}")
            assert_model_payload_safe(child, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            assert_model_payload_safe(child, path=f"{path}[{index}]")
    elif isinstance(value, str) and value in FORBIDDEN_ANSWER_VALUES:
        raise ContractError(f"model payload contains forbidden answer value: {path}")


def _source_trace(row: Mapping[str, Any]) -> dict[str, Any]:
    if set(row) != {"schema_version", "sample_id", "split", "paths"}:
        raise ContractError("public sample fields differ")
    sample_id = row.get("sample_id")
    paths = row.get("paths")
    wrapped = paths.get("latent_source_frames") if isinstance(paths, Mapping) else None
    payload = wrapped.get("payload") if isinstance(wrapped, Mapping) else None
    if not isinstance(sample_id, str) or not isinstance(payload, Mapping):
        raise ContractError("public latent source is missing")
    support = payload.get("support_history")
    query = payload.get("query_context")
    if (
        not isinstance(support, Mapping)
        or support.get("actions") != ["interact", "interact"]
        or not isinstance(support.get("frames"), list)
        or len(support["frames"]) != 3
        or not isinstance(query, Mapping)
        or query.get("actions") != ["interact", "interact"]
        or not isinstance(query.get("frames"), list)
        or len(query["frames"]) != 3
    ):
        raise ContractError("public source transition chain differs")
    frames = [*support["frames"], *query["frames"]]
    for frame in frames:
        if not isinstance(frame, Mapping) or not _is_sha256(frame.get("png_sha256")):
            raise ContractError("public source frame identity differs")
    return {
        "sample_id": sample_id,
        "support": list(support["frames"]),
        "query": list(query["frames"]),
    }


def _encoded_frame(
    observer: VJEPAProbeObserver,
    data_root: Path,
    frame: Mapping[str, Any],
) -> Any:
    path = safe_resolve(data_root / "public", str(frame["image_path"]))
    if not path.is_file() or sha256_file(path) != frame["png_sha256"]:
        raise ContractError("source PNG is missing or corrupt")
    result = observer.feature_with_metadata(path)
    if result.get("png_sha256") != frame["png_sha256"]:
        raise ContractError("encoder returned the wrong PNG identity")
    return result["feature"]


def _predict_sequence(
    model: Any,
    residual_scale: float,
    support: Sequence[Any],
    q0: Any,
    *,
    device: str,
    history_valid: bool,
    query_action_index: int,
) -> tuple[Any, Any, Any]:
    import torch

    before = torch.stack((support[0][0], support[1][0]), dim=0).unsqueeze(0).to(device)
    after = torch.stack((support[1][0], support[2][0]), dim=0).unsqueeze(0).to(device)
    action = torch.full((1, 2), ACTION_INDEX["interact"], dtype=torch.long, device=device)
    valid = torch.full((1, 2), bool(history_valid), dtype=torch.bool, device=device)
    current = q0.to(device)
    with torch.inference_mode():
        context = model.encode_history(before, action, after, valid)
        q1, q2 = predict_two_step(
            model,
            context,
            current,
            residual_scale=residual_scale,
            action_index=query_action_index,
        )
    return current.detach().cpu(), q1.detach().cpu(), q2.detach().cpu()


def create_verified_runtime(
    *,
    vjepa_source_root: str | Path,
    encoder_checkpoint: str | Path,
    probe_paths: Mapping[int, str | Path],
    predictor_paths: Mapping[int, str | Path],
    feature_cache: str | Path,
    device: str,
    base: str | Path | None = None,
) -> tuple[VJEPAProbeObserver, dict[int, tuple[Any, float]], str]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    encoder = config["front_end"]["encoder"]
    observer = VJEPAProbeObserver(
        source_root=vjepa_source_root,
        checkpoint_path=encoder_checkpoint,
        cache_dir=feature_cache,
        probe_paths=probe_paths,
        expected_source_commit=encoder["source_commit"],
        expected_checkpoint_sha256=encoder["checkpoint_sha256"],
        expected_probe_sha256={
            int(row["seed"]): str(row["sha256"])
            for row in config["front_end"]["probes"]
        },
        device=device,
    )
    observer.load()
    predictor_device = str(observer.device)
    predictors: dict[int, tuple[Any, float]] = {}
    for row in config["front_end"]["predictors"]:
        seed = int(row["seed"])
        if seed not in predictor_paths:
            raise ContractError(f"missing frozen predictor path: {seed}")
        predictors[seed] = load_predictor(
            predictor_paths[seed],
            expected_sha256=str(row["sha256"]),
            model_config=config["front_end"]["predictor_model"],
            device=predictor_device,
        )
    return observer, predictors, predictor_device


def export_evidence(
    *,
    split: str,
    data_dir: str | Path,
    output_dir: str | Path,
    observer: VJEPAProbeObserver,
    predictors: Mapping[int, tuple[Any, float]],
    predictor_device: str,
    base: str | Path | None = None,
) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    if split not in {"development", "confirmation"}:
        raise ContractError("evidence split must be development or confirmation")
    data_root = Path(data_dir)
    samples = read_jsonl(data_root / "public" / f"{split}_samples.jsonl")
    destination = Path(output_dir)
    if destination.exists() and any(destination.iterdir()):
        raise ContractError("refusing to overwrite a non-empty evidence directory")
    destination.mkdir(parents=True, exist_ok=True)
    pairs = config["matching_contract"]["pairs"]
    rows: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    warning_counts: Counter[str] = Counter()
    frontend_id = "j5b-front-end-sha256:" + sha256_json(
        {
            "front_end": config["front_end"],
            "matching_contract": config["matching_contract"],
        }
    )
    for public in samples:
        trace = _source_trace(public)
        support = [
            _encoded_frame(observer, data_root, frame) for frame in trace["support"]
        ]
        actual_query = [
            _encoded_frame(observer, data_root, frame) for frame in trace["query"]
        ]
        q0_hash = str(trace["query"][0]["png_sha256"])
        observed_by_pair: dict[int, list[dict[str, int]]] = {}
        predicted_by_pair: dict[int, list[dict[str, int]]] = {}
        history_mask_by_pair: dict[int, list[dict[str, int]]] = {}
        action_sub_by_pair: dict[int, list[dict[str, int]]] = {}
        full_3x3: list[dict[str, Any]] = []
        predicted_latents_by_seed: dict[int, tuple[Any, Any, Any]] = {}
        for pair in pairs:
            pair_index = int(pair["pair_index"])
            predictor_seed = int(pair["predictor_seed"])
            probe_seed = int(pair["probe_seed"])
            model, residual_scale = predictors[predictor_seed]
            predicted_latents = _predict_sequence(
                model,
                residual_scale,
                support,
                actual_query[0],
                device=predictor_device,
                history_valid=True,
                query_action_index=ACTION_INDEX["interact"],
            )
            predicted_latents_by_seed[predictor_seed] = predicted_latents
            masked_latents = _predict_sequence(
                model,
                residual_scale,
                support,
                actual_query[0],
                device=predictor_device,
                history_valid=False,
                query_action_index=ACTION_INDEX["interact"],
            )
            action_sub_latents = _predict_sequence(
                model,
                residual_scale,
                support,
                actual_query[0],
                device=predictor_device,
                history_valid=True,
                query_action_index=ACTION_INDEX["move_up"],
            )
            observed_by_pair[pair_index] = [
                observer.decode_feature(value, probe_seed=probe_seed)
                for value in actual_query
            ]
            predicted_by_pair[pair_index] = [
                observer.decode_feature(value, probe_seed=probe_seed)
                for value in predicted_latents
            ]
            history_mask_by_pair[pair_index] = [
                observer.decode_feature(value, probe_seed=probe_seed)
                for value in masked_latents
            ]
            action_sub_by_pair[pair_index] = [
                observer.decode_feature(value, probe_seed=probe_seed)
                for value in action_sub_latents
            ]
        for predictor_seed, latents in sorted(predicted_latents_by_seed.items()):
            for probe in config["front_end"]["probes"]:
                probe_seed = int(probe["seed"])
                full_3x3.append(
                    {
                        "predictor_seed": predictor_seed,
                        "probe_seed": probe_seed,
                        "record": _observer_record(
                            [
                                observer.decode_feature(value, probe_seed=probe_seed)
                                for value in latents
                            ],
                            record_id="diagnostic",
                        ),
                    }
                )
        predicted_bundle = build_bundle(predicted_by_pair, q0_sha256=q0_hash)
        observed_bundle = build_bundle(observed_by_pair, q0_sha256=q0_hash)
        history_mask_bundle = build_bundle(history_mask_by_pair, q0_sha256=q0_hash)
        action_sub_bundle = build_bundle(action_sub_by_pair, q0_sha256=q0_hash)
        for condition, bundle, source_hashes in (
            (
                PREDICTED,
                predicted_bundle,
                [
                    *[str(frame["png_sha256"]) for frame in trace["support"]],
                    q0_hash,
                ],
            ),
            (
                OBSERVED,
                observed_bundle,
                [str(frame["png_sha256"]) for frame in trace["query"]],
            ),
        ):
            for record in bundle["observer_records"]:
                warning_counts.update(record["low_level_warnings"])
            rows.append(
                {
                    "schema_version": 1,
                    "sample_id": trace["sample_id"],
                    "condition": condition,
                    "frontend_id": frontend_id,
                    "source_frame_sha256": source_hashes,
                    "payload": bundle,
                }
            )
        diagnostics.append(
            {
                "schema_version": 1,
                "sample_id": trace["sample_id"],
                "q0_sha256": q0_hash,
                "history_mask_payload": history_mask_bundle,
                "query_action_substitution": "MOVE_UP,MOVE_UP",
                "query_action_substitution_payload": action_sub_bundle,
                "full_3x3_records": full_3x3,
            }
        )
    rows.sort(key=lambda row: (str(row["sample_id"]), str(row["condition"])))
    diagnostics.sort(key=lambda row: str(row["sample_id"]))
    write_jsonl(destination / "evidence.jsonl", rows)
    write_jsonl(destination / "diagnostics.jsonl", diagnostics)
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "split": split,
        "sample_count": len(samples),
        "evidence_rows": len(rows),
        "conditions": list(CONDITIONS),
        "records_per_condition": 3,
        "frontend_id": frontend_id,
        "evidence_sha256": sha256_file(destination / "evidence.jsonl"),
        "diagnostics_sha256": sha256_file(destination / "diagnostics.jsonl"),
        "warning_counts": dict(sorted(warning_counts.items())),
        "performance_gate": None,
    }
    write_json(destination / "receipt.json", receipt)
    audit_evidence(
        evidence_dir=destination,
        data_dir=data_root,
        split=split,
        base=root,
        check_history_mask=False,
    )
    return receipt


def load_evidence(
    evidence_dir: str | Path,
    *,
    expected_samples: Mapping[str, Mapping[str, Any]],
    config: Mapping[str, Any],
) -> dict[tuple[str, str], dict[str, Any]]:
    rows = read_jsonl(Path(evidence_dir) / "evidence.jsonl")
    result: dict[tuple[str, str], dict[str, Any]] = {}
    frontend_id = "j5b-front-end-sha256:" + sha256_json(
        {"front_end": config["front_end"], "matching_contract": config["matching_contract"]}
    )
    for row in rows:
        if set(row) != {
            "schema_version",
            "sample_id",
            "condition",
            "frontend_id",
            "source_frame_sha256",
            "payload",
        }:
            raise ContractError("evidence row fields differ")
        sample_id = row.get("sample_id")
        condition = row.get("condition")
        if (
            row.get("schema_version") != 1
            or sample_id not in expected_samples
            or condition not in CONDITIONS
            or row.get("frontend_id") != frontend_id
        ):
            raise ContractError("evidence row identity differs")
        key = str(sample_id), str(condition)
        if key in result:
            raise ContractError("duplicate sample/condition evidence")
        payload = row.get("payload")
        if not isinstance(payload, Mapping):
            raise ContractError("evidence payload is not an object")
        validate_bundle(payload)
        assert_model_payload_safe(payload)
        trace = _source_trace(expected_samples[str(sample_id)])
        expected_hashes = (
            [
                *[str(frame["png_sha256"]) for frame in trace["support"]],
                str(trace["query"][0]["png_sha256"]),
            ]
            if condition == PREDICTED
            else [str(frame["png_sha256"]) for frame in trace["query"]]
        )
        if row.get("source_frame_sha256") != expected_hashes:
            raise ContractError("evidence is not bound to its registered source frames")
        result[key] = dict(row)
    expected_keys = {
        (sample_id, condition)
        for sample_id in expected_samples
        for condition in CONDITIONS
    }
    if set(result) != expected_keys:
        raise ContractError("evidence denominator differs from the paired samples")
    return result


def audit_evidence(
    *,
    evidence_dir: str | Path,
    data_dir: str | Path,
    split: str,
    base: str | Path | None = None,
    check_history_mask: bool = True,
) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    data_root = Path(data_dir)
    samples = unique_by(
        read_jsonl(data_root / "public" / f"{split}_samples.jsonl"),
        "sample_id",
        label="public samples",
    )
    evidence = load_evidence(evidence_dir, expected_samples=samples, config=config)
    diagnostics = unique_by(
        read_jsonl(Path(evidence_dir) / "diagnostics.jsonl"),
        "sample_id",
        label="evidence diagnostics",
    )
    if set(diagnostics) != set(samples):
        raise ContractError("evidence diagnostic denominator differs")
    expected_predictors = {
        int(item["seed"]) for item in config["front_end"]["predictors"]
    }
    expected_probes = {
        int(item["seed"]) for item in config["front_end"]["probes"]
    }
    expected_lattice = {
        (predictor_seed, probe_seed)
        for predictor_seed in expected_predictors
        for probe_seed in expected_probes
    }
    for sample_id, row in diagnostics.items():
        if set(row) != {
            "schema_version",
            "sample_id",
            "q0_sha256",
            "history_mask_payload",
            "query_action_substitution",
            "query_action_substitution_payload",
            "full_3x3_records",
        }:
            raise ContractError("evidence diagnostic fields differ")
        trace = _source_trace(samples[sample_id])
        if (
            row.get("schema_version") != 1
            or row.get("sample_id") != sample_id
            or row.get("q0_sha256") != trace["query"][0]["png_sha256"]
        ):
            raise ContractError("evidence diagnostic identity differs")
        validate_bundle(row["history_mask_payload"])
        validate_bundle(row["query_action_substitution_payload"])
        if row.get("query_action_substitution") != "MOVE_UP,MOVE_UP":
            raise ContractError("query action diagnostic identity differs")
        if not isinstance(row.get("full_3x3_records"), list) or len(
            row["full_3x3_records"]
        ) != 9:
            raise ContractError("full 3x3 diagnostic denominator differs")
        actual_lattice: set[tuple[int, int]] = set()
        for entry in row["full_3x3_records"]:
            if not isinstance(entry, Mapping) or set(entry) != {
                "predictor_seed",
                "probe_seed",
                "record",
            }:
                raise ContractError("full 3x3 diagnostic fields differ")
            predictor_seed = entry.get("predictor_seed")
            probe_seed = entry.get("probe_seed")
            record = entry.get("record")
            if (
                isinstance(predictor_seed, bool)
                or not isinstance(predictor_seed, int)
                or isinstance(probe_seed, bool)
                or not isinstance(probe_seed, int)
                or not isinstance(record, Mapping)
                or record.get("record_id") != "diagnostic"
            ):
                raise ContractError("full 3x3 diagnostic identity differs")
            actual_lattice.add((predictor_seed, probe_seed))
            # Reuse the public bundle validator without adding a second schema
            # implementation.  Only the anonymous record ID differs here.
            validate_bundle(
                {
                    "schema_version": 1,
                    "observer_count": 3,
                    "observer_records": [
                        {**record, "record_id": f"reading_{index:02d}"}
                        for index in range(3)
                    ],
                }
            )
        if actual_lattice != expected_lattice:
            raise ContractError("full 3x3 predictor/probe lattice differs")
    history_identical = None
    if check_history_mask:
        labels = read_jsonl(data_root / "scorer_only" / f"{split}_labels.jsonl")
        by_root: dict[str, list[str]] = {}
        for label in labels:
            by_root.setdefault(str(label["root_id"]), []).append(str(label["sample_id"]))
        failures: list[str] = []
        for root_id, sample_ids in by_root.items():
            payloads = {
                canonical_json(diagnostics[sample_id]["history_mask_payload"])
                for sample_id in sample_ids
            }
            if len(sample_ids) != 4 or len(payloads) != 1:
                failures.append(root_id)
        if failures:
            raise ContractError(
                "history-mask model-visible evidence differs within roots: "
                + ",".join(failures[:5])
            )
        history_identical = True
    receipt = read_json(Path(evidence_dir) / "receipt.json")
    expected_frontend_id = "j5b-front-end-sha256:" + sha256_json(
        {
            "front_end": config["front_end"],
            "matching_contract": config["matching_contract"],
        }
    )
    warning_counts: Counter[str] = Counter()
    for item in evidence.values():
        for record in item["payload"]["observer_records"]:
            warning_counts.update(record["low_level_warnings"])
    if (
        not isinstance(receipt, Mapping)
        or set(receipt) != {
            "schema_version",
            "protocol_id",
            "split",
            "sample_count",
            "evidence_rows",
            "conditions",
            "records_per_condition",
            "frontend_id",
            "evidence_sha256",
            "diagnostics_sha256",
            "warning_counts",
            "performance_gate",
        }
        or receipt.get("schema_version") != 1
        or receipt.get("protocol_id") != config["protocol_id"]
        or receipt.get("split") != split
        or receipt.get("sample_count") != len(samples)
        or receipt.get("evidence_rows") != len(evidence)
        or receipt.get("records_per_condition") != 3
        or receipt.get("conditions") != list(CONDITIONS)
        or receipt.get("frontend_id") != expected_frontend_id
        or receipt.get("warning_counts") != dict(sorted(warning_counts.items()))
        or receipt.get("evidence_sha256")
        != sha256_file(Path(evidence_dir) / "evidence.jsonl")
        or receipt.get("diagnostics_sha256")
        != sha256_file(Path(evidence_dir) / "diagnostics.jsonl")
        or receipt.get("performance_gate") is not None
    ):
        raise ContractError("evidence receipt differs")
    return {
        "samples": len(samples),
        "evidence_rows": len(evidence),
        "records_per_condition": 3,
        "history_mask_identical_within_root": history_identical,
        "performance_gate": None,
        "valid": True,
    }
