from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

from .alignment import PUBLIC_RELATIVE, audit_bundle
from .common import (
    ContractError,
    canonical_json,
    package_root,
    read_json,
    read_jsonl,
    refuse_nonempty_directory,
    safe_resolve,
    sha256_bytes,
    sha256_file,
    unique_by,
    write_json,
    write_jsonl,
)
from .config import load_config


PUBLIC_REQUESTS = Path("public/requests.jsonl")
PRIVATE_INDEX = Path("scorer_only/request_index.jsonl")
PANEL_MANIFEST = Path("PANEL.json")


def _prompt(root: Path, name: str) -> str:
    value = (root / "prompts" / name).read_text(encoding="utf-8").strip()
    if not value:
        raise ContractError(f"prompt is empty: {name}")
    return value


def _seed(base_seed: int, sample_id: str) -> int:
    digest = hashlib.sha256(f"{base_seed}\0{sample_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def _opaque_request_id(protocol_id: str, sample_id: str, path_id: str) -> str:
    digest = sha256_bytes(f"{protocol_id}\0{sample_id}\0{path_id}".encode())
    return f"j4c_{digest[:32]}"


def _visible_structured_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    records = payload.get("observer_records")
    if not isinstance(records, list) or not records:
        raise ContractError("structured payload has no observer records")
    visible: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, Mapping):
            raise ContractError("observer record must be an object")
        visible.append(
            {
                "actions": record.get("actions"),
                "low_level_warnings": record.get("low_level_warnings"),
                "scene": record.get("scene"),
                "trajectory": record.get("trajectory"),
            }
        )
    return {"readings": visible}


def _assert_model_text_safe(
    text: str, *, sample_id: str, root_id: str, path_id: str
) -> None:
    forbidden_values = (sample_id, root_id, path_id)
    forbidden_fields = (
        '"gold_artifact"',
        '"gold_rule_id"',
        '"sample_id"',
        '"root_id"',
        '"path_id"',
        '"request_id"',
        '"provenance"',
        '"frame_id"',
        '"image_path"',
        '"png_sha256"',
    )
    if any(value in text for value in forbidden_values) or any(
        field in text for field in forbidden_fields
    ):
        raise ContractError("model-visible text contains internal identity or label data")


def _model_input(
    root: Path,
    row: Mapping[str, Any],
    path_id: str,
) -> tuple[dict[str, Any], str]:
    sample_id = str(row["sample_id"])
    root_id = str(row["root_id"])
    wrapped = row.get("paths", {}).get(path_id)
    if not isinstance(wrapped, Mapping) or set(wrapped) != {"payload"}:
        raise ContractError(f"path wrapper differs for {sample_id}/{path_id}")
    payload = wrapped["payload"]
    if not isinstance(payload, Mapping):
        raise ContractError(f"path payload differs for {sample_id}/{path_id}")

    if path_id == "direct_rgb_public_input":
        support = payload.get("support_history")
        query = payload.get("query_context")
        if not isinstance(support, Mapping) or not isinstance(query, Mapping):
            raise ContractError("direct RGB payload is incomplete")
        frames = support.get("frames")
        current = query.get("current_frame")
        if not isinstance(frames, list) or len(frames) != 3 or not isinstance(
            current, Mapping
        ):
            raise ContractError("direct RGB must contain H0/H1/H2/Q0")
        assets: list[dict[str, str]] = []
        for frame in [*frames, current]:
            if not isinstance(frame, Mapping):
                raise ContractError("direct RGB frame reference must be an object")
            relative = f"data/public/{frame.get('image_path')}"
            path = safe_resolve(root, relative)
            expected_sha = frame.get("png_sha256")
            if not path.is_file() or not isinstance(expected_sha, str):
                raise ContractError("direct RGB image asset is missing")
            if sha256_file(path) != expected_sha:
                raise ContractError("direct RGB image hash differs")
            assets.append({"asset_relpath": relative, "sha256": expected_sha})
        model_input = {
            "system_text": _prompt(root, "visual_operational.txt")
            + "\n\n"
            + _prompt(root, "direct_rgb_rule_task.txt")
            + "\n\n"
            + _prompt(root, "rule_contract.txt"),
            "user_text": "The attached images are ordered H0, H1, H2, Q0.",
            "ordered_image_assets": assets,
        }
    else:
        model_input = {
            "system_text": _prompt(root, "structured_rule_task.txt")
            + "\n\n"
            + _prompt(root, "rule_contract.txt"),
            "user_text": "EVIDENCE_JSON:\n"
            + canonical_json(_visible_structured_payload(payload)),
            "ordered_image_assets": [],
        }

    visible_text = model_input["system_text"] + "\n" + model_input["user_text"]
    _assert_model_text_safe(
        visible_text, sample_id=sample_id, root_id=root_id, path_id=path_id
    )
    fingerprint = {
        "system_text": model_input["system_text"],
        "user_text": model_input["user_text"],
        "ordered_image_sha256": [
            asset["sha256"] for asset in model_input["ordered_image_assets"]
        ],
    }
    return model_input, sha256_bytes(canonical_json(fingerprint).encode())


def expected_panel(
    base: str | Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    formal = config["formal_run"]
    rows = read_jsonl(root / "data" / PUBLIC_RELATIVE)
    unique_by(rows, "sample_id", label="aligned samples")
    requests: list[dict[str, Any]] = []
    index: list[dict[str, Any]] = []
    for row in rows:
        sample_id = str(row["sample_id"])
        root_id = str(row["root_id"])
        request_seed = _seed(
            int(formal["generation_profile"]["base_seed"]), sample_id
        )
        for path_id in formal["active_paths"]:
            model_input, input_sha256 = _model_input(root, row, str(path_id))
            request_id = _opaque_request_id(
                str(config["protocol_id"]), sample_id, str(path_id)
            )
            requests.append(
                {
                    "schema_version": 1,
                    "request_id": request_id,
                    "input_sha256": input_sha256,
                    "request_seed": request_seed,
                    "model_input": model_input,
                }
            )
            index.append(
                {
                    "schema_version": 1,
                    "request_id": request_id,
                    "sample_id": sample_id,
                    "root_id": root_id,
                    "path_id": str(path_id),
                    "input_sha256": input_sha256,
                    "request_seed": request_seed,
                }
            )
    salt = str(formal["generation_profile"]["request_order_salt"])
    order = {
        row["request_id"]: sha256_bytes(f"{salt}\0{row['request_id']}".encode())
        for row in requests
    }
    requests.sort(key=lambda row: (order[row["request_id"]], row["request_id"]))
    index.sort(key=lambda row: (order[row["request_id"]], row["request_id"]))
    return requests, index


def _manifest(root: Path, panel: Path) -> dict[str, Any]:
    config = load_config(root)
    formal = config["formal_run"]
    return {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "status": config["status"],
        "data_role": formal["formal_data_role"],
        "diagnostic_not_confirmation": True,
        "model_binding": formal["model_binding"],
        "generation_profile": formal["generation_profile"],
        "active_paths": formal["active_paths"],
        "primary_contrast": formal["primary_contrast"],
        "independent_unit": config["candidate_data"]["independent_unit"],
        "root_count": formal["formal_root_count"],
        "sample_count": config["candidate_data"]["task_count"],
        "request_count": formal["request_count"],
        "files": {
            str(PUBLIC_REQUESTS): sha256_file(panel / PUBLIC_REQUESTS),
            str(PRIVATE_INDEX): sha256_file(panel / PRIVATE_INDEX),
        },
        "source_sha256": {
            "config": sha256_file(root / "config/experiment.json"),
            "aligned_samples": sha256_file(root / "data" / PUBLIC_RELATIVE),
            "frames": sha256_file(root / "data/public/frames.jsonl"),
            "direct_prompt": sha256_file(root / "prompts/direct_rgb_rule_task.txt"),
            "structured_prompt": sha256_file(root / "prompts/structured_rule_task.txt"),
            "visual_prompt": sha256_file(root / "prompts/visual_operational.txt"),
            "rule_contract": sha256_file(root / "prompts/rule_contract.txt"),
        },
        "performance_gate": None,
    }


def build_panel(
    output_dir: str | Path, *, base: str | Path | None = None
) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    audit_bundle(base=root)
    panel = refuse_nonempty_directory(output_dir)
    requests, index = expected_panel(root)
    write_jsonl(panel / PUBLIC_REQUESTS, requests)
    write_jsonl(panel / PRIVATE_INDEX, index)
    write_json(panel / PANEL_MANIFEST, _manifest(root, panel))
    return audit_panel(panel, base=root)


def audit_panel(
    panel_dir: str | Path, *, base: str | Path | None = None
) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    panel = Path(panel_dir)
    expected_requests, expected_index = expected_panel(root)
    requests = read_jsonl(panel / PUBLIC_REQUESTS)
    index = read_jsonl(panel / PRIVATE_INDEX)
    if canonical_json(requests) != canonical_json(expected_requests):
        raise ContractError("public request panel differs from the frozen contract")
    if canonical_json(index) != canonical_json(expected_index):
        raise ContractError("private request index differs from the frozen contract")
    unique_by(requests, "request_id", label="public requests")
    index_by_request = unique_by(index, "request_id", label="private request index")
    manifest = read_json(panel / PANEL_MANIFEST)
    if not isinstance(manifest, Mapping) or canonical_json(manifest) != canonical_json(
        _manifest(root, panel)
    ):
        raise ContractError("panel manifest differs from the frozen contract")

    by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in index_by_request.values():
        by_sample[str(row["sample_id"])].append(row)
    active_paths = list(config["formal_run"]["active_paths"])
    if any(
        sorted(str(row["path_id"]) for row in rows) != sorted(active_paths)
        or len({int(row["request_seed"]) for row in rows}) != 1
        for rows in by_sample.values()
    ):
        raise ContractError("path coverage or paired seed differs within a sample")
    path_counts = Counter(str(row["path_id"]) for row in index)
    if len(requests) != int(config["formal_run"]["request_count"]):
        raise ContractError("request denominator differs from config")
    return {
        "protocol_id": config["protocol_id"],
        "status": config["status"],
        "panel_ready": True,
        "diagnostic_not_confirmation": True,
        "requests": len(requests),
        "samples": len(by_sample),
        "roots": len({str(row["root_id"]) for row in index}),
        "path_counts": dict(sorted(path_counts.items())),
        "performance_gate": None,
    }
