from __future__ import annotations

import hashlib
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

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
from .evidence import load_evidence


PUBLIC_REQUESTS = Path("public/requests.jsonl")
PRIVATE_INDEX = Path("scorer_only/request_index.jsonl")
PANEL_MANIFEST = Path("PANEL.json")
ALLOWED_SPLITS = {"development", "confirmation"}
FORMAL_SPLIT = "confirmation"
DIRECT_PATH = "direct_rgb_rule"


def _prompt(root: Path, name: str) -> str:
    value = (root / "prompts" / name).read_text(encoding="utf-8").strip()
    if not value:
        raise ContractError(f"prompt is empty: {name}")
    return value


def _validate_prompt_files(root: Path, config: Mapping[str, Any]) -> None:
    expected = config["model_run"].get("prompt_sha256")
    if not isinstance(expected, Mapping):
        raise ContractError("frozen prompt identities are missing")
    for name, digest in expected.items():
        path = root / "prompts" / str(name)
        if not path.is_file() or sha256_file(path) != digest:
            raise ContractError(f"frozen J4C prompt identity differs: {name}")


def _sample_path(data_dir: Path, split: str) -> Path:
    return data_dir / "public" / f"{split}_samples.jsonl"


def _request_seed(base_seed: int, sample_id: str) -> int:
    digest = hashlib.sha256(f"{base_seed}\0{sample_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def _opaque_request_id(protocol_id: str, sample_id: str, path_id: str) -> str:
    digest = sha256_bytes(f"{protocol_id}\0{sample_id}\0{path_id}".encode())
    return f"j5a_{digest[:32]}"


def _frame_assets(
    root: Path, data_dir: Path, sample: Mapping[str, Any]
) -> list[dict[str, str]]:
    paths = sample.get("paths")
    direct = paths.get("direct_rgb_public_input") if isinstance(paths, Mapping) else None
    payload = direct.get("payload") if isinstance(direct, Mapping) else None
    support = payload.get("support_history") if isinstance(payload, Mapping) else None
    query = payload.get("query_context") if isinstance(payload, Mapping) else None
    frames = support.get("frames") if isinstance(support, Mapping) else None
    current = query.get("current_frame") if isinstance(query, Mapping) else None
    if (
        not isinstance(frames, list)
        or len(frames) != 3
        or not isinstance(current, Mapping)
        or support.get("actions") != ["interact", "interact"]
        or query.get("actions") != ["interact", "interact"]
    ):
        raise ContractError("direct RGB sample must contain H0/H1/H2/Q0")
    assets: list[dict[str, str]] = []
    data_base = data_dir.resolve()
    for frame in [*frames, current]:
        if not isinstance(frame, Mapping):
            raise ContractError("direct RGB frame reference must be an object")
        image_path = frame.get("image_path")
        expected = frame.get("png_sha256")
        if not isinstance(image_path, str) or not isinstance(expected, str):
            raise ContractError("direct RGB image identity is incomplete")
        absolute = safe_resolve(data_base / "public", image_path)
        if not absolute.is_file() or sha256_file(absolute) != expected:
            raise ContractError("direct RGB image asset identity differs")
        # The built panel receives its own content-addressed copy, so it remains
        # portable when the server uses different absolute directories.
        assets.append(
            {
                "asset_relpath": f"public/images/{expected}.png",
                "sha256": expected,
            }
        )
    return assets


def _assert_visible_text_safe(text: str, *, sample_id: str, path_id: str) -> None:
    forbidden = (
        sample_id,
        path_id,
        '"sample_id"',
        '"root_id"',
        '"request_id"',
        '"gold_artifact"',
        '"gold_rule_id"',
        '"task_specs"',
        '"world_specs"',
    )
    if any(item in text for item in forbidden):
        raise ContractError("model-visible text contains identity, task, or label data")


def _direct_model_input(
    root: Path, data_dir: Path, sample: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "system_text": _prompt(root, "visual_operational.txt")
        + "\n\n"
        + _prompt(root, "direct_rgb_rule_task.txt")
        + "\n\n"
        + _prompt(root, "rule_contract.txt"),
        "user_text": "The attached images are ordered H0, H1, H2, Q0.",
        "ordered_image_assets": _frame_assets(root, data_dir, sample),
    }


def _structured_model_input(root: Path, bundle: Mapping[str, Any]) -> dict[str, Any]:
    visible_records = [
        {
            "actions": record["actions"],
            "low_level_warnings": record["low_level_warnings"],
            "scene": record["scene"],
            "trajectory": record["trajectory"],
        }
        for record in bundle["observer_records"]
    ]
    return {
        "system_text": _prompt(root, "structured_rule_task.txt")
        + "\n\n"
        + _prompt(root, "rule_contract.txt"),
        "user_text": "EVIDENCE_JSON:\n"
        + canonical_json({"readings": visible_records}),
        "ordered_image_assets": [],
    }


def _fingerprint(model_input: Mapping[str, Any]) -> str:
    assets = model_input.get("ordered_image_assets")
    if not isinstance(assets, list):
        raise ContractError("model input assets must be a list")
    value = {
        "system_text": model_input.get("system_text"),
        "user_text": model_input.get("user_text"),
        "ordered_image_sha256": [item.get("sha256") for item in assets],
    }
    return sha256_bytes(canonical_json(value).encode())


def expected_panel(
    data_dir: str | Path,
    evidence_path: str | Path,
    *,
    base: str | Path | None = None,
    split: str = FORMAL_SPLIT,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    _validate_prompt_files(root, config)
    from .config import validate_config

    validate_config(config, require_frozen=True)
    if split not in ALLOWED_SPLITS:
        raise ContractError("panel split must be development or confirmation")
    selected = str(config["j4c_selection"]["selected_structured_path"])
    frontend = config["j4c_selection"]["structured_frontend_binding"]
    profile = config["model_run"]["generation_profile"]
    base_seed = profile.get("base_seed")
    order_salt = profile.get("request_order_salt")
    if (
        isinstance(base_seed, bool)
        or not isinstance(base_seed, int)
        or not isinstance(order_salt, str)
        or not order_salt
    ):
        raise ContractError("frozen J4C generation profile lacks seed/order fields")
    data = Path(data_dir)
    samples = unique_by(
        read_jsonl(_sample_path(data, split)),
        "sample_id",
        label="confirmation public samples",
    )
    evidence = load_evidence(
        evidence_path,
        expected_samples=samples,
        path_id=selected,
        frontend_binding_id=str(frontend["binding_id"]),
    )
    requests: list[dict[str, Any]] = []
    index: list[dict[str, Any]] = []
    for sample_id, sample in samples.items():
        seed = _request_seed(base_seed, sample_id)
        for path_id in (DIRECT_PATH, selected):
            model_input = (
                _direct_model_input(root, data, sample)
                if path_id == DIRECT_PATH
                else _structured_model_input(root, evidence[sample_id])
            )
            visible_text = str(model_input["system_text"]) + "\n" + str(
                model_input["user_text"]
            )
            _assert_visible_text_safe(
                visible_text, sample_id=sample_id, path_id=path_id
            )
            input_sha = _fingerprint(model_input)
            request_id = _opaque_request_id(
                str(config["protocol_id"]), sample_id, path_id
            )
            requests.append(
                {
                    "schema_version": 1,
                    "request_id": request_id,
                    "input_sha256": input_sha,
                    "request_seed": seed,
                    "model_input": model_input,
                }
            )
            index.append(
                {
                    "schema_version": 1,
                    "request_id": request_id,
                    "sample_id": sample_id,
                    "path_id": path_id,
                    "input_sha256": input_sha,
                    "request_seed": seed,
                }
            )
    ordering = {
        row["request_id"]: sha256_bytes(
            f"{order_salt}\0{row['request_id']}".encode()
        )
        for row in requests
    }
    requests.sort(key=lambda row: (ordering[row["request_id"]], row["request_id"]))
    index.sort(key=lambda row: (ordering[row["request_id"]], row["request_id"]))
    return requests, index


def _manifest(
    root: Path,
    data_dir: Path,
    evidence_path: Path,
    panel_dir: Path,
    split: str,
) -> dict[str, Any]:
    config = load_config(root)
    _validate_prompt_files(root, config)
    selection = config["j4c_selection"]
    return {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "status": config["status"],
        "data_split": split,
        "formal_confirmation": split == FORMAL_SPLIT,
        "selected_structured_path": selection["selected_structured_path"],
        "structured_frontend_binding": selection["structured_frontend_binding"],
        "conditions": [DIRECT_PATH, selection["selected_structured_path"]],
        "model_binding": config["model_run"]["model_binding"],
        "generation_profile": config["model_run"]["generation_profile"],
        "independent_unit": "root_id",
        "source_sha256": {
            "config": sha256_file(root / "config/experiment.json"),
            "public_samples": sha256_file(_sample_path(data_dir, split)),
            "evidence": sha256_file(evidence_path),
            "direct_prompt": sha256_file(root / "prompts/direct_rgb_rule_task.txt"),
            "structured_prompt": sha256_file(root / "prompts/structured_rule_task.txt"),
            "visual_prompt": sha256_file(root / "prompts/visual_operational.txt"),
            "rule_contract": sha256_file(root / "prompts/rule_contract.txt"),
        },
        "files": {
            str(PUBLIC_REQUESTS): sha256_file(panel_dir / PUBLIC_REQUESTS),
            str(PRIVATE_INDEX): sha256_file(panel_dir / PRIVATE_INDEX),
        },
        "performance_gate": None,
    }


def build_panel(
    output_dir: str | Path,
    *,
    data_dir: str | Path,
    evidence_path: str | Path,
    base: str | Path | None = None,
    split: str = FORMAL_SPLIT,
) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    from .data import audit_dataset

    audit_dataset(
        data_dir,
        config=config,
        prior_registry_path=root / str(config["data"]["prior_orbit_registry"]),
        expect_formal=True,
    )
    panel = refuse_nonempty_directory(output_dir)
    requests, index = expected_panel(
        data_dir, evidence_path, base=root, split=split
    )
    copied: set[str] = set()
    for request in requests:
        for asset in request["model_input"]["ordered_image_assets"]:
            relative = str(asset["asset_relpath"])
            expected = str(asset["sha256"])
            if relative in copied:
                continue
            source = Path(data_dir) / "public" / "images" / f"{expected}.png"
            destination = safe_resolve(panel, relative)
            if not source.is_file() or sha256_file(source) != expected:
                raise ContractError("panel source image identity differs")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            copied.add(relative)
    write_jsonl(panel / PUBLIC_REQUESTS, requests)
    write_jsonl(panel / PRIVATE_INDEX, index)
    write_json(
        panel / PANEL_MANIFEST,
        _manifest(root, Path(data_dir), Path(evidence_path), panel, split),
    )
    return audit_panel(
        panel,
        data_dir=data_dir,
        evidence_path=evidence_path,
        base=root,
        recheck_data=False,
        split=split,
    )


def audit_panel(
    panel_dir: str | Path,
    *,
    data_dir: str | Path,
    evidence_path: str | Path,
    base: str | Path | None = None,
    recheck_data: bool = True,
    split: str = FORMAL_SPLIT,
) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    if recheck_data:
        config = load_config(root)
        from .data import audit_dataset

        audit_dataset(
            data_dir,
            config=config,
            prior_registry_path=root / str(config["data"]["prior_orbit_registry"]),
            expect_formal=True,
        )
    panel = Path(panel_dir)
    expected_requests, expected_index = expected_panel(
        data_dir, evidence_path, base=root, split=split
    )
    requests = read_jsonl(panel / PUBLIC_REQUESTS)
    index = read_jsonl(panel / PRIVATE_INDEX)
    if canonical_json(requests) != canonical_json(expected_requests):
        raise ContractError("public request panel differs from expected contract")
    if canonical_json(index) != canonical_json(expected_index):
        raise ContractError("private request index differs from expected contract")
    _audit_panel_assets(panel, requests)
    manifest = read_json(panel / PANEL_MANIFEST)
    expected_manifest = _manifest(
        root, Path(data_dir), Path(evidence_path), panel, split
    )
    if canonical_json(manifest) != canonical_json(expected_manifest):
        raise ContractError("panel manifest differs")
    unique_by(requests, "request_id", label="public requests")
    unique_by(index, "request_id", label="private request index")
    path_counts = Counter(str(row["path_id"]) for row in index)
    if len(set(path_counts.values())) != 1:
        raise ContractError("paired path denominators differ")
    by_sample: dict[str, set[str]] = {}
    for row in index:
        by_sample.setdefault(str(row["sample_id"]), set()).add(str(row["path_id"]))
    expected_paths = {DIRECT_PATH, str(manifest["selected_structured_path"])}
    if any(paths != expected_paths for paths in by_sample.values()):
        raise ContractError("each sample must contain both paired evidence paths")
    return {
        "protocol_id": manifest["protocol_id"],
        "panel_ready": True,
        "requests": len(requests),
        "samples": len(by_sample),
        "path_counts": dict(sorted(path_counts.items())),
        "performance_gate": None,
    }


def audit_sealed_panel(
    panel_dir: str | Path, *, base: str | Path | None = None
) -> dict[str, Any]:
    """Check a previously built panel without requiring its source directories."""

    root = package_root() if base is None else Path(base)
    config = load_config(root)
    from .config import validate_config

    validate_config(config, require_frozen=True)
    panel = Path(panel_dir)
    manifest = read_json(panel / PANEL_MANIFEST)
    if not isinstance(manifest, Mapping):
        raise ContractError("panel manifest must be an object")
    data_split = manifest.get("data_split")
    source_sha256 = manifest.get("source_sha256")
    expected_prompt_hashes = config["model_run"]["prompt_sha256"]
    prompt_manifest_keys = {
        "direct_rgb_rule_task.txt": "direct_prompt",
        "structured_rule_task.txt": "structured_prompt",
        "visual_operational.txt": "visual_prompt",
        "rule_contract.txt": "rule_contract",
    }
    if (
        data_split not in ALLOWED_SPLITS
        or manifest.get("formal_confirmation") is not (data_split == FORMAL_SPLIT)
    ):
        raise ContractError("sealed panel split identity differs")
    if (
        manifest.get("protocol_id") != config["protocol_id"]
        or manifest.get("status") != config["status"]
        or manifest.get("selected_structured_path")
        != config["j4c_selection"]["selected_structured_path"]
        or canonical_json(manifest.get("structured_frontend_binding"))
        != canonical_json(config["j4c_selection"]["structured_frontend_binding"])
        or canonical_json(manifest.get("model_binding"))
        != canonical_json(config["model_run"]["model_binding"])
        or canonical_json(manifest.get("generation_profile"))
        != canonical_json(config["model_run"]["generation_profile"])
        or not isinstance(source_sha256, Mapping)
        or any(
            source_sha256.get(manifest_key) != expected_prompt_hashes[file_name]
            for file_name, manifest_key in prompt_manifest_keys.items()
        )
        or manifest.get("performance_gate") is not None
    ):
        raise ContractError("sealed panel scientific identity differs")
    files = manifest.get("files")
    if not isinstance(files, Mapping) or set(files) != {
        str(PUBLIC_REQUESTS),
        str(PRIVATE_INDEX),
    }:
        raise ContractError("sealed panel file manifest differs")
    for relative, expected in files.items():
        path = panel / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise ContractError(f"sealed panel file identity differs: {relative}")
    requests = unique_by(
        read_jsonl(panel / PUBLIC_REQUESTS), "request_id", label="public requests"
    )
    index = unique_by(
        read_jsonl(panel / PRIVATE_INDEX), "request_id", label="private request index"
    )
    if set(requests) != set(index):
        raise ContractError("sealed request/index identity sets differ")
    _audit_panel_assets(panel, list(requests.values()))
    for request_id, request in requests.items():
        private = index[request_id]
        if (
            request.get("input_sha256") != private.get("input_sha256")
            or request.get("request_seed") != private.get("request_seed")
        ):
            raise ContractError("sealed request/index pairing differs")
    return {
        "protocol_id": config["protocol_id"],
        "panel_ready": True,
        "data_split": data_split,
        "formal_confirmation": data_split == FORMAL_SPLIT,
        "requests": len(requests),
        "sealed_source_identity": True,
    }


def _audit_panel_assets(
    panel: Path, requests: list[Mapping[str, Any]]
) -> None:
    seen: dict[str, str] = {}
    for request in requests:
        model_input = request.get("model_input")
        assets = (
            model_input.get("ordered_image_assets")
            if isinstance(model_input, Mapping)
            else None
        )
        if not isinstance(assets, list):
            raise ContractError("panel model input assets differ")
        for asset in assets:
            if not isinstance(asset, Mapping) or set(asset) != {
                "asset_relpath",
                "sha256",
            }:
                raise ContractError("panel image asset fields differ")
            relative = asset.get("asset_relpath")
            expected = asset.get("sha256")
            if not isinstance(relative, str) or not isinstance(expected, str):
                raise ContractError("panel image asset identity is incomplete")
            prior = seen.setdefault(relative, expected)
            if prior != expected:
                raise ContractError("panel asset path maps to multiple hashes")
            path = safe_resolve(panel, relative)
            if not path.is_file() or sha256_file(path) != expected:
                raise ContractError("panel image asset is missing or corrupt")
