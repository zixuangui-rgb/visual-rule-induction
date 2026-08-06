from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

from .common import (
    ContractError,
    canonical_json,
    package_root,
    read_json,
    read_jsonl,
    refuse_nonempty_directory,
    sha256_bytes,
    sha256_file,
    unique_by,
    write_json,
    write_jsonl,
)
from .config import CONDITIONS, load_config
from .evidence import load_evidence


PUBLIC_REQUESTS = Path("public/requests.jsonl")
PRIVATE_INDEX = Path("scorer_only/request_index.jsonl")
PANEL_MANIFEST = Path("PANEL.json")


def _prompt(root: Path, name: str) -> str:
    text = (root / "prompts" / name).read_text(encoding="utf-8").strip()
    if not text:
        raise ContractError(f"prompt is empty: {name}")
    return text


def _request_seed(base_seed: int, sample_id: str) -> int:
    digest = hashlib.sha256(f"{base_seed}\0{sample_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def _request_id(protocol_id: str, sample_id: str, condition: str) -> str:
    return "req_" + sha256_bytes(
        f"{protocol_id}\0{sample_id}\0{condition}".encode()
    )[:32]


def _model_input(root: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    system = _prompt(root, "structured_rule_task.txt") + "\n\n" + _prompt(
        root, "rule_contract.txt"
    )
    user = "EVIDENCE_JSON:\n" + canonical_json({"readings": payload["observer_records"]})
    return {
        "system_text": system,
        "user_text": user,
        "ordered_image_assets": [],
    }


def _fingerprint(model_input: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical_json(model_input).encode())


def expected_panel(
    *,
    data_dir: str | Path,
    evidence_dir: str | Path,
    split: str,
    base: str | Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    if split not in {"development", "confirmation"}:
        raise ContractError("panel split must be development or confirmation")
    samples = unique_by(
        read_jsonl(Path(data_dir) / "public" / f"{split}_samples.jsonl"),
        "sample_id",
        label="public samples",
    )
    evidence = load_evidence(evidence_dir, expected_samples=samples, config=config)
    profile = config["model_run"]["generation_profile"]
    base_seed = int(profile["base_seed"])
    requests: list[dict[str, Any]] = []
    index: list[dict[str, Any]] = []
    for sample_id in sorted(samples):
        seed = _request_seed(base_seed, sample_id)
        for condition in CONDITIONS:
            payload = evidence[(sample_id, condition)]["payload"]
            model_input = _model_input(root, payload)
            input_sha = _fingerprint(model_input)
            request_id = _request_id(config["protocol_id"], sample_id, condition)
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
                    "condition": condition,
                    "input_sha256": input_sha,
                    "request_seed": seed,
                    "input_character_count": len(model_input["system_text"])
                    + len(model_input["user_text"]),
                }
            )
    salt = str(profile["request_order_salt"])
    order = {
        row["request_id"]: sha256_bytes(f"{salt}\0{row['request_id']}".encode())
        for row in requests
    }
    requests.sort(key=lambda row: (order[row["request_id"]], row["request_id"]))
    index.sort(key=lambda row: (order[row["request_id"]], row["request_id"]))
    return requests, index


def build_panel(
    output_dir: str | Path,
    *,
    data_dir: str | Path,
    evidence_dir: str | Path,
    split: str,
    base: str | Path | None = None,
) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    from .data import audit_dataset
    from .evidence import audit_evidence

    audit_dataset(
        data_dir,
        config=config,
        prior_registry_path=root / str(config["data"]["prior_orbit_registry"]),
        expect_formal=True,
    )
    audit_evidence(
        evidence_dir=evidence_dir,
        data_dir=data_dir,
        split=split,
        base=root,
        check_history_mask=True,
    )
    destination = refuse_nonempty_directory(output_dir)
    requests, index = expected_panel(
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        split=split,
        base=root,
    )
    write_jsonl(destination / PUBLIC_REQUESTS, requests)
    write_jsonl(destination / PRIVATE_INDEX, index)
    manifest = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "data_split": split,
        "formal_confirmation": split == "confirmation",
        "conditions": list(CONDITIONS),
        "independent_unit": "root_id",
        "model_binding": config["model_run"]["model_binding"],
        "generation_profile": config["model_run"]["generation_profile"],
        "request_count": len(requests),
        "source_sha256": {
            "config": sha256_file(root / "config/experiment.json"),
            "samples": sha256_file(
                Path(data_dir) / "public" / f"{split}_samples.jsonl"
            ),
            "evidence": sha256_file(Path(evidence_dir) / "evidence.jsonl"),
            "evidence_diagnostics": sha256_file(
                Path(evidence_dir) / "diagnostics.jsonl"
            ),
            "evidence_receipt": sha256_file(Path(evidence_dir) / "receipt.json"),
            "structured_prompt": sha256_file(
                root / "prompts/structured_rule_task.txt"
            ),
            "rule_contract": sha256_file(root / "prompts/rule_contract.txt"),
        },
        "files": {
            str(PUBLIC_REQUESTS): sha256_file(destination / PUBLIC_REQUESTS),
            str(PRIVATE_INDEX): sha256_file(destination / PRIVATE_INDEX),
        },
        "performance_gate": None,
    }
    write_json(destination / PANEL_MANIFEST, manifest)
    return audit_panel(
        panel_dir=destination,
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        split=split,
        base=root,
        _sources_pre_audited=True,
    )


def audit_panel(
    *,
    panel_dir: str | Path,
    data_dir: str | Path,
    evidence_dir: str | Path,
    split: str,
    base: str | Path | None = None,
    _sources_pre_audited: bool = False,
) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    panel = Path(panel_dir)
    from .data import audit_dataset
    from .evidence import audit_evidence

    if not _sources_pre_audited:
        audit_dataset(
            data_dir,
            config=config,
            prior_registry_path=root / str(config["data"]["prior_orbit_registry"]),
            expect_formal=True,
        )
        audit_evidence(
            evidence_dir=evidence_dir,
            data_dir=data_dir,
            split=split,
            base=root,
            check_history_mask=True,
        )
    expected_requests, expected_index = expected_panel(
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        split=split,
        base=root,
    )
    actual_requests = read_jsonl(panel / PUBLIC_REQUESTS)
    actual_index = read_jsonl(panel / PRIVATE_INDEX)
    if actual_requests != expected_requests or actual_index != expected_index:
        raise ContractError("sealed panel differs from deterministic reconstruction")
    manifest = read_json(panel / PANEL_MANIFEST)
    expected_count = (
        config["model_run"]["formal_request_count"]
        if split == "confirmation"
        else config["model_run"]["development_request_count"]
    )
    expected_sources = {
        "config": sha256_file(root / "config/experiment.json"),
        "samples": sha256_file(
            Path(data_dir) / "public" / f"{split}_samples.jsonl"
        ),
        "evidence": sha256_file(Path(evidence_dir) / "evidence.jsonl"),
        "evidence_diagnostics": sha256_file(
            Path(evidence_dir) / "diagnostics.jsonl"
        ),
        "evidence_receipt": sha256_file(Path(evidence_dir) / "receipt.json"),
        "structured_prompt": sha256_file(
            root / "prompts/structured_rule_task.txt"
        ),
        "rule_contract": sha256_file(root / "prompts/rule_contract.txt"),
    }
    if (
        manifest.get("protocol_id") != config["protocol_id"]
        or manifest.get("data_split") != split
        or manifest.get("formal_confirmation") is not (split == "confirmation")
        or manifest.get("conditions") != list(CONDITIONS)
        or manifest.get("independent_unit") != "root_id"
        or manifest.get("model_binding") != config["model_run"]["model_binding"]
        or manifest.get("generation_profile")
        != config["model_run"]["generation_profile"]
        or manifest.get("request_count") != expected_count
        or len(actual_requests) != expected_count
        or manifest.get("source_sha256") != expected_sources
        or manifest.get("performance_gate") is not None
        or manifest.get("files", {}).get(str(PUBLIC_REQUESTS))
        != sha256_file(panel / PUBLIC_REQUESTS)
        or manifest.get("files", {}).get(str(PRIVATE_INDEX))
        != sha256_file(panel / PRIVATE_INDEX)
    ):
        raise ContractError("panel manifest differs")
    by_sample: dict[str, list[dict[str, Any]]] = {}
    public_ids = {row["request_id"] for row in actual_requests}
    if len(public_ids) != len(actual_requests):
        raise ContractError("duplicate public request ID")
    for row in actual_index:
        by_sample.setdefault(row["sample_id"], []).append(row)
    for rows in by_sample.values():
        if (
            {row["condition"] for row in rows} != set(CONDITIONS)
            or len({row["request_seed"] for row in rows}) != 1
            or len(rows) != 2
        ):
            raise ContractError("paired panel seed/condition contract differs")
    visible = canonical_json(actual_requests)
    if any(token in visible for token in (*CONDITIONS, "sample_id", "root_id", "gold_rule")):
        raise ContractError("private identity or condition leaked into public requests")
    return {
        "split": split,
        "samples": len(by_sample),
        "requests": len(actual_requests),
        "conditions": list(CONDITIONS),
        "paired_request_seed": True,
        "performance_gate": None,
        "valid": True,
    }


def audit_sealed_panel(
    panel_dir: str | Path, *, base: str | Path | None = None
) -> dict[str, Any]:
    """Runtime-only audit when source data is intentionally unavailable."""

    root = package_root() if base is None else Path(base)
    config = load_config(root)
    panel = Path(panel_dir)
    manifest = read_json(panel / PANEL_MANIFEST)
    split = manifest.get("data_split")
    expected_count = (
        config["model_run"]["formal_request_count"]
        if split == "confirmation"
        else config["model_run"]["development_request_count"]
        if split == "development"
        else None
    )
    if (
        manifest.get("protocol_id") != config["protocol_id"]
        or manifest.get("model_binding") != config["model_run"]["model_binding"]
        or manifest.get("generation_profile")
        != config["model_run"]["generation_profile"]
        or manifest.get("conditions") != list(CONDITIONS)
        or manifest.get("independent_unit") != "root_id"
        or manifest.get("formal_confirmation") is not (split == "confirmation")
        or manifest.get("request_count") != expected_count
        or manifest.get("performance_gate") is not None
    ):
        raise ContractError("runtime panel scientific identity differs")
    for relative in (PUBLIC_REQUESTS, PRIVATE_INDEX):
        if manifest.get("files", {}).get(str(relative)) != sha256_file(panel / relative):
            raise ContractError(f"runtime panel file identity differs: {relative}")
    if (
        len(read_jsonl(panel / PUBLIC_REQUESTS)) != expected_count
        or len(read_jsonl(panel / PRIVATE_INDEX)) != expected_count
    ):
        raise ContractError("runtime panel request denominator differs")
    return dict(manifest)
