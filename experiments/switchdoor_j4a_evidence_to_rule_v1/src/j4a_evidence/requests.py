from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from .common import (
    ContractError,
    canonical_json,
    package_root,
    read_json,
    read_jsonl,
    request_seed,
    sha256_bytes,
    sha256_file,
    stable_digest,
    unique_by,
    write_json,
    write_jsonl,
)
from .config import load_config
from .data import PUBLIC_RELATIVE, RECEIPT_RELATIVE, h2_only, model_visible_evidence


def _prompt(root: Path) -> str:
    value = (root / "prompts/infer_rule.txt").read_text(encoding="utf-8").strip()
    if not value:
        raise ContractError("rule prompt is empty")
    return value


def _messages(root: Path, evidence: Mapping[str, Any]) -> list[dict[str, str]]:
    visible = model_visible_evidence(evidence)
    return [
        {"role": "system", "content": _prompt(root)},
        {
            "role": "user",
            "content": "EVIDENCE_JSON:\n" + canonical_json(visible),
        },
    ]


def _request(
    *,
    root: Path,
    row: Mapping[str, Any],
    evidence: Mapping[str, Any],
    condition: str,
    profile_name: str,
    profile: Mapping[str, Any],
) -> dict[str, Any]:
    sample_id = str(row["sample_id"])
    request_id = f"{profile_name}__{condition}__{sample_id}"
    messages = _messages(root, evidence)
    return {
        "schema_version": 1,
        "request_id": request_id,
        "sample_id": sample_id,
        "root_id": str(row["root_id"]),
        "profile": profile_name,
        "condition": condition,
        "messages": messages,
        "messages_sha256": sha256_bytes(canonical_json(messages).encode("utf-8")),
        "request_seed": request_seed(int(profile["base_seed"]), sample_id),
    }


def expected_requests(
    base: str | Path | None = None,
) -> dict[str, list[dict[str, Any]]]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    tasks = read_jsonl(root / PUBLIC_RELATIVE)
    receipt = read_json(root / RECEIPT_RELATIVE)
    h2_roots = set(str(value) for value in receipt["h2_root_ids"])
    off_roots = set(str(value) for value in receipt["thinking_off_root_ids"])
    profiles = config["generation_profiles"]
    panels: dict[str, list[dict[str, Any]]] = {
        "thinking_on": [],
        "thinking_off": [],
    }
    for row in tasks:
        root_id = str(row["root_id"])
        for condition in ("predicted_query", "oracle_query", "observed_support"):
            panels["thinking_on"].append(
                _request(
                    root=root,
                    row=row,
                    evidence=row["evidence"][condition],
                    condition=condition,
                    profile_name="thinking_on",
                    profile=profiles["thinking_on"],
                )
            )
        if root_id in h2_roots:
            panels["thinking_on"].append(
                _request(
                    root=root,
                    row=row,
                    evidence=h2_only(row["evidence"]["predicted_query"]),
                    condition="h2_only",
                    profile_name="thinking_on",
                    profile=profiles["thinking_on"],
                )
            )
        if root_id in off_roots:
            for condition in ("predicted_query", "oracle_query"):
                panels["thinking_off"].append(
                    _request(
                        root=root,
                        row=row,
                        evidence=row["evidence"][condition],
                        condition=condition,
                        profile_name="thinking_off",
                        profile=profiles["thinking_off"],
                    )
                )
    order_salt = str(config["data"]["request_order_salt"])
    for rows in panels.values():
        rows.sort(
            key=lambda row: (
                stable_digest(order_salt, str(row["request_id"])),
                str(row["request_id"]),
            )
        )
    return panels


def build_requests(
    output_dir: str | Path,
    *,
    base: str | Path | None = None,
) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    output = Path(output_dir)
    paths = {
        profile: output / f"{profile}.jsonl"
        for profile in ("thinking_on", "thinking_off")
    }
    manifest_path = output / "MANIFEST.json"
    existing = [str(path) for path in [*paths.values(), manifest_path] if path.exists()]
    if existing:
        raise ContractError(f"refusing to overwrite request artifacts: {existing}")
    panels = expected_requests(root)
    for profile, rows in panels.items():
        write_jsonl(paths[profile], rows)
    manifest = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "model_id": config["model"]["model_id"],
        "model_revision": config["model"]["revision"],
        "adapter": None,
        "precision": config["model"]["precision"],
        "quantization": config["model"]["quantization"],
        "config_sha256": sha256_file(root / "config/experiment.json"),
        "generation_profiles": config["generation_profiles"],
        "files": {
            profile: {
                "path": path.name,
                "sha256": sha256_file(path),
                "rows": len(panels[profile]),
                "condition_counts": dict(
                    sorted(
                        Counter(
                            str(row["condition"]) for row in panels[profile]
                        ).items()
                    )
                ),
            }
            for profile, path in paths.items()
        },
        "prompt_sha256": sha256_file(root / "prompts/infer_rule.txt"),
        "public_data_sha256": sha256_file(root / PUBLIC_RELATIVE),
        "performance_gate": None,
    }
    write_json(manifest_path, manifest)
    audit = audit_requests(output, base=root)
    return {"manifest": str(manifest_path), **audit}


def audit_requests(
    request_dir: str | Path,
    *,
    base: str | Path | None = None,
) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    request_root = Path(request_dir)
    manifest = read_json(request_root / "MANIFEST.json")
    if (
        manifest.get("protocol_id") != config["protocol_id"]
        or manifest.get("model_id") != config["model"]["model_id"]
        or manifest.get("model_revision") != config["model"]["revision"]
        or manifest.get("adapter") is not None
        or manifest.get("precision") != config["model"]["precision"]
        or manifest.get("quantization") != config["model"]["quantization"]
        or manifest.get("config_sha256") != sha256_file(root / "config/experiment.json")
        or manifest.get("generation_profiles") != config["generation_profiles"]
        or manifest.get("prompt_sha256") != sha256_file(root / "prompts/infer_rule.txt")
        or manifest.get("public_data_sha256") != sha256_file(root / PUBLIC_RELATIVE)
    ):
        raise ContractError("request manifest identity differs")
    expected = expected_requests(root)
    counts: dict[str, int] = {}
    for profile, expected_rows in expected.items():
        path = request_root / f"{profile}.jsonl"
        rows = read_jsonl(path)
        if canonical_json(rows) != canonical_json(expected_rows):
            raise ContractError(f"request content differs: {profile}")
        identities = unique_by(rows, "request_id")
        if len(identities) != len(rows):
            raise ContractError("duplicate request identity")
        registered = manifest["files"].get(profile, {})
        if (
            registered.get("path") != path.name
            or registered.get("sha256") != sha256_file(path)
            or registered.get("rows") != len(rows)
        ):
            raise ContractError(f"request manifest file differs: {profile}")
        counts[profile] = len(rows)
    if counts != {
        "thinking_on": config["request_counts"]["thinking_on"],
        "thinking_off": config["request_counts"]["thinking_off"],
    }:
        raise ContractError("request panel denominator differs")
    return {"profiles": counts, "total": sum(counts.values()), "performance_gate": None}
