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
    refuse_existing,
    sha256_bytes,
    sha256_file,
    stable_digest,
    uint32_seed,
    unique_by,
    write_json,
    write_jsonl,
)
from .config import EXPECTED_CONDITIONS, EXPECTED_PROBES, load_config
from .data import SOURCE_PROBES, SOURCE_RECEIPT, SOURCE_SAMPLES, audit_source
from .dsl import artifact_for_rule, flip_mapping, flip_response
from .executor import apply_rule


def _prompt(root: Path) -> str:
    text = (root / "prompts/apply_rule.txt").read_text(encoding="utf-8").strip()
    if not text:
        raise ContractError("rule-use prompt is empty")
    return text


def _validate_j4a_report(report: Mapping[str, Any], config: Mapping[str, Any]) -> None:
    if (
        report.get("schema_version") != 1
        or report.get("protocol_id") != config["source"]["j4a_protocol_id"]
        or report.get("stage") != "J4A"
    ):
        raise ContractError("J4A report identity differs")
    model = report.get("model")
    if not isinstance(model, Mapping):
        raise ContractError("J4A report lacks model identity")
    for key in ("model_id", "revision", "adapter", "new_training", "precision", "quantization"):
        if model.get(key) != config["model"].get(key):
            raise ContractError(f"J4A/J4B model state differs: {key}")
    primary = report.get("primary")
    if not isinstance(primary, Mapping) or (
        primary.get("profile") != config["source"]["j4a_profile"]
        or primary.get("condition") != config["source"]["j4a_condition"]
    ):
        raise ContractError("J4A report primary panel differs")
    if report.get("performance_gate") is not None:
        raise ContractError("J4A report unexpectedly contains a performance gate")
    execution = report.get("execution_metadata")
    profile = config["source"]["j4a_profile"]
    if not isinstance(execution, Mapping) or not isinstance(
        execution.get(profile), Mapping
    ):
        raise ContractError("J4A report lacks formal primary-profile execution metadata")
    actual = execution[profile]
    expected_actual = {
        "model_id": config["model"]["model_id"],
        "model_revision": config["model"]["revision"],
        "adapter_path": None,
        "new_training": False,
        "precision": config["model"]["precision"],
        "quantization": config["model"]["quantization"],
        "profile": profile,
        "runtime_errors": 0,
    }
    if any(actual.get(key) != value for key, value in expected_actual.items()):
        raise ContractError("J4A actual primary-profile model state differs from J4B")


def _j4a_records(
    records_path: str | Path,
    report_path: str | Path,
    *,
    samples: Mapping[str, Mapping[str, Any]],
    config: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    report = read_json(report_path)
    if not isinstance(report, Mapping):
        raise ContractError("J4A report must be one JSON object")
    _validate_j4a_report(report, config)
    profile = config["source"]["j4a_profile"]
    condition = config["source"]["j4a_condition"]
    selected: dict[str, dict[str, Any]] = {}
    for record in read_jsonl(records_path):
        if record.get("profile") != profile or record.get("condition") != condition:
            continue
        sample_id = record.get("sample_id")
        if not isinstance(sample_id, str) or sample_id not in samples:
            continue
        if sample_id in selected:
            raise ContractError(f"duplicate selected J4A record: {sample_id}")
        source = samples[sample_id]
        if (
            record.get("root_id") != source["root_id"]
            or record.get("gold_rule_id") != source["gold_rule_id"]
            or record.get("runtime_error") is not None
        ):
            raise ContractError("selected J4A record differs from frozen source")
        valid = record.get("parse_valid") is True
        predicted = record.get("predicted_rule_id")
        if valid and predicted not in {"C0", "C1", "C2", "C3"}:
            raise ContractError("valid J4A record has invalid predicted rule ID")
        if not valid and predicted != "INVALID":
            raise ContractError("invalid J4A record must use predicted_rule_id=INVALID")
        selected[sample_id] = dict(record)
    if set(selected) != set(samples):
        missing = sorted(set(samples) - set(selected))[:5]
        raise ContractError(f"J4A records do not cover the frozen J4B samples: {missing}")
    return selected


def build_messages(root: Path, visible: Mapping[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": _prompt(root)},
        {
            "role": "user",
            "content": "INPUT_JSON:\n" + canonical_json(dict(visible)),
        },
    ]


def expected_panel(
    j4a_records_path: str | Path,
    j4a_report_path: str | Path,
    *,
    base: str | Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    audit_source(base=root)
    samples = unique_by(
        read_jsonl(root / SOURCE_SAMPLES), "sample_id", label="source sample"
    )
    probes = read_jsonl(root / SOURCE_PROBES)
    records = _j4a_records(
        j4a_records_path,
        j4a_report_path,
        samples=samples,
        config=config,
    )
    probes_by_sample: dict[str, list[dict[str, Any]]] = {key: [] for key in samples}
    for probe in probes:
        probes_by_sample[str(probe["sample_id"])].append(probe)

    public_rows: list[dict[str, Any]] = []
    private_rows: list[dict[str, Any]] = []
    seen_request_ids: set[str] = set()
    generation = config["generation_profile"]
    for sample_id in sorted(samples):
        sample = samples[sample_id]
        record = records[sample_id]
        gold_rule = dict(sample["gold_artifact"])
        predicted_valid = record["parse_valid"] is True
        predicted_rule = (
            artifact_for_rule(str(record["predicted_rule_id"]))
            if predicted_valid
            else None
        )
        supplied_rules: dict[str, dict[str, str] | None] = {
            "oracle_rule": gold_rule,
            "predicted_rule": predicted_rule,
            "flip_mapping_rule": flip_mapping(gold_rule),
            "flip_response_rule": flip_response(gold_rule),
            "no_rule": None,
        }
        for probe in sorted(
            probes_by_sample[sample_id], key=lambda row: str(row["probe_role"])
        ):
            probe_role = str(probe["probe_role"])
            paired_seed = uint32_seed(
                int(generation["base_seed"]), sample_id, probe_role
            )
            for context in EXPECTED_CONDITIONS:
                supplied = supplied_rules[context]
                visible = {
                    "state": probe["state"],
                    "action": "INTERACT",
                    "supplied_rule": supplied,
                }
                messages = build_messages(root, visible)
                request_id = "j4b_" + stable_digest(
                    config["protocol_id"], sample_id, probe_role, context
                )[:24]
                if request_id in seen_request_ids:
                    raise ContractError("request ID collision")
                seen_request_ids.add(request_id)
                message_hash = sha256_bytes(canonical_json(messages).encode("utf-8"))
                public_rows.append(
                    {
                        "schema_version": 1,
                        "request_id": request_id,
                        "messages": messages,
                        "messages_sha256": message_hash,
                        "request_seed": paired_seed,
                    }
                )
                private_rows.append(
                    {
                        "schema_version": 1,
                        "request_id": request_id,
                        "root_id": sample["root_id"],
                        "sample_id": sample_id,
                        "gold_rule_id": sample["gold_rule_id"],
                        "probe_id": probe["probe_id"],
                        "probe_role": probe_role,
                        "context": context,
                        "messages_sha256": message_hash,
                        "request_seed": paired_seed,
                        "predicted_rule_valid": predicted_valid,
                        "predicted_rule_id": (
                            record["predicted_rule_id"] if predicted_valid else None
                        ),
                        "predicted_rule_exact": bool(
                            predicted_valid
                            and record["predicted_rule_id"] == sample["gold_rule_id"]
                        ),
                        "expected_under_true_rule": apply_rule(
                            probe["state"], gold_rule
                        ),
                        "expected_under_supplied_rule": (
                            apply_rule(probe["state"], supplied)
                            if supplied is not None
                            else None
                        ),
                    }
                )
    order_salt = str(config["design"]["request_order_salt"])
    order = sorted(
        range(len(public_rows)),
        key=lambda index: (
            stable_digest(order_salt, public_rows[index]["request_id"]),
            public_rows[index]["request_id"],
        ),
    )
    public_rows = [public_rows[index] for index in order]
    private_rows = [private_rows[index] for index in order]
    if len(public_rows) != int(config["design"]["request_count"]):
        raise ContractError("built request denominator differs from config")
    return public_rows, private_rows


def build_panel(
    j4a_records_path: str | Path,
    j4a_report_path: str | Path,
    output_dir: str | Path,
    *,
    base: str | Path | None = None,
) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    output = Path(output_dir)
    public_path = output / "public/requests.jsonl"
    private_path = output / "scorer_only/labels.jsonl"
    receipt_path = output / "panel_receipt.json"
    refuse_existing((public_path, private_path, receipt_path))
    public_rows, private_rows = expected_panel(
        j4a_records_path, j4a_report_path, base=root
    )
    write_jsonl(public_path, public_rows)
    write_jsonl(private_path, private_rows)
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "j4a_records_sha256": sha256_file(j4a_records_path),
        "j4a_report_sha256": sha256_file(j4a_report_path),
        "source_receipt_sha256": sha256_file(root / SOURCE_RECEIPT),
        "prompt_sha256": sha256_file(root / "prompts/apply_rule.txt"),
        "public_requests_sha256": sha256_file(public_path),
        "private_labels_sha256": sha256_file(private_path),
        "request_count": len(public_rows),
        "context_counts": dict(
            sorted(Counter(row["context"] for row in private_rows).items())
        ),
        "performance_gate": None,
    }
    write_json(receipt_path, receipt)
    return audit_panel(
        j4a_records_path,
        j4a_report_path,
        output,
        base=root,
    )


def audit_panel(
    j4a_records_path: str | Path,
    j4a_report_path: str | Path,
    panel_dir: str | Path,
    *,
    base: str | Path | None = None,
) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    panel = Path(panel_dir)
    public_path = panel / "public/requests.jsonl"
    private_path = panel / "scorer_only/labels.jsonl"
    receipt_path = panel / "panel_receipt.json"
    audit_panel_files(panel, base=root)
    public_rows = read_jsonl(public_path)
    private_rows = read_jsonl(private_path)
    receipt = read_json(receipt_path)
    expected_public, expected_private = expected_panel(
        j4a_records_path, j4a_report_path, base=root
    )
    if canonical_json(public_rows) != canonical_json(expected_public):
        raise ContractError("public request panel differs from its frozen derivation")
    if canonical_json(private_rows) != canonical_json(expected_private):
        raise ContractError("private label panel differs from its frozen derivation")
    if not isinstance(receipt, Mapping) or (
        receipt.get("protocol_id") != config["protocol_id"]
        or receipt.get("j4a_records_sha256") != sha256_file(j4a_records_path)
        or receipt.get("j4a_report_sha256") != sha256_file(j4a_report_path)
        or receipt.get("source_receipt_sha256") != sha256_file(root / SOURCE_RECEIPT)
        or receipt.get("prompt_sha256") != sha256_file(root / "prompts/apply_rule.txt")
        or receipt.get("public_requests_sha256") != sha256_file(public_path)
        or receipt.get("private_labels_sha256") != sha256_file(private_path)
        or receipt.get("request_count") != config["design"]["request_count"]
        or receipt.get("performance_gate") is not None
    ):
        raise ContractError("panel receipt differs")
    if any(
        any(
            forbidden in canonical_json(row["messages"])
            for forbidden in (
                "oracle_rule",
                "predicted_rule",
                "flip_mapping_rule",
                "flip_response_rule",
                "gold_rule_id",
                "sample_id",
                "root_id",
                "expected_under",
            )
        )
        for row in public_rows
    ):
        raise ContractError("public model messages contain private panel metadata")
    return {
        "pass": True,
        "requests": len(public_rows),
        "roots": len({row["root_id"] for row in private_rows}),
        "contexts": dict(sorted(Counter(row["context"] for row in private_rows).items())),
        "paired_seed_groups": len(
            {
                (row["sample_id"], row["probe_role"], row["request_seed"])
                for row in private_rows
            }
        ),
        "performance_gate": None,
    }


def audit_panel_files(
    panel_dir: str | Path, *, base: str | Path | None = None
) -> dict[str, Any]:
    """Verify a built panel without needing the upstream J4A files again.

    This catches accidental edits, leaked text, denominator changes and public/private
    identity drift before inference or scoring. ``audit_panel`` remains the stronger
    derivation audit when the original J4A records and report are available.
    """

    root = package_root() if base is None else Path(base)
    config = load_config(root)
    source_audit = audit_source(base=root)
    panel = Path(panel_dir)
    public_path = panel / "public/requests.jsonl"
    private_path = panel / "scorer_only/labels.jsonl"
    receipt_path = panel / "panel_receipt.json"
    public_rows = read_jsonl(public_path)
    private_rows = read_jsonl(private_path)
    receipt = read_json(receipt_path)
    request_count = int(config["design"]["request_count"])
    per_context = request_count // len(EXPECTED_CONDITIONS)
    expected_context_counts = {
        context: per_context for context in EXPECTED_CONDITIONS
    }
    if not isinstance(receipt, Mapping) or (
        receipt.get("schema_version") != 1
        or receipt.get("protocol_id") != config["protocol_id"]
        or receipt.get("source_receipt_sha256")
        != sha256_file(root / SOURCE_RECEIPT)
        or receipt.get("prompt_sha256")
        != sha256_file(root / "prompts/apply_rule.txt")
        or receipt.get("public_requests_sha256") != sha256_file(public_path)
        or receipt.get("private_labels_sha256") != sha256_file(private_path)
        or receipt.get("request_count") != request_count
        or receipt.get("context_counts") != expected_context_counts
        or receipt.get("performance_gate") is not None
    ):
        raise ContractError("panel files or receipt differ from the frozen panel")
    public = unique_by(public_rows, "request_id", label="public request")
    private = unique_by(private_rows, "request_id", label="private label")
    if len(public) != request_count or len(private) != request_count:
        raise ContractError("panel denominator differs from config")
    if set(public) != set(private):
        raise ContractError("public and private panel request identities differ")
    context_counts = Counter(str(row.get("context")) for row in private_rows)
    if dict(sorted(context_counts.items())) != expected_context_counts:
        raise ContractError("panel context counts differ from config")

    pair_seeds: dict[tuple[str, str], set[int]] = {}
    forbidden = (
        "oracle_rule",
        "predicted_rule",
        "flip_mapping_rule",
        "flip_response_rule",
        "gold_rule_id",
        "sample_id",
        "root_id",
        "expected_under",
    )
    for request_id, request in public.items():
        if set(request) != {
            "schema_version",
            "request_id",
            "messages",
            "messages_sha256",
            "request_seed",
        } or request.get("schema_version") != 1:
            raise ContractError("public request envelope differs from the contract")
        messages = request.get("messages")
        if not isinstance(messages, list) or len(messages) != 2:
            raise ContractError("public request must contain one system and one user message")
        if not all(isinstance(message, Mapping) for message in messages) or [
            message.get("role") for message in messages
        ] != ["system", "user"] or any(
            not isinstance(message.get("content"), str) for message in messages
        ):
            raise ContractError("public request messages are malformed")
        expected_hash = sha256_bytes(canonical_json(messages).encode("utf-8"))
        if request.get("messages_sha256") != expected_hash:
            raise ContractError("public message hash differs from message content")
        visible_text = canonical_json(messages)
        if any(value in visible_text for value in forbidden):
            raise ContractError("public model messages contain private panel metadata")
        label = private[request_id]
        if (
            label.get("schema_version") != 1
            or label.get("messages_sha256") != expected_hash
            or label.get("request_seed") != request.get("request_seed")
            or label.get("context") not in EXPECTED_CONDITIONS
            or label.get("probe_role") not in EXPECTED_PROBES
        ):
            raise ContractError("public/private request identity differs")
        sample_id = label.get("sample_id")
        probe_role = label.get("probe_role")
        seed = request.get("request_seed")
        if (
            not isinstance(sample_id, str)
            or not isinstance(probe_role, str)
            or isinstance(seed, bool)
            or not isinstance(seed, int)
        ):
            raise ContractError("paired request identity is malformed")
        pair_seeds.setdefault((sample_id, probe_role), set()).add(seed)
    if len(pair_seeds) != source_audit["probes"] or any(
        len(values) != 1 for values in pair_seeds.values()
    ):
        raise ContractError("paired seeds differ across supplied-rule contexts")
    roots = {str(row.get("root_id")) for row in private_rows}
    samples = {str(row.get("sample_id")) for row in private_rows}
    if len(roots) != source_audit["roots"] or len(samples) != source_audit["samples"]:
        raise ContractError("panel root/sample denominator differs from frozen source")
    return {
        "pass": True,
        "requests": len(public),
        "roots": len(roots),
        "contexts": dict(sorted(context_counts.items())),
        "paired_seed_groups": len(pair_seeds),
        "performance_gate": None,
    }
