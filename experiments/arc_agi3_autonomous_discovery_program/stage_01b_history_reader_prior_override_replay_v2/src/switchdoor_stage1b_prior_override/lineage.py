"""Reader adoption and one-shot confirmation-exposure receipts.

V2 adopts the already-opened v1 reader freeze as an immutable source artifact;
it never reopens or rewrites that receipt.  A new v2 adoption receipt verifies
the five adapted checkpoints and temperatures.  A separate v2 exposure receipt
then binds that adoption to the model-free preflight certificate and owns the
new one-shot confirmation opening.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .bindings import (
    V1_PROTOCOL_ID,
    load_v1_config,
    stage1b_v1_modules,
    v1_scientific_identity,
)

ADOPTION_SCHEMA = "arc-agi3-stage01b-prior-override-reader-adoption-v2"
DRY_RUN_COMPLETION_SCHEMA = "arc-agi3-stage01b-prior-override-dry-run-completion-v2"
EXPOSURE_SCHEMA = "arc-agi3-stage01b-prior-override-confirmation-exposure-v2"
EXPECTED_V1_FINAL_STATE = "ASSAY_INDETERMINATE_NO_BELIEF_HEADROOM"
EXPECTED_V1_CONFIRMATION_ROWS = 179_712
EXPECTED_V1_CORE_GATES = 11
EXPECTED_V1_REPORT_SCHEMA = "stage01b-replay-server-return-v1"
EXPECTED_V1_CORE_GATE_IDS = frozenset(
    {
        "fresh_win_t7",
        "structured_history_oracle",
        "exact_replay",
        "belief_headroom",
        "primary_noninferiority",
        "first_intent_agreement",
        "reader_carry_over_reset",
        "p2_causal_cut",
        "postfeedback_tail_mask",
        "opposite_history_route_flip",
        "five_loso",
    }
)
EXPECTED_V1_VALIDITY_IDS = frozenset(
    {
        "orbit_exclusion",
        "denominator_exact_once",
        "prefix_pairing",
        "forbidden_field_exposure",
        "no_reader_writeback",
        "frozen_components",
        "exact_replay_match",
        "freeze_freshness",
        "finite_root_first",
        "protocol_deviation_free",
    }
)
EXPECTED_V1_READER_SEEDS = frozenset({2026081431, 2026081432, 2026081433, 2026081434, 2026081435})
ENCODER_REGISTRATION_FIELDS = (
    "model_id",
    "architecture",
    "source_commit",
    "checkpoint_key",
    "checkpoint_sha256",
    "model_input_size",
    "native_output_shape",
    "pooled_output_shape",
    "preprocess",
    "frozen",
)


class LineageError(RuntimeError):
    """Raised when an artifact cannot support the registered v2 lineage."""


def canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def value_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _parse_utc(value: object, *, name: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise LineageError(f"{name} must be a non-empty timestamp")
    try:
        result = datetime.fromisoformat(value)
    except ValueError as error:
        raise LineageError(f"{name} is not an ISO timestamp") from error
    if result.tzinfo is None:
        raise LineageError(f"{name} must include a timezone")
    return result.astimezone(UTC)


def _read_json(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise LineageError(f"cannot read JSON artifact: {source}") from error
    if not isinstance(value, dict):
        raise LineageError(f"JSON artifact is not an object: {source}")
    return value


def _atomic_write_json(path: str | Path, value: Mapping[str, Any], *, create_only: bool) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if create_only and destination.exists():
        raise LineageError(f"refusing to overwrite existing receipt: {destination}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if create_only:
            try:
                # A same-directory hard link publishes the fully fsynced file
                # atomically and, unlike exists()+replace(), can never overwrite
                # a receipt created concurrently by another process.
                os.link(temporary, destination)
            except FileExistsError as error:
                raise LineageError(
                    f"refusing to overwrite existing receipt: {destination}"
                ) from error
        else:
            os.replace(temporary, destination)
        try:
            directory_fd = os.open(destination.parent, os.O_RDONLY)
        except OSError:
            directory_fd = None
        if directory_fd is not None:
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        if temporary.exists():
            temporary.unlink()


def _scientific_config_sha256(config: Mapping[str, Any]) -> str:
    try:
        from . import config as config_module

        function = getattr(config_module, "scientific_config_sha256", None)
        if callable(function):
            return str(function(config))
    except (ImportError, AttributeError):
        pass
    return value_sha256(config)


def _scientific_implementation_sha256(explicit: str | None = None) -> str:
    if explicit is not None:
        if not _is_sha256(explicit):
            raise LineageError("v2 scientific implementation digest is malformed")
        return explicit
    try:
        from . import config as config_module

        function = getattr(config_module, "scientific_implementation_sha256", None)
        if callable(function):
            return str(function())
    except (ImportError, AttributeError):
        pass
    raise LineageError(
        "v2 scientific implementation identity is unavailable; pass it explicitly in tests"
    )


def _protocol_id(config: Mapping[str, Any]) -> str:
    value = config.get("protocol_id")
    if not isinstance(value, str) or not value:
        raise LineageError("v2 config lacks protocol_id")
    return value


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _integer_or(value: object, default: int = -1) -> int:
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _configured_reader_seeds(config: Mapping[str, Any]) -> tuple[int, ...]:
    upstream = config.get("upstream")
    adoption = upstream.get("reader_adoption") if isinstance(upstream, Mapping) else None
    raw = adoption.get("seeds") if isinstance(adoption, Mapping) else None
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise LineageError("v2 config lacks upstream.reader_adoption.seeds")
    try:
        seeds = tuple(int(seed) for seed in raw)
    except (TypeError, ValueError) as error:
        raise LineageError("v2 reader seed registration is malformed") from error
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise LineageError("v2 config does not register one ordered five-seed reader grid")
    if adoption.get("source_family") != "adapted":
        raise LineageError("v2 config may adopt only the adapted reader family")
    return seeds


def _configured_checkpoint_schema(config: Mapping[str, Any]) -> str:
    upstream = config.get("upstream")
    adoption = upstream.get("reader_adoption") if isinstance(upstream, Mapping) else None
    value = adoption.get("source_checkpoint_schema") if isinstance(adoption, Mapping) else None
    if not isinstance(value, str) or not value:
        raise LineageError("v2 config lacks the source reader checkpoint schema")
    return value


def _encoder_registration(config: Mapping[str, Any]) -> dict[str, Any]:
    upstream = config.get("upstream")
    encoder = upstream.get("encoder") if isinstance(upstream, Mapping) else None
    if not isinstance(encoder, Mapping):
        raise LineageError("config lacks the registered V-JEPA encoder")
    record = {field: encoder.get(field) for field in ENCODER_REGISTRATION_FIELDS}
    if not (
        isinstance(record["source_commit"], str)
        and len(record["source_commit"]) == 40
        and all(character in "0123456789abcdef" for character in record["source_commit"])
    ):
        raise LineageError("registered V-JEPA source commit is malformed")
    if not _is_sha256(record["checkpoint_sha256"]):
        raise LineageError("registered V-JEPA checkpoint digest is malformed")
    if record["frozen"] is not True:
        raise LineageError("registered V-JEPA encoder must remain frozen")
    return record


def _verify_self_hash(value: Mapping[str, Any], *, field: str) -> None:
    claimed = value.get(field)
    payload = {key: item for key, item in value.items() if key != field}
    if not isinstance(claimed, str) or claimed != value_sha256(payload):
        raise LineageError(f"{field} does not verify")


def _load_checkpoint_map(
    value: Mapping[str, Any] | str | Path | None,
) -> dict[str, Path]:
    if value is None:
        return {}
    raw: Mapping[str, Any]
    if isinstance(value, (str, Path)):
        raw = _read_json(value)
    elif isinstance(value, Mapping):
        raw = value
    else:
        raise LineageError("checkpoint_map must be a mapping, JSON path, or None")
    for key in ("adapted", "checkpoints", "checkpoint_map"):
        nested = raw.get(key)
        if isinstance(nested, Mapping):
            raw = nested
            break
    result: dict[str, Path] = {}
    for seed, item in raw.items():
        path_value = item.get("path") if isinstance(item, Mapping) else item
        if not isinstance(path_value, (str, os.PathLike)):
            raise LineageError(f"checkpoint_map entry {seed!r} lacks a path")
        result[str(seed)] = Path(path_value).expanduser()
    return result


def resolve_adapted_checkpoint_grid(
    expected_grid: Mapping[str, Any],
    seeds: Sequence[int],
    *,
    checkpoint_dir: str | Path | None = None,
    checkpoint_map: Mapping[str, Any] | str | Path | None = None,
) -> dict[int, Path]:
    """Resolve relocated adapted checkpoints and verify their byte identities.

    Exact paths are an engineering concern.  The v1 seed mapping, checkpoint
    filenames, file digests, and later state-dict digests remain scientific.
    """

    registered_seeds = tuple(int(seed) for seed in seeds)
    if len(registered_seeds) != 5 or len(set(registered_seeds)) != 5:
        raise LineageError("adapted checkpoint resolution requires five unique registered seeds")
    explicit = _load_checkpoint_map(checkpoint_map)
    if explicit and set(explicit) != {str(seed) for seed in registered_seeds}:
        raise LineageError("explicit checkpoint_map must contain exactly the registered five seeds")
    directory = None if checkpoint_dir is None else Path(checkpoint_dir).expanduser()
    resolved: dict[int, Path] = {}
    for seed in registered_seeds:
        entry = expected_grid.get(str(seed))
        if not isinstance(entry, Mapping):
            raise LineageError(f"v1 freeze lacks adapted checkpoint seed {seed}")
        expected_sha = entry.get("file_sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise LineageError(f"v1 checkpoint seed {seed} lacks file_sha256")
        name = f"seed_{int(seed)}.pt"
        candidates: list[Path] = []
        if explicit:
            candidate = explicit.get(str(seed))
            if candidate is None:
                raise LineageError(f"explicit checkpoint_map omits seed {seed}")
            candidates.append(candidate)
        else:
            if directory is not None:
                candidates.extend(
                    (
                        directory / name,
                        directory / "adapted" / name,
                        directory / "checkpoints" / "adapted" / name,
                    )
                )
            hint = entry.get("path") or entry.get("path_hint")
            if isinstance(hint, str) and hint:
                candidates.append(Path(hint).expanduser())
        seen: set[Path] = set()
        checked: list[str] = []
        for candidate in candidates:
            candidate = candidate.resolve()
            if candidate in seen:
                continue
            seen.add(candidate)
            if not candidate.is_file():
                checked.append(f"{candidate} (missing)")
                continue
            observed = file_sha256(candidate)
            if observed != expected_sha:
                checked.append(f"{candidate} (sha256={observed})")
                continue
            resolved[int(seed)] = candidate
            break
        if int(seed) not in resolved:
            raise LineageError(
                f"cannot resolve byte-identical adapted checkpoint for seed {seed}; tried {checked}"
            )
    if len(resolved) != len(registered_seeds):
        raise LineageError("adapted checkpoint grid is incomplete")
    return resolved


def _extract_json_fences(markdown: str) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    cursor = 0
    while True:
        start = markdown.find("```json", cursor)
        if start < 0:
            break
        start = markdown.find("\n", start)
        if start < 0:
            break
        end = markdown.find("\n```", start + 1)
        if end < 0:
            break
        try:
            value = json.loads(markdown[start + 1 : end])
        except json.JSONDecodeError:
            cursor = end + 4
            continue
        if isinstance(value, dict):
            results.append(value)
        cursor = end + 4
    return results


def _finite_report_value(value: object, *, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise LineageError(f"v1 report {name} is not numeric") from error
    if not math.isfinite(result):
        raise LineageError(f"v1 report {name} is not finite")
    return result


def _report_ci_lower(row: Mapping[str, Any], *, name: str) -> float:
    value = row.get("confidence_interval")
    if isinstance(value, Mapping):
        lower = value.get("lower", value.get("ci_lower"))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) == 2:
        lower = value[0]
    else:
        lower = row.get("ci_lower")
    return _finite_report_value(lower, name=f"{name}.ci_lower")


def _verify_v1_core_gate_evidence(report: Mapping[str, Any], core: Mapping[str, Any]) -> None:
    validity_rows = report.get("validity")
    if not isinstance(validity_rows, Sequence) or isinstance(validity_rows, (str, bytes)):
        raise LineageError("v1 server return lacks its exact validity ledger")
    validity_index: dict[str, Mapping[str, Any]] = {}
    for row in validity_rows:
        if not isinstance(row, Mapping):
            raise LineageError("v1 validity ledger contains a malformed row")
        check_id = str(row.get("check_id", ""))
        if not check_id or check_id in validity_index:
            raise LineageError("v1 validity ledger repeats or omits a check id")
        validity_index[check_id] = row
    if set(validity_index) != EXPECTED_V1_VALIDITY_IDS or any(
        row.get("status") != "PASS" for row in validity_index.values()
    ):
        raise LineageError("v1 validity ledger is not the registered all-PASS set")

    controls = core.get("controls")
    if not isinstance(controls, Sequence) or isinstance(controls, (str, bytes)):
        raise LineageError("v1 core panel lacks control evidence")
    control_index: dict[str, Mapping[str, Any]] = {}
    for row in controls:
        if not isinstance(row, Mapping):
            raise LineageError("v1 core controls contain a malformed row")
        control_id = str(row.get("control_id", ""))
        if not control_id or control_id in control_index:
            raise LineageError("v1 core controls repeat or omit a control id")
        control_index[control_id] = row
    specifications: dict[str, tuple[float, float | None, bool]] = {
        "fresh_win_t7_accuracy": (0.95, 0.90, False),
        "structured_history_oracle_exact_match": (1.0, None, False),
        "exact_replay_match": (1.0, None, False),
        "exact_minus_level_reset_l2_efficiency": (0.02, 0.0, True),
        "exact_flipped_first_intent_disagreement": (0.95, None, False),
        "reader_first_intent_agreement": (0.95, 0.90, False),
        "reader_minus_level_reset_l2_efficiency": (0.02, 0.0, True),
        "p2_first_intent_agreement": (0.95, 0.90, False),
        "tail_masked_first_intent_agreement": (0.95, 0.90, False),
        "opposite_history_route_flip": (0.95, 0.90, False),
    }
    if set(control_index) != set(specifications):
        raise LineageError("v1 core control registry differs")
    control_pass: dict[str, bool] = {}
    for control_id, (point_min, lower_min, strict_lower) in specifications.items():
        row = control_index[control_id]
        estimate = _finite_report_value(row.get("estimate"), name=f"{control_id}.estimate")
        passed = estimate >= point_min
        if lower_min is not None:
            lower = _report_ci_lower(row, name=control_id)
            passed = passed and (lower > lower_min if strict_lower else lower >= lower_min)
        if row.get("status") != ("PASS" if passed else "FAIL") or not passed:
            raise LineageError(f"v1 core control gate does not recompute: {control_id}")
        control_pass[control_id] = passed

    primary = core.get("primary")
    if not isinstance(primary, Mapping):
        raise LineageError("v1 core panel lacks primary evidence")
    primary_estimate = _finite_report_value(primary.get("estimate"), name="primary.estimate")
    primary_lower = _report_ci_lower(primary, name="primary")
    primary_pass = primary_estimate >= -0.01 and primary_lower >= -0.02
    if (
        not primary_pass
        or primary.get("decision") != "PASS"
        or _integer_or(primary.get("independent_roots")) != 2304
    ):
        raise LineageError("v1 core primary gate does not recompute")

    loso = core.get("loso")
    if not isinstance(loso, Sequence) or isinstance(loso, (str, bytes)):
        raise LineageError("v1 core panel lacks LOSO evidence")
    loso_index: dict[int, Mapping[str, Any]] = {}
    for row in loso:
        if not isinstance(row, Mapping):
            raise LineageError("v1 core LOSO evidence contains a malformed row")
        seed = _integer_or(row.get("left_out_seed"), default=-1)
        if seed < 0 or seed in loso_index:
            raise LineageError("v1 core LOSO evidence repeats or omits a seed")
        loso_index[seed] = row
    loso_pass = set(loso_index) == EXPECTED_V1_READER_SEEDS and all(
        _finite_report_value(row.get("estimate"), name=f"loso.{seed}.estimate") >= -0.02
        and row.get("status") == "PASS"
        for seed, row in loso_index.items()
    )
    if not loso_pass:
        raise LineageError("v1 core LOSO gate does not recompute")

    gate_rows = report.get("states", {}).get("qualification_gates")
    if not isinstance(gate_rows, Sequence) or isinstance(gate_rows, (str, bytes)):
        raise LineageError("v1 server return lacks qualification gates")
    core_gate_index: dict[str, Mapping[str, Any]] = {}
    for row in gate_rows:
        if not isinstance(row, Mapping) or row.get("panel") != "core_uniform":
            continue
        gate_id = str(row.get("gate_id", ""))
        if not gate_id or gate_id in core_gate_index:
            raise LineageError("v1 core gate registry repeats or omits a gate id")
        core_gate_index[gate_id] = row
    expected_gate_values = {
        "fresh_win_t7": control_pass["fresh_win_t7_accuracy"],
        "structured_history_oracle": control_pass["structured_history_oracle_exact_match"],
        "exact_replay": control_pass["exact_replay_match"],
        "belief_headroom": control_pass["exact_minus_level_reset_l2_efficiency"]
        and control_pass["exact_flipped_first_intent_disagreement"],
        "primary_noninferiority": primary_pass,
        "first_intent_agreement": control_pass["reader_first_intent_agreement"],
        "reader_carry_over_reset": control_pass["reader_minus_level_reset_l2_efficiency"],
        "p2_causal_cut": control_pass["p2_first_intent_agreement"],
        "postfeedback_tail_mask": control_pass["tail_masked_first_intent_agreement"],
        "opposite_history_route_flip": control_pass["opposite_history_route_flip"],
        "five_loso": loso_pass,
    }
    if set(core_gate_index) != EXPECTED_V1_CORE_GATE_IDS or any(
        row.get("status") != ("PASS" if expected_gate_values[gate_id] else "FAIL")
        or not expected_gate_values[gate_id]
        for gate_id, row in core_gate_index.items()
    ):
        raise LineageError("v1 core qualification gates do not match their evidence")


def verify_v1_core_report(
    path: str | Path,
    *,
    expected_config_sha256: str | None = None,
    expected_protocol_sha256: str | None = None,
    expected_scientific_implementation_sha256: str | None = None,
    expected_freeze_receipt_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify the completed v1 report used as the immutable core evidence anchor."""

    source = Path(path)
    try:
        markdown = source.read_text(encoding="utf-8")
    except OSError as error:
        raise LineageError(f"cannot read v1 server return: {source}") from error
    fences = _extract_json_fences(markdown)
    if not fences:
        raise LineageError("v1 server return lacks a machine-readable JSON appendix")
    report = fences[-1]
    identity = report.get("identity")
    observed_protocols = (
        {identity.get("protocol_id"), identity.get("registered_protocol_id")}
        if isinstance(identity, Mapping)
        else set()
    )
    if (
        report.get("schema_version") != EXPECTED_V1_REPORT_SCHEMA
        or V1_PROTOCOL_ID not in observed_protocols
        or identity.get("renderer_schema_version") != EXPECTED_V1_REPORT_SCHEMA
    ):
        raise LineageError("v1 server return protocol identity differs")
    expected_identity = {
        "config_sha256": expected_config_sha256,
        "protocol_sha256": expected_protocol_sha256,
        "scientific_implementation_sha256": expected_scientific_implementation_sha256,
        "freeze_receipt_sha256": expected_freeze_receipt_sha256,
    }
    for field, expected in expected_identity.items():
        observed = identity.get(field)
        if expected is not None and observed != expected:
            raise LineageError(f"v1 server return {field} differs from its adopted source")
        if expected is None and not _is_sha256(observed):
            raise LineageError(f"v1 server return {field} is malformed")
    _parse_utc(identity.get("generated_at_utc"), name="v1 report generated_at_utc")
    validity = report.get("validity_summary")
    if not isinstance(validity, Mapping) or validity.get("status") != "PASS":
        raise LineageError("v1 server return does not prove validity PASS")
    panels = report.get("panels")
    core = panels.get("core_uniform") if isinstance(panels, Mapping) else None
    if not isinstance(core, Mapping) or core.get("status") != "PASS":
        raise LineageError("v1 server return does not prove core_uniform PASS")
    states = report.get("states")
    if not isinstance(states, Mapping):
        raise LineageError("v1 server return lacks registered state adjudication")
    final_state = states.get("final_run_state")
    if final_state != EXPECTED_V1_FINAL_STATE:
        raise LineageError(
            f"v1 final state differs: expected {EXPECTED_V1_FINAL_STATE}, got {final_state}"
        )
    panel_statuses = states.get("panel_statuses")
    if not isinstance(panel_statuses, Mapping) or panel_statuses.get("core_uniform") != "PASS":
        raise LineageError("v1 state adjudication does not preserve core_uniform PASS")
    _verify_v1_core_gate_evidence(report, core)
    passed = EXPECTED_V1_CORE_GATES
    denominator = report.get("denominator_summary")
    if not isinstance(denominator, Mapping):
        raise LineageError("v1 server return lacks denominator closure")
    expected_rows = _integer_or(denominator.get("expected_rows"))
    observed_rows = _integer_or(denominator.get("observed_rows"))
    if (
        denominator.get("status") != "PASS"
        or expected_rows != EXPECTED_V1_CONFIRMATION_ROWS
        or observed_rows != EXPECTED_V1_CONFIRMATION_ROWS
        or _integer_or(denominator.get("missing_rows")) != 0
        or _integer_or(denominator.get("duplicate_rows")) != 0
        or _integer_or(denominator.get("invalid_rows")) != 0
    ):
        raise LineageError("v1 server return denominator is not the registered exact closure")
    return {
        "available": True,
        "server_return_file_sha256": file_sha256(source),
        "canonical_json_sha256": value_sha256(report),
        "validity_status": "PASS",
        "core_uniform_status": "PASS",
        "core_uniform_gate_pass_count": passed,
        "core_uniform_gate_total": EXPECTED_V1_CORE_GATES,
        "confirmation_rows": observed_rows,
        "final_run_state": final_state,
    }


def _configured_core_requirement(config: Mapping[str, Any]) -> bool:
    candidates: list[Any] = [config.get("adopted_reader")]
    upstream = config.get("upstream")
    if isinstance(upstream, Mapping):
        candidates.extend(
            upstream.get(key) for key in ("stage1b_v1", "stage1b_replay_v1", "adopted_reader")
        )
    for value in candidates:
        if isinstance(value, Mapping) and "require_v1_core_evidence" in value:
            return bool(value["require_v1_core_evidence"])
    # The v2 stress experiment remains runnable without the historical report;
    # its scorer then emits the registered parent-core-unverified state.  A
    # caller may make the anchor mandatory for a combined qualification run.
    return False


def adopt_v1_reader(
    config: Mapping[str, Any],
    *,
    v1_freeze_receipt: str | Path,
    destination: str | Path,
    v1_base: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    checkpoint_map: Mapping[str, Any] | str | Path | None = None,
    v33_dir: str | Path | None = None,
    v1_server_return: str | Path | None = None,
    require_v1_core_evidence: bool | None = None,
    v2_implementation_sha256: str | None = None,
) -> dict[str, Any]:
    """Create one immutable v2 receipt adopting the completed v1 reader grid."""

    modules = stage1b_v1_modules(v1_base)
    v1_config = load_v1_config(v1_base)
    v1_identity = v1_scientific_identity(v1_base)
    freeze_path = Path(v1_freeze_receipt)
    freeze = modules.train.verify_freeze_receipt(
        v1_config,
        freeze_path,
        require_current_implementation=True,
    )
    if freeze.get("confirmation_generated_or_read") is not True:
        raise LineageError("v1 freeze must be the already-opened completed-experiment receipt")
    frozen_at = _parse_utc(freeze.get("frozen_at_utc"), name="v1 frozen_at_utc")
    opened_at = _parse_utc(
        freeze.get("confirmation_opened_at_utc"), name="v1 confirmation_opened_at_utc"
    )
    if opened_at <= frozen_at:
        raise LineageError("v1 freeze/open temporal ordering is invalid")
    if (
        freeze.get("scientific_implementation_sha256")
        != v1_identity["scientific_implementation_sha256"]
    ):
        raise LineageError("v1 freeze binds another v1 scientific implementation")
    seeds = tuple(int(seed) for seed in modules.config.model_seeds(v1_config))
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise LineageError("v1 reader source is not the registered five-seed grid")
    configured_seeds = _configured_reader_seeds(config)
    if seeds != configured_seeds:
        raise LineageError("v1 reader seed order differs from the registered v2 adoption")
    checkpoint_schema = _configured_checkpoint_schema(config)
    if checkpoint_schema != modules.models.STAGE1B_CHECKPOINT_SCHEMA:
        raise LineageError("v2 config registers another v1 reader checkpoint schema")
    v1_encoder = _encoder_registration(v1_config)
    v2_encoder = _encoder_registration(config)
    if v1_encoder != v2_encoder:
        raise LineageError("v1 and v2 register different V-JEPA encoder identities")
    reader_grid = freeze.get("reader_checkpoint_grid")
    adapted_grid = reader_grid.get("adapted") if isinstance(reader_grid, Mapping) else None
    calibration = freeze.get("calibration_receipts")
    adapted_calibration = calibration.get("adapted") if isinstance(calibration, Mapping) else None
    if not isinstance(adapted_grid, Mapping) or set(adapted_grid) != {str(seed) for seed in seeds}:
        raise LineageError("v1 freeze adapted checkpoint grid is incomplete or contains extras")
    if not isinstance(adapted_calibration, Mapping) or set(adapted_calibration) != {
        str(seed) for seed in seeds
    }:
        raise LineageError("v1 freeze adapted calibration grid is incomplete or contains extras")
    paths = resolve_adapted_checkpoint_grid(
        adapted_grid,
        seeds,
        checkpoint_dir=checkpoint_dir,
        checkpoint_map=checkpoint_map,
    )
    checkpoint_records: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        entry = adapted_grid[str(seed)]
        model, checkpoint = modules.train.load_reader_checkpoint(
            paths[seed],
            config=v1_config,
            family="adapted",
            seed=seed,
            device="cpu",
            expected_implementation_sha256=str(freeze["scientific_implementation_sha256"]),
        )
        observed_state = str(modules.models.state_dict_sha256(model.state_dict()))
        expected_state = entry.get("model_state_sha256")
        if (
            observed_state != expected_state
            or checkpoint.get("model_state_sha256") != expected_state
        ):
            raise LineageError(f"adapted reader state identity differs for seed {seed}")
        if any(parameter.requires_grad for parameter in model.parameters()):
            raise LineageError(f"adapted reader seed {seed} was not loaded frozen")
        final_epoch = int(entry.get("final_epoch", checkpoint.get("final_epoch", -1)))
        expected_final_epoch = int(v1_config["training"]["epochs"])
        if final_epoch != expected_final_epoch:
            raise LineageError(f"adapted checkpoint is not the fixed final epoch for seed {seed}")
        checkpoint_records[str(seed)] = {
            "logical_name": f"seed_{seed}.pt",
            "path_hint": str(paths[seed]),
            "file_sha256": str(entry["file_sha256"]),
            "model_state_sha256": observed_state,
            "final_epoch": final_epoch,
        }
    temperature_records: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        entry = adapted_calibration[str(seed)]
        if not isinstance(entry, Mapping):
            raise LineageError(f"adapted calibration entry is malformed for seed {seed}")
        temperature = float(entry.get("selected_temperature", float("nan")))
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise LineageError(f"adapted calibration temperature is invalid for seed {seed}")
        for field in (
            "file_sha256",
            "receipt_sha256",
            "selection_split_rows_sha256",
            "selection_logits_sha256",
        ):
            if not _is_sha256(entry.get(field)):
                raise LineageError(f"adapted calibration {field} is malformed for seed {seed}")
        temperature_records[str(seed)] = {
            "selected_temperature": temperature,
            "receipt_file_sha256": entry.get("file_sha256"),
            "receipt_sha256": entry.get("receipt_sha256"),
            "selection_split_rows_sha256": entry.get("selection_split_rows_sha256"),
            "selection_logits_sha256": entry.get("selection_logits_sha256"),
        }
    upstream_grid = freeze.get("upstream_v33_grid")
    if not isinstance(upstream_grid, Mapping) or set(upstream_grid) != {
        str(seed) for seed in seeds
    }:
        raise LineageError("v1 freeze upstream V3.3 grid is incomplete or contains extras")
    if v33_dir is not None:
        observed_grid = modules.models.load_v33_checkpoint_grid(
            v33_dir, config=v1_config, device="cpu"
        )
        if tuple(observed_grid) != seeds:
            raise LineageError("V3.3 directory does not contain the registered ordered seed grid")
        for seed, bundle in observed_grid.items():
            expected = upstream_grid[str(seed)]
            if not isinstance(expected, Mapping) or any(
                expected.get(key) != wanted
                for key, wanted in {
                    "file_sha256": bundle.checkpoint_sha256,
                    "t7_state_sha256": bundle.t7_state_sha256,
                    "history_state_sha256": bundle.history_state_sha256,
                }.items()
            ):
                raise LineageError(f"V3.3 grid differs from v1 freeze at seed {seed}")
    required_core = (
        _configured_core_requirement(config)
        if require_v1_core_evidence is None
        else bool(require_v1_core_evidence)
    )
    if v1_server_return is None:
        if required_core:
            raise LineageError("formal adoption requires the real v1 server-return core evidence")
        core_evidence: dict[str, Any] = {
            "available": False,
            "qualification_consequence": (
                "v2 stress evidence cannot be combined into overall Stage 1B qualification"
            ),
        }
    else:
        core_evidence = verify_v1_core_report(
            v1_server_return,
            expected_config_sha256=v1_identity["config_sha256"],
            expected_protocol_sha256=v1_identity["protocol_file_sha256"],
            expected_scientific_implementation_sha256=v1_identity[
                "scientific_implementation_sha256"
            ],
            expected_freeze_receipt_sha256=freeze["freeze_receipt_sha256"],
        )
    payload: dict[str, Any] = {
        "receipt_schema": ADOPTION_SCHEMA,
        "protocol_id": _protocol_id(config),
        "config_sha256": _scientific_config_sha256(config),
        "scientific_implementation_sha256": _scientific_implementation_sha256(
            v2_implementation_sha256
        ),
        "adopted_at_utc": utc_now(),
        "source_v1": {
            **v1_identity,
            "freeze_receipt_file_sha256": file_sha256(freeze_path),
            "freeze_receipt_sha256": freeze.get("freeze_receipt_sha256"),
            "frozen_at_utc": freeze.get("frozen_at_utc"),
            "confirmation_opened_at_utc": freeze.get("confirmation_opened_at_utc"),
            "confirmation_generated_or_read": True,
        },
        "reader": {
            "family": "adapted",
            "source_checkpoint_schema": checkpoint_schema,
            "seeds": list(seeds),
            "checkpoint_grid": checkpoint_records,
            "temperature_grid": temperature_records,
            "upstream_v33_grid": {
                str(seed): {
                    key: upstream_grid[str(seed)].get(key)
                    for key in ("file_sha256", "t7_state_sha256", "history_state_sha256")
                }
                for seed in seeds
            },
            "encoder_registration": v2_encoder,
            "ensemble": "arithmetic_mean_of_five_calibrated_probability_pairs",
            "no_parameter_or_temperature_mutation": True,
        },
        "v1_core_evidence": core_evidence,
    }
    payload["adoption_receipt_sha256"] = value_sha256(payload)
    _atomic_write_json(destination, payload, create_only=True)
    return payload


def verify_adoption_receipt(
    config: Mapping[str, Any],
    path: str | Path,
    *,
    v1_base: str | Path | None = None,
    require_core_evidence: bool | None = None,
    v2_implementation_sha256: str | None = None,
) -> dict[str, Any]:
    value = _read_json(path)
    _verify_self_hash(value, field="adoption_receipt_sha256")
    if (
        value.get("receipt_schema") != ADOPTION_SCHEMA
        or value.get("protocol_id") != _protocol_id(config)
        or value.get("config_sha256") != _scientific_config_sha256(config)
        or value.get("scientific_implementation_sha256")
        != _scientific_implementation_sha256(v2_implementation_sha256)
    ):
        raise LineageError("reader adoption receipt scientific identity differs")
    source = value.get("source_v1")
    if not isinstance(source, Mapping) or source.get("confirmation_generated_or_read") is not True:
        raise LineageError("reader adoption does not bind an opened v1 freeze")
    _parse_utc(value.get("adopted_at_utc"), name="reader adopted_at_utc")
    frozen_at = _parse_utc(source.get("frozen_at_utc"), name="source v1 frozen_at_utc")
    opened_at = _parse_utc(
        source.get("confirmation_opened_at_utc"),
        name="source v1 confirmation_opened_at_utc",
    )
    if opened_at <= frozen_at:
        raise LineageError("reader adoption records invalid source freeze/open ordering")
    for field in ("freeze_receipt_file_sha256", "freeze_receipt_sha256"):
        if not _is_sha256(source.get(field)):
            raise LineageError(f"reader adoption source {field} is malformed")
    current_v1 = v1_scientific_identity(v1_base)
    if any(source.get(key) != current_v1[key] for key in current_v1):
        raise LineageError("reader adoption binds another v1 source implementation")
    reader = value.get("reader")
    if (
        not isinstance(reader, Mapping)
        or reader.get("family") != "adapted"
        or reader.get("source_checkpoint_schema") != _configured_checkpoint_schema(config)
    ):
        raise LineageError("reader adoption family differs from adapted")
    seeds = reader.get("seeds")
    checkpoints = reader.get("checkpoint_grid")
    temperatures = reader.get("temperature_grid")
    if (
        not isinstance(seeds, list)
        or tuple(seeds) != _configured_reader_seeds(config)
        or not isinstance(checkpoints, Mapping)
        or not isinstance(temperatures, Mapping)
        or set(checkpoints) != {str(seed) for seed in seeds}
        or set(temperatures) != {str(seed) for seed in seeds}
        or reader.get("ensemble") != "arithmetic_mean_of_five_calibrated_probability_pairs"
        or reader.get("no_parameter_or_temperature_mutation") is not True
    ):
        raise LineageError("reader adoption five-seed grid is malformed")
    for seed in seeds:
        checkpoint = checkpoints[str(seed)]
        temperature_entry = temperatures[str(seed)]
        if not isinstance(checkpoint, Mapping) or any(
            not _is_sha256(checkpoint.get(field)) for field in ("file_sha256", "model_state_sha256")
        ):
            raise LineageError(f"reader adoption checkpoint identity is malformed for seed {seed}")
        if checkpoint.get("logical_name") != f"seed_{int(seed)}.pt":
            raise LineageError(f"reader adoption checkpoint/seed mapping differs for seed {seed}")
        if _integer_or(checkpoint.get("final_epoch")) != 20:
            raise LineageError(f"reader adoption final epoch differs for seed {seed}")
        if not isinstance(temperature_entry, Mapping):
            raise LineageError(f"reader adoption temperature entry is malformed for seed {seed}")
        temperature = float(temperature_entry.get("selected_temperature", float("nan")))
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise LineageError(f"reader adoption temperature is invalid for seed {seed}")
        for field in (
            "receipt_file_sha256",
            "receipt_sha256",
            "selection_split_rows_sha256",
            "selection_logits_sha256",
        ):
            if not _is_sha256(temperature_entry.get(field)):
                raise LineageError(
                    f"reader adoption temperature {field} is malformed for seed {seed}"
                )
    upstream_grid = reader.get("upstream_v33_grid")
    if not isinstance(upstream_grid, Mapping) or set(upstream_grid) != {
        str(seed) for seed in seeds
    }:
        raise LineageError("reader adoption V3.3 grid is malformed")
    for seed in seeds:
        entry = upstream_grid[str(seed)]
        if not isinstance(entry, Mapping) or any(
            not _is_sha256(entry.get(field))
            for field in ("file_sha256", "t7_state_sha256", "history_state_sha256")
        ):
            raise LineageError(f"reader adoption V3.3 identity is malformed for seed {seed}")
    if reader.get("encoder_registration") != _encoder_registration(config):
        raise LineageError("reader adoption encoder registration differs")
    required_core = (
        _configured_core_requirement(config)
        if require_core_evidence is None
        else bool(require_core_evidence)
    )
    core = value.get("v1_core_evidence")
    if not isinstance(core, Mapping) or not isinstance(core.get("available"), bool):
        raise LineageError("reader adoption v1 core-evidence record is malformed")
    if core.get("available") is True and (
        not _is_sha256(core.get("server_return_file_sha256"))
        or not _is_sha256(core.get("canonical_json_sha256"))
        or core.get("validity_status") != "PASS"
        or core.get("core_uniform_status") != "PASS"
        or _integer_or(core.get("core_uniform_gate_pass_count")) != EXPECTED_V1_CORE_GATES
        or _integer_or(core.get("core_uniform_gate_total")) != EXPECTED_V1_CORE_GATES
        or _integer_or(core.get("confirmation_rows")) != EXPECTED_V1_CONFIRMATION_ROWS
        or core.get("final_run_state") != EXPECTED_V1_FINAL_STATE
    ):
        raise LineageError("reader adoption v1 core-evidence summary is malformed")
    if required_core and (not isinstance(core, Mapping) or core.get("available") is not True):
        raise LineageError("reader adoption lacks required v1 core evidence")
    return value


def _artifact_mapping(
    value: Mapping[str, Any] | str | Path,
) -> tuple[dict[str, Any], str | None, str]:
    if isinstance(value, Mapping):
        # run_preflight returns the written certificate plus its convenience
        # path.  The path is deliberately outside the certificate self-hash.
        payload = {key: item for key, item in value.items() if key != "certificate_path"}
        path_hint = value.get("certificate_path")
        file_sha = None
        if isinstance(path_hint, (str, Path)) and Path(path_hint).is_file():
            if _read_json(path_hint) != payload:
                raise LineageError("certificate mapping differs from its written artifact")
            file_sha = file_sha256(path_hint)
        return payload, file_sha, value_sha256(payload)
    path = Path(value)
    payload = _read_json(path)
    return payload, file_sha256(path), value_sha256(payload)


def verify_model_free_assay_certificate(
    config: Mapping[str, Any],
    artifact: Mapping[str, Any] | str | Path,
    *,
    split: str,
    expected_root_bank_sha256: str,
    expected_confirmation_exposure_sha256: str | None = None,
    require_pass: bool,
    v2_implementation_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify the exact registered model-free assay, including every gate."""

    if split not in {"preflight", "confirmation"}:
        raise LineageError(f"unregistered model-free assay split: {split}")
    if not _is_sha256(expected_root_bank_sha256):
        raise LineageError("expected model-free assay root digest is malformed")
    certificate, _, _ = _artifact_mapping(artifact)
    implementation = _scientific_implementation_sha256(v2_implementation_sha256)
    hash_field = (
        "preflight_certificate_sha256"
        if split == "preflight"
        else "confirmation_assay_certificate_sha256"
    )
    _verify_self_hash(certificate, field=hash_field)
    expected_schema = (
        "stage01b-prior-override-model-free-preflight-v2"
        if split == "preflight"
        else "stage01b-prior-override-confirmation-assay-v2"
    )
    expected_failure_state = (
        "PREFLIGHT_ASSAY_NOT_FALSIFIABLE"
        if split == "preflight"
        else "ASSAY_INDETERMINATE_NO_BELIEF_HEADROOM"
    )
    split_config = config["design"]["splits"][split]
    expected_roots = int(split_config["independent_root_dyad_count"])
    expected_per_cell = int(split_config["independent_root_dyads_per_factor_cell"])
    metric_order = (
        "exact_minus_reset_conflict_efficiency",
        "exact_reset_conflict_disagreement",
        "exact_flipped_conflict_disagreement",
        "exact_reset_consistent_agreement",
        "conflict_first_feedback_continue",
        "consistent_first_feedback_win",
        "exact_replay_match",
    )
    decision = config["decision"][
        "preflight_assay" if split == "preflight" else "confirmation_assay"
    ]
    specifications: dict[str, tuple[float, float, bool]] = {
        "exact_minus_reset_conflict_efficiency": (
            float(decision["exact_minus_reset_conflict_efficiency_point_min"]),
            float(decision["exact_minus_reset_conflict_efficiency_ci_lower_strictly_above"]),
            True,
        ),
        "exact_reset_conflict_disagreement": (
            float(decision["exact_reset_conflict_first_intent_disagreement_point_min"]),
            float(decision["exact_reset_conflict_first_intent_disagreement_ci_lower_min"]),
            False,
        ),
        "exact_flipped_conflict_disagreement": (
            float(decision["exact_flipped_first_intent_disagreement_point_min"]),
            float(decision["exact_flipped_first_intent_disagreement_ci_lower_min"]),
            False,
        ),
        "exact_reset_consistent_agreement": (
            float(decision["consistent_exact_reset_first_intent_agreement_point_min"]),
            float(decision["consistent_exact_reset_first_intent_agreement_ci_lower_min"]),
            False,
        ),
        "exact_replay_match": (1.0, 1.0, False),
    }
    if split == "preflight":
        specifications.update(
            {
                "conflict_first_feedback_continue": (
                    float(decision["conflict_first_factual_goal_entry_continue_point_min"]),
                    float(decision["conflict_first_factual_goal_entry_continue_ci_lower_min"]),
                    False,
                ),
                "consistent_first_feedback_win": (
                    float(decision["consistent_first_factual_goal_entry_win_point_min"]),
                    float(decision["consistent_first_factual_goal_entry_win_ci_lower_min"]),
                    False,
                ),
            }
        )
    if (
        certificate.get("receipt_schema") != expected_schema
        or certificate.get("protocol_id") != _protocol_id(config)
        or certificate.get("config_sha256") != _scientific_config_sha256(config)
        or certificate.get("scientific_implementation_sha256") != implementation
        or certificate.get("split") != split
        or certificate.get("formal") is not True
        or _integer_or(certificate.get("independent_roots")) != expected_roots
        or _integer_or(certificate.get("branch_rows")) != expected_roots * 4
        or certificate.get("root_bank_sha256") != expected_root_bank_sha256
        or not _is_sha256(certificate.get("root_audit_sha256"))
        or not _is_sha256(certificate.get("branch_rows_sha256"))
        or not isinstance(certificate.get("stage1a_identity"), Mapping)
        or certificate.get("learned_model_calls") != 0
        or certificate.get("model_artifacts_read") != []
        or certificate.get("selection_uses_model_outputs") is not False
        or certificate.get("per_root_assay_filtering") is not False
        or certificate.get("redraw_or_replenishment") is not False
    ):
        raise LineageError("model-free assay certificate identity or fixed denominator differs")
    if split == "confirmation" and (
        not _is_sha256(expected_confirmation_exposure_sha256)
        or certificate.get("confirmation_exposure_sha256") != expected_confirmation_exposure_sha256
    ):
        raise LineageError("confirmation assay binds another exposure")
    if split == "confirmation":
        pre_history_frames = certificate.get("pre_history_frame_ids")
        if (
            not isinstance(pre_history_frames, Sequence)
            or isinstance(pre_history_frames, (str, bytes))
            or any(not _is_sha256(value) for value in pre_history_frames)
            or list(pre_history_frames) != sorted(pre_history_frames)
            or len(pre_history_frames) != len(set(pre_history_frames))
            or certificate.get("pre_history_frame_count") != len(pre_history_frames)
            or certificate.get("pre_history_frame_set_sha256")
            != value_sha256(list(pre_history_frames))
        ):
            raise LineageError("confirmation assay frame inventory is malformed")
    metrics = certificate.get("metrics")
    gates = certificate.get("gates")
    if (
        not isinstance(metrics, Mapping)
        or set(metrics) != set(metric_order)
        or not isinstance(gates, Sequence)
        or isinstance(gates, (str, bytes))
        or len(gates) != len(specifications)
    ):
        raise LineageError("model-free assay metric or gate registry differs")
    bootstrap = config["statistics"]["bootstrap"]
    observed_statuses: dict[str, str] = {}
    for raw_gate in gates:
        if not isinstance(raw_gate, Mapping):
            raise LineageError("model-free assay contains a malformed gate")
        gate_id = str(raw_gate.get("gate_id", ""))
        if gate_id not in specifications or gate_id in observed_statuses:
            raise LineageError("model-free assay gate identity differs or repeats")
        point_min, lower_min, strict = specifications[gate_id]
        threshold = raw_gate.get("threshold")
        metric = metrics.get(gate_id)
        if not isinstance(threshold, Mapping) or not isinstance(metric, Mapping):
            raise LineageError("model-free assay gate lacks threshold or metric evidence")
        try:
            estimate = float(raw_gate["estimate"])
            ci_lower = float(raw_gate["ci_lower"])
        except (KeyError, TypeError, ValueError) as error:
            raise LineageError("model-free assay gate has malformed numeric evidence") from error
        if not math.isfinite(estimate) or not math.isfinite(ci_lower):
            raise LineageError("model-free assay gate has non-finite numeric evidence")
        expected_view = (
            "all_registered_cells"
            if gate_id == "exact_replay_match"
            else "consistent_equal"
            if "consistent" in gate_id
            else "conflict_equal"
        )
        expected_pass = estimate >= point_min and (
            ci_lower > lower_min if strict else ci_lower >= lower_min
        )
        expected_status = "PASS" if expected_pass else "FAIL"
        metric_index = metric_order.index(gate_id)
        if (
            raw_gate.get("view") != expected_view
            or threshold.get("point_min") != point_min
            or threshold.get("ci_lower") != lower_min
            or threshold.get("ci_strict") is not strict
            or raw_gate.get("status") != expected_status
            or any(
                raw_gate.get(key) != metric.get(key)
                for key in (
                    "estimate",
                    "ci_lower",
                    "ci_upper",
                    "root_sd",
                    "independent_roots",
                    "factor_cells",
                    "roots_per_factor_cell",
                    "bootstrap_replicates",
                    "bootstrap_seed",
                    "confidence_level",
                )
            )
            or raw_gate.get("independent_roots") != expected_roots
            or raw_gate.get("factor_cells") != 36
            or raw_gate.get("roots_per_factor_cell") != expected_per_cell
            or raw_gate.get("bootstrap_replicates") != int(bootstrap["replicates"])
            or raw_gate.get("bootstrap_seed") != int(bootstrap["seed"]) + metric_index
            or raw_gate.get("confidence_level") != float(bootstrap["confidence_level"])
        ):
            raise LineageError("model-free assay gate evidence was not canonically recomputed")
        observed_statuses[gate_id] = expected_status
    status = certificate.get("status")
    terminal = certificate.get("terminal_state")
    parity_failed = observed_statuses.get("exact_replay_match") == "FAIL"
    any_failed = any(value == "FAIL" for value in observed_statuses.values())
    expected_terminal = "CONTRACT_INVALID" if parity_failed else expected_failure_state
    if status == "PASS":
        if any_failed or terminal is not None:
            raise LineageError("model-free assay PASS contradicts its gate evidence")
    elif status == "FAIL":
        if not any_failed or terminal != expected_terminal:
            raise LineageError("model-free assay FAIL contradicts its gate evidence")
    else:
        raise LineageError("model-free assay status is not PASS/FAIL")
    if require_pass and status != "PASS":
        raise LineageError("model-free assay certificate did not pass")
    _parse_utc(certificate.get("generated_at_utc"), name="model-free assay completion")
    return certificate


def _verify_preflight(
    config: Mapping[str, Any],
    certificate: Mapping[str, Any],
    *,
    v2_implementation_sha256: str,
) -> None:
    root_sha = certificate.get("root_bank_sha256")
    if not _is_sha256(root_sha):
        raise LineageError("preflight certificate root-bank digest is malformed")
    verify_model_free_assay_certificate(
        config,
        certificate,
        split="preflight",
        expected_root_bank_sha256=str(root_sha),
        require_pass=True,
        v2_implementation_sha256=v2_implementation_sha256,
    )


def _verify_dry_run_completion(
    config: Mapping[str, Any],
    completion: Mapping[str, Any],
    *,
    v2_implementation_sha256: str,
) -> None:
    _verify_self_hash(completion, field="dry_run_completion_sha256")
    verification = completion.get("verification")
    if (
        completion.get("receipt_schema") != DRY_RUN_COMPLETION_SCHEMA
        or completion.get("protocol_id") != _protocol_id(config)
        or completion.get("config_sha256") != _scientific_config_sha256(config)
        or completion.get("scientific_implementation_sha256") != v2_implementation_sha256
        or completion.get("status") != "COMPLETE"
        or completion.get("split") != "dry_run"
        or completion.get("formal") is not False
        or completion.get("non_evidentiary") is not True
        or not _is_sha256(completion.get("root_bank_sha256"))
        or not _is_sha256(completion.get("history_bank_sha256"))
        or not _is_sha256(completion.get("replay_rows_sha256"))
        or not isinstance(verification, Mapping)
        or set(verification) != {"data", "logit", "belief", "replay"}
        or any(verification.get(name) != "PASS" for name in verification)
    ):
        raise LineageError("dry-run completion receipt did not close the registered chain")


def create_confirmation_exposure(
    config: Mapping[str, Any],
    *,
    adoption_receipt: str | Path,
    preflight_certificate: Mapping[str, Any] | str | Path,
    dry_run_completion: str | Path,
    destination: str | Path,
    v1_base: str | Path | None = None,
    v2_implementation_sha256: str | None = None,
) -> dict[str, Any]:
    """Seal a new unopened v2 confirmation exposure after model-free preflight."""

    implementation = _scientific_implementation_sha256(v2_implementation_sha256)
    adoption = verify_adoption_receipt(
        config,
        adoption_receipt,
        v1_base=v1_base,
        v2_implementation_sha256=implementation,
    )
    certificate, certificate_file_sha, certificate_value_sha = _artifact_mapping(
        preflight_certificate
    )
    if not _is_sha256(certificate_file_sha):
        raise LineageError("confirmation exposure requires the written preflight certificate")
    _verify_preflight(config, certificate, v2_implementation_sha256=implementation)
    completion_path = Path(dry_run_completion)
    completion = _read_json(completion_path)
    _verify_dry_run_completion(
        config,
        completion,
        v2_implementation_sha256=implementation,
    )
    payload: dict[str, Any] = {
        "receipt_schema": EXPOSURE_SCHEMA,
        "protocol_id": _protocol_id(config),
        "config_sha256": _scientific_config_sha256(config),
        "scientific_implementation_sha256": implementation,
        "reader_adoption_receipt_sha256": adoption["adoption_receipt_sha256"],
        "reader_adoption_file_sha256": file_sha256(adoption_receipt),
        "preflight_certificate_sha256": certificate_value_sha,
        "preflight_certificate_file_sha256": certificate_file_sha,
        "preflight_root_bank_sha256": certificate["root_bank_sha256"],
        "stage1a_identity": dict(certificate["stage1a_identity"]),
        "dry_run_completion_sha256": value_sha256(completion),
        "dry_run_completion_file_sha256": file_sha256(completion_path),
        "dry_run_root_bank_sha256": completion["root_bank_sha256"],
        "sealed_at_utc": utc_now(),
        "confirmation_generated_or_read": False,
        "confirmation_opened_at_utc": None,
        "confirmation_root_bank_sha256": None,
        "confirmation_root_bank_registered_at_utc": None,
    }
    payload["exposure_receipt_sha256"] = value_sha256(payload)
    _atomic_write_json(destination, payload, create_only=True)
    return payload


def verify_confirmation_exposure(
    config: Mapping[str, Any],
    path: str | Path,
    *,
    require_open: bool | None = None,
    v2_implementation_sha256: str | None = None,
) -> dict[str, Any]:
    value = _read_json(path)
    _verify_self_hash(value, field="exposure_receipt_sha256")
    if (
        value.get("receipt_schema") != EXPOSURE_SCHEMA
        or value.get("protocol_id") != _protocol_id(config)
        or value.get("config_sha256") != _scientific_config_sha256(config)
        or value.get("scientific_implementation_sha256")
        != _scientific_implementation_sha256(v2_implementation_sha256)
    ):
        raise LineageError("confirmation exposure scientific identity differs")
    for field in (
        "reader_adoption_receipt_sha256",
        "reader_adoption_file_sha256",
        "preflight_certificate_sha256",
        "preflight_certificate_file_sha256",
        "dry_run_completion_sha256",
        "dry_run_completion_file_sha256",
        "preflight_root_bank_sha256",
        "dry_run_root_bank_sha256",
    ):
        if not _is_sha256(value.get(field)):
            raise LineageError(f"confirmation exposure {field} is malformed")
    sealed_at = _parse_utc(value.get("sealed_at_utc"), name="exposure sealed_at_utc")
    opened = value.get("confirmation_generated_or_read")
    opened_at_value = value.get("confirmation_opened_at_utc")
    root_sha = value.get("confirmation_root_bank_sha256")
    root_registered_at_value = value.get("confirmation_root_bank_registered_at_utc")
    if not isinstance(value.get("stage1a_identity"), Mapping):
        raise LineageError("confirmation exposure lacks its frozen Stage 1A identity")
    if not isinstance(opened, bool):
        raise LineageError("confirmation exposure state is malformed")
    if opened is False and opened_at_value is not None:
        raise LineageError("unopened confirmation exposure has an opening timestamp")
    if opened is False and (root_sha is not None or root_registered_at_value is not None):
        raise LineageError("unopened confirmation exposure already binds a root bank")
    if opened is True:
        opened_at = _parse_utc(opened_at_value, name="exposure confirmation_opened_at_utc")
        if opened_at <= sealed_at:
            raise LineageError("confirmation exposure did not open after sealing")
        if (root_sha is None) != (root_registered_at_value is None):
            raise LineageError("confirmation root-bank registration is only partially recorded")
        if root_sha is not None:
            if not _is_sha256(root_sha):
                raise LineageError("confirmation root-bank digest is malformed")
            registered_at = _parse_utc(
                root_registered_at_value,
                name="confirmation root-bank registration",
            )
            if registered_at <= opened_at:
                raise LineageError("confirmation root bank was not registered after exposure")
    if require_open is not None and opened is not require_open:
        wanted = "opened" if require_open else "unopened"
        raise LineageError(f"confirmation exposure is not {wanted}")
    return value


def open_confirmation_exposure(
    config: Mapping[str, Any],
    path: str | Path,
    *,
    v2_implementation_sha256: str | None = None,
) -> dict[str, Any]:
    """Atomically consume the new v2 one-shot confirmation exposure."""

    destination = Path(path)
    lock_path = destination.with_suffix(destination.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            value = verify_confirmation_exposure(
                config,
                destination,
                require_open=False,
                v2_implementation_sha256=v2_implementation_sha256,
            )
            opened = dict(value)
            opened["confirmation_generated_or_read"] = True
            opened["confirmation_opened_at_utc"] = utc_now()
            opened.pop("exposure_receipt_sha256", None)
            opened["exposure_receipt_sha256"] = value_sha256(opened)
            _atomic_write_json(destination, opened, create_only=False)
            return verify_confirmation_exposure(
                config,
                destination,
                require_open=True,
                v2_implementation_sha256=v2_implementation_sha256,
            )
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def register_confirmation_root_bank(
    config: Mapping[str, Any],
    path: str | Path,
    *,
    root_bank_sha256: str,
    v2_implementation_sha256: str | None = None,
) -> dict[str, Any]:
    """Atomically bind one and only one confirmation root bank to an exposure."""

    if not _is_sha256(root_bank_sha256):
        raise LineageError("confirmation root-bank digest is malformed")
    destination = Path(path)
    lock_path = destination.with_suffix(destination.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            value = verify_confirmation_exposure(
                config,
                destination,
                require_open=True,
                v2_implementation_sha256=v2_implementation_sha256,
            )
            registered = value.get("confirmation_root_bank_sha256")
            if registered is not None:
                if registered != root_bank_sha256:
                    raise LineageError(
                        "confirmation exposure is already bound to another root bank"
                    )
                return value
            updated = dict(value)
            updated["confirmation_root_bank_sha256"] = root_bank_sha256
            updated["confirmation_root_bank_registered_at_utc"] = utc_now()
            updated.pop("exposure_receipt_sha256", None)
            updated["exposure_receipt_sha256"] = value_sha256(updated)
            _atomic_write_json(destination, updated, create_only=False)
            return verify_confirmation_exposure(
                config,
                destination,
                require_open=True,
                v2_implementation_sha256=v2_implementation_sha256,
            )
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


__all__ = [
    "ADOPTION_SCHEMA",
    "DRY_RUN_COMPLETION_SCHEMA",
    "EXPOSURE_SCHEMA",
    "LineageError",
    "adopt_v1_reader",
    "canonical_json_bytes",
    "create_confirmation_exposure",
    "file_sha256",
    "open_confirmation_exposure",
    "register_confirmation_root_bank",
    "resolve_adapted_checkpoint_grid",
    "utc_now",
    "value_sha256",
    "verify_adoption_receipt",
    "verify_confirmation_exposure",
    "verify_model_free_assay_certificate",
    "verify_v1_core_report",
]
