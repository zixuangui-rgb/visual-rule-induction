from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

from .common import (
    ContractError,
    canonical_json,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_text,
    unique_by,
    write_json,
    write_jsonl,
)
from .config import load_config, scientific_contract_sha256
from .data import (
    audit_request_rows,
    canonical_training_sha256,
    expected_answer_for_request,
)
from .domain import parse_doors


def response_meta_path(path: str | Path) -> Path:
    return Path(path).with_suffix(".meta.json")


def extract_answer(raw_text: str, *, thinking: bool) -> str:
    raw = raw_text.strip()
    if thinking and "</think>" in raw:
        return raw.rsplit("</think>", 1)[1].strip()
    return raw


def _validate_coverage(
    requests: Sequence[Mapping[str, Any]], responses: Sequence[Mapping[str, Any]]
) -> tuple[dict[str, Mapping[str, Any]], dict[str, Mapping[str, Any]]]:
    unique_by(requests, "request_id", label="request")
    unique_by(responses, "request_id", label="response")
    request_map = {str(row["request_id"]): row for row in requests}
    response_map = {str(row["request_id"]): row for row in responses}
    if set(request_map) != set(response_map):
        missing = sorted(set(request_map) - set(response_map))
        extra = sorted(set(response_map) - set(request_map))
        raise ContractError(
            f"response coverage differs; missing={missing[:3]}, extra={extra[:3]}"
        )
    return request_map, response_map


def _audit_response_rows(
    responses: Sequence[Mapping[str, Any]], *, allow_mock: bool, max_new_tokens: int
) -> bool:
    required = {
        "schema_version",
        "request_id",
        "messages_sha256",
        "request_seed",
        "raw_text",
        "answer_text",
        "runtime_error",
        "truncated",
        "input_tokens",
        "output_tokens",
        "mock",
    }
    mock_values: set[bool] = set()
    for row in responses:
        if not required <= set(row):
            raise ContractError("response row is missing required contract fields")
        if row.get("schema_version") != 1:
            raise ContractError("response row has an unsupported schema version")
        if not isinstance(row.get("mock"), bool):
            raise ContractError("response row mock flag must be explicit boolean")
        if not isinstance(row.get("truncated"), bool):
            raise ContractError("response row truncated flag must be explicit boolean")
        if row.get("runtime_error") not in (None, ""):
            raise ContractError("infrastructure response must be completed before scoring")
        for field in ("input_tokens", "output_tokens"):
            value = row.get(field)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ContractError(f"response row {field} must be a non-negative integer")
        if int(row["output_tokens"]) >= int(max_new_tokens) and row["truncated"] is not True:
            raise ContractError("a response at the generation cap must be marked truncated")
        mock_values.add(bool(row["mock"]))
    if len(mock_values) != 1:
        raise ContractError("one response artifact cannot mix mock and real rows")
    is_mock = next(iter(mock_values), False)
    if is_mock and not allow_mock:
        raise ContractError("formal scoring refuses mock response rows")
    return is_mock


def _score_one(request: Mapping[str, Any], response: Mapping[str, Any]) -> dict[str, Any]:
    if response.get("runtime_error") not in (None, ""):
        raise ContractError(
            f"infrastructure response must be resumed before scoring: {request['request_id']}"
        )
    if response.get("messages_sha256") != request.get("messages_sha256"):
        raise ContractError("response messages_sha256 differs from request")
    if int(response.get("request_seed")) != int(request.get("request_seed")):
        raise ContractError("response request_seed differs from request")
    raw_text = response.get("raw_text")
    answer_text = response.get("answer_text")
    if not isinstance(raw_text, str) or not isinstance(answer_text, str):
        raise ContractError("response raw_text and answer_text must be strings")
    expected_extracted = extract_answer(raw_text, thinking=True)
    if expected_extracted != answer_text.strip():
        raise ContractError("answer_text is not the registered extraction of raw_text")
    target_text = expected_answer_for_request(request)
    parsed = None
    parse_valid = True
    try:
        parsed = parse_doors(answer_text)
    except ContractError:
        parse_valid = False
    truncated = bool(response.get("truncated", False))
    exact = bool(parse_valid and not truncated and parsed == parse_doors(target_text))
    return {
        "request_id": request["request_id"],
        "semantic_id": request["semantic_id"],
        "request_seed": int(request["request_seed"]),
        "edge_id": request.get("edge_id"),
        "edge_kind": request.get("edge_kind"),
        "state": request["state"],
        "action": request["action"],
        "supplied_rule": request["supplied_rule"],
        "target_text": target_text,
        "answer_text": answer_text,
        "parsed": parsed,
        "parse_valid": parse_valid,
        "truncated": truncated,
        "exact": exact,
    }


def _rate(values: Sequence[bool]) -> float:
    return sum(bool(value) for value in values) / len(values) if values else 0.0


def score_rows(
    requests: Sequence[Mapping[str, Any]], responses: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    request_map, response_map = _validate_coverage(requests, responses)
    records = [
        _score_one(request_map[request_id], response_map[request_id])
        for request_id in sorted(request_map)
    ]
    parsed_records = [row for row in records if row["parse_valid"]]
    cell_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        cell_groups[str(record["semantic_id"])].append(record)
    cell_records: list[dict[str, Any]] = []
    for semantic_id, group in sorted(cell_groups.items()):
        state_values = {canonical_json(row["state"]) for row in group}
        rule_values = {canonical_json(row["supplied_rule"]) for row in group}
        if len(state_values) != 1 or len(rule_values) != 1:
            raise ContractError("one semantic cell contains inconsistent state or rule")
        exact_count = sum(bool(row["exact"]) for row in group)
        cell_records.append(
            {
                "semantic_id": semantic_id,
                "state": group[0]["state"],
                "action": group[0]["action"],
                "supplied_rule": group[0]["supplied_rule"],
                "decode_count": len(group),
                "exact_count": exact_count,
                "decode_exact_rate": exact_count / len(group),
                "all_decode_exact": exact_count == len(group),
                "failed_decode_seeds": sorted(
                    int(row["request_seed"]) for row in group if not row["exact"]
                ),
            }
        )
    edge_groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record["edge_id"] is not None:
            edge_groups[(str(record["edge_id"]), int(record["request_seed"]))].append(record)
    edge_records: list[dict[str, Any]] = []
    for (edge_id, seed), pair in sorted(edge_groups.items()):
        if len(pair) != 2:
            raise ContractError(f"edge {edge_id}/{seed} must have exactly two endpoints")
        kind_values = {str(row["edge_kind"]) for row in pair}
        if len(kind_values) != 1:
            raise ContractError(f"edge {edge_id}/{seed} has inconsistent kind")
        parsed_values = [row["parsed"] for row in pair if row["parse_valid"]]
        changed = len(parsed_values) == 2 and parsed_values[0] != parsed_values[1]
        edge_records.append(
            {
                "edge_id": edge_id,
                "edge_kind": next(iter(kind_values)),
                "request_seed": seed,
                "causal_exact": bool(all(row["exact"] for row in pair) and changed),
            }
        )
    metrics: dict[str, Any] = {
        "request_count": len(records),
        "semantic_cell_count": len({row["semantic_id"] for row in records}),
        "strict_cell_exact": mean(row["decode_exact_rate"] for row in cell_records),
        "strict_cell_all_decode_exact": _rate(
            [row["all_decode_exact"] for row in cell_records]
        ),
        "parse_rate": _rate([row["parse_valid"] for row in records]),
        "truncation_rate": _rate([row["truncated"] for row in records]),
        "exact_given_parsed": (
            _rate([row["exact"] for row in parsed_records]) if parsed_records else 0.0
        ),
        "unique_edge_macro_causal_rule_use_exact": (
            _rate([row["causal_exact"] for row in edge_records])
            if edge_records
            else None
        ),
        "mapping_edge_exact": (
            _rate(
                [row["causal_exact"] for row in edge_records if row["edge_kind"] == "mapping"]
            )
            if any(row["edge_kind"] == "mapping" for row in edge_records)
            else None
        ),
        "response_edge_exact": (
            _rate(
                [row["causal_exact"] for row in edge_records if row["edge_kind"] == "response"]
            )
            if any(row["edge_kind"] == "response" for row in edge_records)
            else None
        ),
        "edge_observation_count": len(edge_records),
        "unique_edge_count": len({row["edge_id"] for row in edge_records}),
        "records": records,
        "edge_records": edge_records,
        "cell_records": cell_records,
    }
    return metrics


def _audit_meta(
    response_path: str | Path,
    *,
    requests_path: str | Path,
    expected_rows: int,
    config: Mapping[str, Any],
    expect_adapter: bool | None = None,
    adapter_expectation: Mapping[str, Any] | None = None,
    allow_mock: bool = False,
) -> dict[str, Any]:
    meta_path = response_meta_path(response_path)
    if not meta_path.is_file():
        raise ContractError(f"missing response metadata: {meta_path}")
    meta = read_json(meta_path)
    if not isinstance(meta, dict):
        raise ContractError("response metadata must be one object")
    model = config["model"]
    if (
        meta.get("protocol_id") != config["protocol_id"]
        or meta.get("scientific_contract_sha256") != scientific_contract_sha256()
        or meta.get("model_id") != model["model_id"]
        or meta.get("revision") != model["revision"]
        or meta.get("precision") != model["precision"]
        or meta.get("quantization") != model["quantization"]
        or meta.get("generation_profile") != config["generation"]
        or not isinstance(meta.get("backend_id"), str)
        or not meta.get("backend_id")
        or int(meta.get("rows", -1)) != expected_rows
        or meta.get("request_seed_applied") is not True
        or int(meta.get("runtime_errors", -1)) != 0
    ):
        raise ContractError("response metadata differs from the registered condition")
    if meta.get("request_file_sha256") != sha256_file(requests_path):
        raise ContractError("response metadata is bound to a different request file")
    if meta.get("response_file_sha256") != sha256_file(response_path):
        raise ContractError("response metadata does not match the response artifact")
    if not isinstance(meta.get("mock"), bool):
        raise ContractError("response metadata mock flag must be explicit boolean")
    if meta.get("mock") is not False and not allow_mock:
        raise ContractError("formal scoring refuses mock response artifacts")
    if expect_adapter is True and not meta.get("adapter_path"):
        raise ContractError("LoRA response metadata does not identify an adapter")
    if expect_adapter is True and not isinstance(meta.get("adapter_artifact_sha256"), str):
        raise ContractError("LoRA response metadata lacks an adapter artifact digest")
    if expect_adapter is False and meta.get("adapter_path") is not None:
        raise ContractError("frozen response metadata unexpectedly identifies an adapter")
    if expect_adapter is False and meta.get("adapter_artifact_sha256") is not None:
        raise ContractError("frozen response metadata unexpectedly identifies adapter weights")
    if expect_adapter is False and meta.get("adapter_training") is not None:
        raise ContractError("frozen response metadata unexpectedly contains adapter training")
    if adapter_expectation is not None:
        training = meta.get("adapter_training")
        if not isinstance(training, Mapping):
            raise ContractError("LoRA response metadata lacks adapter training identity")
        if not isinstance(training.get("resolved_target_modules"), list) or not training[
            "resolved_target_modules"
        ]:
            raise ContractError("LoRA response metadata lacks resolved target modules")
        for field, expected in adapter_expectation.items():
            if training.get(field) != expected:
                raise ContractError(f"evaluated adapter differs at {field}")
    return meta


def score_files(
    requests_path: str | Path,
    responses_path: str | Path,
    output_path: str | Path | None = None,
    *,
    config_path: str | Path | None = None,
    require_meta: bool = True,
    expect_adapter: bool | None = None,
    adapter_expectation: Mapping[str, Any] | None = None,
    allow_mock: bool = False,
) -> dict[str, Any]:
    requests = read_jsonl(requests_path)
    responses = read_jsonl(responses_path)
    config = load_config(config_path)
    panels = {str(row.get("panel")) for row in requests}
    if len(panels) != 1:
        raise ContractError("one scored request file must contain exactly one panel")
    audit_request_rows(requests, panel=next(iter(panels)), config=config)
    rows_are_mock = _audit_response_rows(
        responses,
        allow_mock=allow_mock,
        max_new_tokens=int(config["generation"]["max_new_tokens"]),
    )
    if require_meta:
        meta = _audit_meta(
            responses_path,
            requests_path=requests_path,
            expected_rows=len(requests),
            config=config,
            expect_adapter=expect_adapter,
            adapter_expectation=adapter_expectation,
            allow_mock=allow_mock,
        )
        if bool(meta["mock"]) != rows_are_mock:
            raise ContractError("response metadata and row mock flags disagree")
    result = score_rows(requests, responses)
    if output_path is not None:
        write_json(output_path, result)
    return result


def select_checkpoint(
    requests_path: str | Path,
    epoch_response_paths: Mapping[int, str | Path],
    output_path: str | Path | None,
    *,
    config_path: str | Path | None = None,
    require_meta: bool = True,
    allow_mock: bool = False,
) -> dict[str, Any]:
    config = load_config(config_path)
    expected_epochs = [int(value) for value in config["training"]["tuning"]["candidate_epochs"]]
    if sorted(epoch_response_paths) != sorted(expected_epochs):
        raise ContractError("checkpoint response epochs differ from registered candidates")
    candidates: list[dict[str, Any]] = []
    target_module_lists: list[list[str]] = []
    backend_ids: list[str] = []
    adapter_digests: dict[int, str] = {}
    for epoch in expected_epochs:
        metrics = score_files(
            requests_path,
            epoch_response_paths[epoch],
            config_path=config_path,
            require_meta=require_meta,
            expect_adapter=True,
            adapter_expectation={
                "mode": "tuning",
                "training_seed": int(config["training"]["tuning"]["seed"]),
                "trained_epochs": epoch,
                "evaluated_epoch": epoch,
                "unique_semantic_cells": 12,
                "training_file_sha256": canonical_training_sha256(
                    mode="tuning", config=config
                ),
            },
            allow_mock=allow_mock,
        )
        response_meta = read_json(response_meta_path(epoch_response_paths[epoch]))
        backend_ids.append(str(response_meta["backend_id"]))
        adapter_digests[epoch] = str(response_meta["adapter_artifact_sha256"])
        target_module_lists.append(
            list(response_meta["adapter_training"]["resolved_target_modules"])
        )
        candidates.append(
            {
                "epoch": epoch,
                "strict_cell_exact": metrics["strict_cell_exact"],
                "exact_given_parsed": metrics["exact_given_parsed"],
                "parse_rate": metrics["parse_rate"],
                "truncation_rate": metrics["truncation_rate"],
            }
        )
    ranked = sorted(
        candidates,
        key=lambda row: (
            -float(row["strict_cell_exact"]),
            -float(row["exact_given_parsed"]),
            -float(row["parse_rate"]),
            int(row["epoch"]),
        ),
    )
    if any(modules != target_module_lists[0] for modules in target_module_lists[1:]):
        raise ContractError("tuning candidates use different LoRA target modules")
    if len(set(backend_ids)) != 1:
        raise ContractError("tuning candidates use different inference backends")
    if len(set(adapter_digests.values())) != len(expected_epochs):
        raise ContractError("tuning epochs resolve to duplicate adapter weights")
    result = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "scientific_contract_sha256": scientific_contract_sha256(),
        "selection_source": "development_holdout_only",
        "selection_order": config["training"]["tuning"]["selection_metric_order"],
        "selected_epoch": int(ranked[0]["epoch"]),
        "candidates": candidates,
        "confirmation_consulted": False,
        "performance_gate": None,
        "mock": bool(allow_mock),
        "resolved_target_modules": target_module_lists[0],
        "backend_id": backend_ids[0],
        "candidate_adapter_sha256": {
            str(epoch): adapter_digests[epoch] for epoch in expected_epochs
        },
        "development_requests_sha256": sha256_file(requests_path),
        "candidate_response_sha256": {
            str(epoch): sha256_file(epoch_response_paths[epoch]) for epoch in expected_epochs
        },
    }
    if output_path is not None:
        write_json(output_path, result)
    return result


def _public_metrics(score: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in score.items()
        if key not in {"records", "edge_records", "cell_records"}
    }


def _discordance(
    base_records: Sequence[Mapping[str, Any]], lora_records: Sequence[Mapping[str, Any]]
) -> dict[str, int]:
    base = {str(row["request_id"]): bool(row["exact"]) for row in base_records}
    lora = {str(row["request_id"]): bool(row["exact"]) for row in lora_records}
    if set(base) != set(lora):
        raise ContractError("base and LoRA scored request identities differ")
    counts: Counter[str] = Counter()
    for request_id in base:
        key = f"base_{'correct' if base[request_id] else 'wrong'}__lora_{'correct' if lora[request_id] else 'wrong'}"
        counts[key] += 1
    return dict(sorted(counts.items()))


def _load_selection(
    selection_path: str | Path,
    config: Mapping[str, Any],
    *,
    allow_mock: bool,
) -> dict[str, Any]:
    selection = read_json(selection_path)
    if not isinstance(selection, dict):
        raise ContractError("checkpoint selection must be one object")
    candidates = [int(value) for value in config["training"]["tuning"]["candidate_epochs"]]
    candidate_rows = selection.get("candidates")
    if (
        selection.get("protocol_id") != config["protocol_id"]
        or selection.get("scientific_contract_sha256") != scientific_contract_sha256()
        or selection.get("selection_source") != "development_holdout_only"
        or selection.get("selection_order")
        != config["training"]["tuning"]["selection_metric_order"]
        or selection.get("confirmation_consulted") is not False
        or selection.get("performance_gate") is not None
        or (selection.get("mock") is not False and not allow_mock)
        or not isinstance(selection.get("resolved_target_modules"), list)
        or not selection.get("resolved_target_modules")
        or not isinstance(selection.get("backend_id"), str)
        or not selection.get("backend_id")
        or not isinstance(selection.get("candidate_adapter_sha256"), dict)
        or sorted(selection.get("candidate_adapter_sha256", {}))
        != [str(epoch) for epoch in candidates]
        or not isinstance(candidate_rows, list)
        or sorted(int(row.get("epoch", -1)) for row in candidate_rows) != candidates
    ):
        raise ContractError("checkpoint selection differs from the registered dev-only policy")
    selected_epoch = int(selection.get("selected_epoch", -1))
    if selected_epoch not in candidates:
        raise ContractError("checkpoint selection chose an unregistered epoch")
    candidate_digests = list(selection["candidate_adapter_sha256"].values())
    if (
        any(not isinstance(value, str) or not value for value in candidate_digests)
        or len(set(candidate_digests)) != len(candidates)
    ):
        raise ContractError("selection does not identify three distinct tuning adapters")
    normalized: list[dict[str, Any]] = []
    try:
        for row in candidate_rows:
            item = {
                "epoch": int(row["epoch"]),
                "strict_cell_exact": float(row["strict_cell_exact"]),
                "exact_given_parsed": float(row["exact_given_parsed"]),
                "parse_rate": float(row["parse_rate"]),
                "truncation_rate": float(row["truncation_rate"]),
            }
            if any(
                not 0.0 <= item[field] <= 1.0
                for field in (
                    "strict_cell_exact",
                    "exact_given_parsed",
                    "parse_rate",
                    "truncation_rate",
                )
            ):
                raise ValueError
            normalized.append(item)
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError("checkpoint selection contains invalid candidate metrics") from exc
    ranked = sorted(
        normalized,
        key=lambda row: (
            -row["strict_cell_exact"],
            -row["exact_given_parsed"],
            -row["parse_rate"],
            row["epoch"],
        ),
    )
    if selected_epoch != int(ranked[0]["epoch"]):
        raise ContractError("selected epoch does not follow the registered dev ranking")
    return selection


def compare_confirmation(
    development_requests_path: str | Path,
    tuning_response_paths: Mapping[int, str | Path],
    requests_path: str | Path,
    base_responses_path: str | Path,
    lora_response_paths: Mapping[int, str | Path],
    seen_requests_path: str | Path,
    base_seen_responses_path: str | Path,
    lora_seen_response_paths: Mapping[int, str | Path],
    selection_path: str | Path,
    output_dir: str | Path,
    *,
    config_path: str | Path | None = None,
    require_meta: bool = True,
    allow_mock: bool = False,
) -> dict[str, Any]:
    config = load_config(config_path)
    registered_seeds = [int(value) for value in config["training"]["final_seeds"]]
    if (
        sorted(lora_response_paths) != sorted(registered_seeds)
        or sorted(lora_seen_response_paths) != sorted(registered_seeds)
    ):
        raise ContractError("LoRA response files do not cover the three registered training seeds")
    selection = _load_selection(selection_path, config, allow_mock=allow_mock)
    recomputed_selection = select_checkpoint(
        development_requests_path,
        tuning_response_paths,
        None,
        config_path=config_path,
        require_meta=require_meta,
        allow_mock=allow_mock,
    )
    if selection != recomputed_selection:
        raise ContractError("selection artifact does not match the supplied dev responses")
    selected_epoch = int(selection["selected_epoch"])
    base_score = score_files(
        requests_path,
        base_responses_path,
        config_path=config_path,
        require_meta=require_meta,
        expect_adapter=False,
        allow_mock=allow_mock,
    )
    base_seen_score = score_files(
        seen_requests_path,
        base_seen_responses_path,
        config_path=config_path,
        require_meta=require_meta,
        expect_adapter=False,
        allow_mock=allow_mock,
    )
    base_meta = read_json(response_meta_path(base_responses_path))
    base_seen_meta = read_json(response_meta_path(base_seen_responses_path))
    if (
        base_meta.get("backend_id") != base_seen_meta.get("backend_id")
        or base_meta.get("backend_id") != selection.get("backend_id")
    ):
        raise ContractError("development and final conditions use different inference backends")
    lora_scores: dict[int, dict[str, Any]] = {}
    lora_seen_scores: dict[int, dict[str, Any]] = {}
    for seed in registered_seeds:
        expectation = {
            "mode": "final",
            "training_seed": seed,
            "trained_epochs": selected_epoch,
            "evaluated_epoch": selected_epoch,
            "unique_semantic_cells": 16,
            "training_file_sha256": canonical_training_sha256(
                mode="final", config=config
            ),
            "resolved_target_modules": selection["resolved_target_modules"],
        }
        lora_scores[seed] = score_files(
            requests_path,
            lora_response_paths[seed],
            config_path=config_path,
            require_meta=require_meta,
            expect_adapter=True,
            adapter_expectation=expectation,
            allow_mock=allow_mock,
        )
        lora_seen_scores[seed] = score_files(
            seen_requests_path,
            lora_seen_response_paths[seed],
            config_path=config_path,
            require_meta=require_meta,
            expect_adapter=True,
            adapter_expectation=expectation,
            allow_mock=allow_mock,
        )
        confirmation_meta = read_json(response_meta_path(lora_response_paths[seed]))
        seen_meta = read_json(response_meta_path(lora_seen_response_paths[seed]))
        if (
            confirmation_meta.get("backend_id") != base_meta.get("backend_id")
            or seen_meta.get("backend_id") != base_meta.get("backend_id")
            or confirmation_meta.get("adapter_path") != seen_meta.get("adapter_path")
            or confirmation_meta.get("adapter_training") != seen_meta.get("adapter_training")
            or confirmation_meta.get("adapter_training_meta_sha256")
            != seen_meta.get("adapter_training_meta_sha256")
            or confirmation_meta.get("adapter_artifact_sha256")
            != seen_meta.get("adapter_artifact_sha256")
        ):
            raise ContractError(
                "model conditions use different backends or confirmation/seen adapters"
            )
    adapter_digests = [
        str(
            read_json(response_meta_path(lora_response_paths[seed]))[
                "adapter_artifact_sha256"
            ]
        )
        for seed in registered_seeds
    ]
    if len(set(adapter_digests)) != len(adapter_digests):
        raise ContractError("final training seeds resolve to duplicate adapter weights")
    metric = str(config["evaluation"]["primary_metric"])
    base_primary = float(base_score[metric])
    lora_primaries = [float(lora_scores[seed][metric]) for seed in registered_seeds]
    report = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "scientific_contract_sha256": scientific_contract_sha256(),
        "primary_metric": metric,
        "primary_contrast": config["evaluation"]["primary_contrast"],
        "selected_epoch": selected_epoch,
        "selection_file_sha256": sha256_file(selection_path),
        "frozen_base": _public_metrics(base_score),
        "lora_by_training_seed": {
            str(seed): _public_metrics(lora_scores[seed]) for seed in registered_seeds
        },
        "mean_lora_primary": mean(lora_primaries),
        "lora_primary_range": [min(lora_primaries), max(lora_primaries)],
        "mean_lora_minus_frozen": mean(lora_primaries) - base_primary,
        "discordance_by_training_seed": {
            str(seed): _discordance(base_score["records"], lora_scores[seed]["records"])
            for seed in registered_seeds
        },
        "seen_diagnostic": {
            "frozen_base": _public_metrics(base_seen_score),
            "lora_by_training_seed": {
                str(seed): _public_metrics(lora_seen_scores[seed])
                for seed in registered_seeds
            },
        },
        "confidence_interval": None,
        "performance_gate": None,
        "claim_boundary": "fixed four-rule symbolic SwitchDoor direction-B finite panel only",
        "mock": bool(allow_mock),
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "report.json", report)
    write_jsonl(output / "base_scored_records.jsonl", base_score["records"])
    write_jsonl(output / "base_scored_cells.jsonl", base_score["cell_records"])
    write_jsonl(output / "base_seen_scored_records.jsonl", base_seen_score["records"])
    write_jsonl(output / "base_seen_scored_cells.jsonl", base_seen_score["cell_records"])
    for seed in registered_seeds:
        write_jsonl(output / f"lora_{seed}_scored_records.jsonl", lora_scores[seed]["records"])
        write_jsonl(
            output / f"lora_{seed}_scored_cells.jsonl", lora_scores[seed]["cell_records"]
        )
        write_jsonl(
            output / f"lora_{seed}_seen_scored_records.jsonl",
            lora_seen_scores[seed]["records"],
        )
        write_jsonl(
            output / f"lora_{seed}_seen_scored_cells.jsonl",
            lora_seen_scores[seed]["cell_records"],
        )
    (output / "REPORT.zh.md").write_text(_render_report(report), encoding="utf-8")
    return report


def _fmt(value: Any) -> str:
    return "—" if value is None else f"{float(value):.4f}"


def _render_report(report: Mapping[str, Any]) -> str:
    lines = [
        "# SwitchDoor 方向 B LoRA 实验报告",
        "",
        "## 主结果",
        "",
        f"- 主指标：`{report['primary_metric']}`",
        f"- frozen base：{_fmt(report['frozen_base'][report['primary_metric']])}",
        f"- 三个 LoRA seed 均值：{_fmt(report['mean_lora_primary'])}",
        f"- LoRA − frozen：{_fmt(report['mean_lora_minus_frozen'])}",
        f"- LoRA seed 范围：{_fmt(report['lora_primary_range'][0])}–{_fmt(report['lora_primary_range'][1])}",
        f"- 由 development holdout 选择的 epoch：{report['selected_epoch']}",
        "",
        "本实验穷举固定的16个 confirmation cells，不报告把 decode/training seed 当作新题型的置信区间。",
        "",
        "## 条件明细",
        "",
        "| condition | edge exact | cell exact | cells all-decode exact | mapping | response | parse | trunc | exact given parsed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    base = report["frozen_base"]
    lines.append(
        "| frozen_base | "
        + " | ".join(
            _fmt(base[key])
            for key in (
                "unique_edge_macro_causal_rule_use_exact",
                "strict_cell_exact",
                "strict_cell_all_decode_exact",
                "mapping_edge_exact",
                "response_edge_exact",
                "parse_rate",
                "truncation_rate",
                "exact_given_parsed",
            )
        )
        + " |"
    )
    for seed, values in report["lora_by_training_seed"].items():
        lines.append(
            f"| lora_{seed} | "
            + " | ".join(
                _fmt(values[key])
                for key in (
                    "unique_edge_macro_causal_rule_use_exact",
                    "strict_cell_exact",
                    "strict_cell_all_decode_exact",
                    "mapping_edge_exact",
                    "response_edge_exact",
                    "parse_rate",
                    "truncation_rate",
                    "exact_given_parsed",
                )
            )
            + " |"
        )
    seen = report["seen_diagnostic"]
    lines.extend(
        [
            "",
            "## Seen-state 诊断",
            "",
            "该项只用于区分训练状态记忆与 confirmation 状态组合泛化，不参与主结论或选择。",
            "",
            "| condition | strict cell exact | parse | trunc |",
            "|---|---:|---:|---:|",
            "| frozen_base | "
            + " | ".join(
                _fmt(seen["frozen_base"][key])
                for key in ("strict_cell_exact", "parse_rate", "truncation_rate")
            )
            + " |",
        ]
    )
    for seed, values in seen["lora_by_training_seed"].items():
        lines.append(
            f"| lora_{seed} | "
            + " | ".join(
                _fmt(values[key])
                for key in ("strict_cell_exact", "parse_rate", "truncation_rate")
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "结果只回答固定四规则、显式 DSL、一步 INTERACT 的规则条件下一状态预测。",
            "它不证明未知规则发现、视觉或 JEPA 能力、长程规划、EM 或 ARC-AGI-3 能力。",
            "",
            "逐请求结果、训练 metadata、checkpoint selection 和原始 responses 应与本报告一并保留。",
            "",
        ]
    )
    return "\n".join(lines)


def mock_responses(
    requests_path: str | Path,
    output_path: str | Path,
    *,
    mode: str,
    condition_id: str,
    adapter_path: str | None,
    adapter_mode: str | None = None,
    training_seed: int | None = None,
    adapter_epoch: int | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    requests = read_jsonl(requests_path)
    panels = {str(row.get("panel")) for row in requests}
    if len(panels) != 1:
        raise ContractError("one mock response file must contain exactly one panel")
    audit_request_rows(requests, panel=next(iter(panels)), config=config)
    adapter_training = None
    adapter_training_hash = None
    if adapter_path is None:
        if adapter_mode is not None or training_seed is not None or adapter_epoch is not None:
            raise ContractError("frozen mock must not declare adapter training identity")
    else:
        if adapter_mode not in {"tuning", "final"} or training_seed is None or adapter_epoch is None:
            raise ContractError("adapter mock requires mode, training seed, and epoch")
        adapter_training = {
            "mode": adapter_mode,
            "training_seed": int(training_seed),
            "trained_epochs": int(adapter_epoch),
            "evaluated_epoch": int(adapter_epoch),
            "unique_semantic_cells": 12 if adapter_mode == "tuning" else 16,
            "resolved_target_modules": ["mock.language.linear"],
            "training_file_sha256": canonical_training_sha256(
                mode=adapter_mode, config=config
            ),
        }
        adapter_training_hash = sha256_text(canonical_json(adapter_training))
    rows: list[dict[str, Any]] = []
    for request in requests:
        if mode == "perfect":
            answer = expected_answer_for_request(request)
        elif mode == "constant":
            answer = '{"blue":"closed","red":"closed"}'
        elif mode == "invalid":
            answer = "not json"
        else:
            raise ContractError(f"unknown mock mode: {mode}")
        rows.append(
            {
                "schema_version": 1,
                "request_id": request["request_id"],
                "messages_sha256": request["messages_sha256"],
                "request_seed": request["request_seed"],
                "raw_text": answer,
                "answer_text": answer,
                "runtime_error": None,
                "truncated": False,
                "input_tokens": 0,
                "output_tokens": 0,
                "mock": True,
            }
        )
    write_jsonl(output_path, rows)
    write_json(
        response_meta_path(output_path),
        {
            "schema_version": 1,
            "protocol_id": config["protocol_id"],
            "scientific_contract_sha256": scientific_contract_sha256(),
            "condition_id": condition_id,
            "backend_id": "mock-backend",
            "model_id": config["model"]["model_id"],
            "revision": config["model"]["revision"],
            "precision": config["model"]["precision"],
            "quantization": config["model"]["quantization"],
            "adapter_path": adapter_path,
            "adapter_training": adapter_training,
            "adapter_training_meta_sha256": adapter_training_hash,
            "adapter_artifact_sha256": (
                None if adapter_path is None else sha256_text(adapter_path)
            ),
            "generation_profile": config["generation"],
            "request_seed_applied": True,
            "request_file_sha256": sha256_file(requests_path),
            "response_file_sha256": sha256_file(output_path),
            "rows": len(rows),
            "runtime_errors": 0,
            "mock": True,
        },
    )
    return {"rows": len(rows), "mode": mode, "output": str(output_path)}
