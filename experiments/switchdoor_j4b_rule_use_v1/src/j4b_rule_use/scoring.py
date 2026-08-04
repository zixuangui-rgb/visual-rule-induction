from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import random
from statistics import mean
from typing import Any, Mapping, Sequence

from .common import (
    ContractError,
    canonical_json,
    package_root,
    read_json,
    read_jsonl,
    refuse_existing,
    sha256_file,
    unique_by,
    write_json,
    write_jsonl,
)
from .config import EXPECTED_CONDITIONS, EXPECTED_PROBES, load_config
from .dsl import parse_doors, serialize_doors
from .inference import extract_answer, response_meta_path
from .panel import audit_panel_files


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ContractError("cannot calculate a quantile of an empty sample")
    location = (len(ordered) - 1) * probability
    lower = int(location)
    upper = min(lower + 1, len(ordered) - 1)
    weight = location - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _cluster_interval(
    values: Mapping[str, float],
    *,
    resamples: int,
    confidence: float,
    seed: int,
) -> dict[str, Any]:
    roots = sorted(values)
    if not roots:
        raise ContractError("root-cluster bootstrap has no roots")
    rng = random.Random(seed)
    draws = [mean(values[rng.choice(roots)] for _ in roots) for _ in range(resamples)]
    alpha = (1.0 - confidence) / 2.0
    return {
        "estimate": mean(values.values()),
        "lower": _quantile(draws, alpha),
        "upper": _quantile(draws, 1.0 - alpha),
        "confidence_level": confidence,
        "resamples": resamples,
        "independent_roots": len(roots),
    }


def _response_text(row: Mapping[str, Any], *, thinking: bool) -> str:
    answer = row.get("answer_text")
    raw = row.get("raw_text")
    if not isinstance(raw, str) or not isinstance(answer, str):
        raise ContractError("response must contain string raw_text and answer_text")
    expected = extract_answer(raw, thinking=thinking)
    if answer != expected:
        raise ContractError("answer_text is not the registered extraction of raw_text")
    return answer


def _validate_run(
    *,
    public_path: Path,
    response_path: Path,
    response_meta: Path,
    config: Mapping[str, Any],
    allow_mock: bool,
) -> tuple[list[dict[str, Any]], Mapping[str, Any]]:
    public = unique_by(read_jsonl(public_path), "request_id", label="public request")
    responses = unique_by(read_jsonl(response_path), "request_id", label="response")
    if set(public) != set(responses):
        raise ContractError("responses do not exactly cover the fixed request denominator")
    meta = read_json(response_meta)
    if not isinstance(meta, Mapping):
        raise ContractError("response metadata must be one JSON object")
    model = config["model"]
    if (
        meta.get("schema_version") != 1
        or meta.get("protocol_id") != config["protocol_id"]
        or meta.get("model_id") != model["model_id"]
        or meta.get("revision") != model["revision"]
        or meta.get("adapter_path") is not None
        or meta.get("new_training") is not False
        or meta.get("precision") != model["precision"]
        or meta.get("quantization") != model["quantization"]
        or meta.get("generation_profile") != config["generation_profile"]
        or meta.get("request_file_sha256") != sha256_file(public_path)
        or meta.get("response_file_sha256") != sha256_file(response_path)
        or meta.get("rows") != len(responses)
        or meta.get("runtime_errors") != 0
        or meta.get("performance_gate") is not None
        or not isinstance(meta.get("request_seed_applied"), bool)
    ):
        raise ContractError("response metadata differs from the J4B scientific contract")
    if allow_mock:
        if meta.get("mock") is not True:
            raise ContractError("allow_mock accepts only explicitly marked mock output")
    elif meta.get("mock") is not False:
        raise ContractError("formal scoring refuses mock output")
    ordered: list[dict[str, Any]] = []
    for request_id, request in public.items():
        response = responses[request_id]
        if (
            response.get("schema_version") != 1
            or response.get("messages_sha256") != request["messages_sha256"]
            or response.get("request_seed") != request["request_seed"]
            or not isinstance(response.get("truncated"), bool)
        ):
            raise ContractError("response request identity differs")
        if response.get("runtime_error") is not None:
            raise ContractError(
                "infrastructure-failed responses remain; resume the same fixed requests"
            )
        if allow_mock:
            if response.get("mock") is not True:
                raise ContractError("mock response row is not marked mock")
        elif response.get("mock") is not False:
            raise ContractError("formal response row must be explicitly marked non-mock")
        _response_text(
            response, thinking=bool(config["generation_profile"]["enable_thinking"])
        )
        ordered.append(dict(response))
    return ordered, meta


def _records(
    labels: Sequence[Mapping[str, Any]],
    responses: Sequence[Mapping[str, Any]],
    *,
    thinking: bool,
) -> list[dict[str, Any]]:
    response_by_id = unique_by(responses, "request_id", label="response")
    output: list[dict[str, Any]] = []
    for label in labels:
        request_id = str(label["request_id"])
        response = response_by_id[request_id]
        parsed: dict[str, str] | None = None
        parse_error: str | None = None
        if response.get("truncated") is True:
            parse_error = "truncated"
        else:
            try:
                parsed = parse_doors(_response_text(response, thinking=thinking))
            except ContractError as exc:
                parse_error = str(exc)
        supplied = label["expected_under_supplied_rule"]
        true_world = label["expected_under_true_rule"]
        output.append(
            {
                "schema_version": 1,
                "request_id": request_id,
                "root_id": label["root_id"],
                "sample_id": label["sample_id"],
                "gold_rule_id": label["gold_rule_id"],
                "probe_role": label["probe_role"],
                "context": label["context"],
                "predicted_rule_valid": label["predicted_rule_valid"],
                "predicted_rule_exact": label["predicted_rule_exact"],
                "parse_valid": parsed is not None,
                "parse_error": parse_error,
                "predicted_doors": parsed,
                "supplied_rule_follow": (
                    parsed == supplied if parsed is not None and supplied is not None else None
                ),
                "true_rule_match": parsed == true_world if parsed is not None else False,
            }
        )
    return output


def _context_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_context: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        by_context[str(record["context"])].append(record)
    result: dict[str, Any] = {}
    for context in EXPECTED_CONDITIONS:
        rows = by_context[context]
        supplied = [row for row in rows if row["supplied_rule_follow"] is not None]
        metrics: dict[str, Any] = {
            "requests": len(rows),
            "parse_rate": mean(float(row["parse_valid"]) for row in rows),
            "supplied_rule_denominator": len(supplied),
            "supplied_rule_follow": (
                mean(float(row["supplied_rule_follow"]) for row in supplied)
                if supplied
                else None
            ),
            "parser_errors": dict(
                sorted(
                    Counter(
                        str(row["parse_error"])
                        for row in rows
                        if row["parse_error"] is not None
                    ).items()
                )
            ),
        }
        if context == "no_rule":
            metrics["true_world_agreement_descriptive"] = mean(
                float(row["true_rule_match"]) for row in rows
            )
            metrics["true_rule_utility"] = None
        else:
            metrics["true_rule_utility"] = mean(
                float(row["true_rule_match"]) for row in rows
            )
        result[context] = metrics
    return result


def _sample_metrics(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    for row in records:
        key = (str(row["sample_id"]), str(row["probe_role"]), str(row["context"]))
        if key in by_key:
            raise ContractError("duplicate sample/probe/context record")
        by_key[key] = row
    sample_ids = sorted({key[0] for key in by_key})
    result: list[dict[str, Any]] = []
    for sample_id in sample_ids:
        sample_rows = [row for key, row in by_key.items() if key[0] == sample_id]
        if len(sample_rows) != len(EXPECTED_PROBES) * len(EXPECTED_CONDITIONS):
            raise ContractError("sample lacks the complete probe x condition panel")
        mapping_oracle = by_key[(sample_id, "mapping_both_closed", "oracle_rule")]
        mapping_flip = by_key[
            (sample_id, "mapping_both_closed", "flip_mapping_rule")
        ]
        response_oracle = by_key[(sample_id, "response_both_open", "oracle_rule")]
        response_flip = by_key[
            (sample_id, "response_both_open", "flip_response_rule")
        ]

        def pair_exact(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
            return bool(
                left["supplied_rule_follow"] is True
                and right["supplied_rule_follow"] is True
                and left["predicted_doors"] != right["predicted_doors"]
            )

        mapping_exact = pair_exact(mapping_oracle, mapping_flip)
        response_exact = pair_exact(response_oracle, response_flip)
        predicted_rows = [
            by_key[(sample_id, role, "predicted_rule")] for role in EXPECTED_PROBES
        ]
        oracle_rows = [
            by_key[(sample_id, role, "oracle_rule")] for role in EXPECTED_PROBES
        ]
        predicted_valid = bool(predicted_rows[0]["predicted_rule_valid"])
        if any(bool(row["predicted_rule_valid"]) != predicted_valid for row in predicted_rows):
            raise ContractError("predicted-rule validity varies inside one source sample")
        source_exact = bool(predicted_rows[0]["predicted_rule_exact"])
        if any(bool(row["predicted_rule_exact"]) != source_exact for row in predicted_rows):
            raise ContractError("predicted-rule correctness varies inside one source sample")
        result.append(
            {
                "sample_id": sample_id,
                "root_id": sample_rows[0]["root_id"],
                "gold_rule_id": sample_rows[0]["gold_rule_id"],
                "mapping_intervention_exact": mapping_exact,
                "response_intervention_exact": response_exact,
                "causal_rule_use_exact": mapping_exact and response_exact,
                "oracle_two_probe_joint_exact": all(
                    row["supplied_rule_follow"] is True for row in oracle_rows
                ),
                "predicted_rule_valid": predicted_valid,
                "predicted_rule_exact": source_exact,
                "predicted_application_given_valid": (
                    all(row["supplied_rule_follow"] is True for row in predicted_rows)
                    if predicted_valid
                    else None
                ),
                "predicted_chain_exact": bool(
                    source_exact
                    and all(row["true_rule_match"] is True for row in predicted_rows)
                ),
            }
        )
    return result


def _root_values(
    samples: Sequence[Mapping[str, Any]], field: str
) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for sample in samples:
        grouped[str(sample["root_id"])].append(float(bool(sample[field])))
    if any(len(values) != 4 for values in grouped.values()):
        raise ContractError("root-level analysis requires four rule samples per root")
    return {root: mean(values) for root, values in grouped.items()}


def _no_rule_distribution(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for probe_role in EXPECTED_PROBES:
        rows = [
            row
            for row in records
            if row["context"] == "no_rule" and row["probe_role"] == probe_role
        ]
        counts = Counter(
            canonical_json(row["predicted_doors"])
            for row in rows
            if row["predicted_doors"] is not None
        )
        result[probe_role] = {
            "requests": len(rows),
            "parsed_outputs": sum(counts.values()),
            "output_distribution": dict(sorted(counts.items())),
        }
    return result


def _markdown(report: Mapping[str, Any]) -> str:
    primary = report["primary"]
    predicted = report["predicted_chain"]
    lines = [
        "# SwitchDoor J4B 规则使用实验报告",
        "",
        "本报告由固定分母 scorer 自动生成。实验没有性能硬门；低分也是正式结果。",
        "",
        "## 主结果",
        "",
        f"- root-macro causal rule-use exact：`{primary['estimate']:.2%}`",
        (
            "- 描述性 95% root-cluster bootstrap CI："
            f"`[{primary['lower']:.2%}, {primary['upper']:.2%}]`"
        ),
        f"- mapping intervention exact：`{report['interventions']['mapping']:.2%}`",
        f"- response intervention exact：`{report['interventions']['response']:.2%}`",
        f"- oracle two-probe joint exact：`{report['oracle_two_probe_joint_exact']:.2%}`",
        "",
        "## J4A → J4B 两段链路",
        "",
        f"- J4A predicted rule valid：`{predicted['source_rule_valid_rate']:.2%}`",
        f"- J4A predicted rule exact：`{predicted['source_rule_exact_rate']:.2%}`",
        (
            "- J4B application given a valid predicted rule："
            + (
                "`—`"
                if predicted["application_given_valid"] is None
                else f"`{predicted['application_given_valid']:.2%}`"
            )
            + f" (n={predicted['valid_source_samples']})"
        ),
        f"- full-chain exact：`{predicted['full_chain_root_macro']['estimate']:.2%}`",
        "",
        "## 各 supplied-rule 条件",
        "",
        "| condition | requests | parse | supplied-rule follow | true-world utility/agreement |",
        "|---|---:|---:|---:|---:|",
    ]
    for condition, values in report["contexts"].items():
        follow = values["supplied_rule_follow"]
        utility = (
            values["true_world_agreement_descriptive"]
            if condition == "no_rule"
            else values["true_rule_utility"]
        )
        lines.append(
            f"| {condition} | {values['requests']} | {values['parse_rate']:.2%} | "
            f"{'—' if follow is None else f'{follow:.2%}'} | {utility:.2%} |"
        )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "主指标要求同一状态在 oracle 与单字段翻转规则下都执行各自 supplied rule，且输出发生预期变化。",
            "`no_rule` 没有唯一可推导答案，其 true-world 数值只是默认行为一致率，不是普通准确率。",
            "故意错误规则下，supplied-rule follow 高而 true-world utility 低是预期现象。",
            "本实验只验证两次调用管线中的显式规则使用，不证明单次前向内部 latent mediation、视觉能力、规划或 JEPA 优于 RGB。",
            "",
        ]
    )
    return "\n".join(lines)


def score(
    panel_dir: str | Path,
    response_path: str | Path,
    output_dir: str | Path,
    *,
    response_meta: str | Path | None = None,
    allow_mock: bool = False,
    base: str | Path | None = None,
) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    panel = Path(panel_dir)
    audit_panel_files(panel, base=root)
    public_path = panel / "public/requests.jsonl"
    labels = read_jsonl(panel / "scorer_only/labels.jsonl")
    responses, run_meta = _validate_run(
        public_path=public_path,
        response_path=Path(response_path),
        response_meta=(
            Path(response_meta)
            if response_meta is not None
            else response_meta_path(response_path)
        ),
        config=config,
        allow_mock=allow_mock,
    )
    if len(labels) != int(config["design"]["request_count"]):
        raise ContractError("private label denominator differs from config")
    label_ids = unique_by(labels, "request_id", label="private label")
    if set(label_ids) != {str(row["request_id"]) for row in responses}:
        raise ContractError("private labels and responses have different denominators")
    records = _records(
        labels,
        responses,
        thinking=bool(config["generation_profile"]["enable_thinking"]),
    )
    sample_metrics = _sample_metrics(records)
    evaluation = config["evaluation"]
    resamples = int(evaluation["cluster_bootstrap_resamples"])
    confidence = float(evaluation["confidence_level"])
    seed = int(evaluation["cluster_bootstrap_seed"])
    primary = _cluster_interval(
        _root_values(sample_metrics, "causal_rule_use_exact"),
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )
    valid_samples = [row for row in sample_metrics if row["predicted_rule_valid"]]
    application_given_valid = (
        mean(float(row["predicted_application_given_valid"]) for row in valid_samples)
        if valid_samples
        else None
    )
    report = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "stage": config["stage"],
        "run_complete": True,
        "formal": not allow_mock,
        "model": config["model"],
        "run_metadata": dict(run_meta),
        "primary": primary,
        "interventions": {
            "mapping": mean(
                float(row["mapping_intervention_exact"]) for row in sample_metrics
            ),
            "response": mean(
                float(row["response_intervention_exact"]) for row in sample_metrics
            ),
        },
        "oracle_two_probe_joint_exact": mean(
            float(row["oracle_two_probe_joint_exact"]) for row in sample_metrics
        ),
        "predicted_chain": {
            "source_rule_valid_rate": mean(
                float(row["predicted_rule_valid"]) for row in sample_metrics
            ),
            "source_rule_exact_rate": mean(
                float(row["predicted_rule_exact"]) for row in sample_metrics
            ),
            "valid_source_samples": len(valid_samples),
            "application_given_valid": application_given_valid,
            "full_chain_root_macro": _cluster_interval(
                _root_values(sample_metrics, "predicted_chain_exact"),
                resamples=resamples,
                confidence=confidence,
                seed=seed + 1,
            ),
        },
        "contexts": _context_metrics(records),
        "no_rule_default": _no_rule_distribution(records),
        "request_count": len(records),
        "sample_count": len(sample_metrics),
        "independent_root_count": len({row["root_id"] for row in sample_metrics}),
        "paired_seed_applied": bool(run_meta["request_seed_applied"]),
        "paired_seed_note": (
            "The backend applied the registered shared seed within each sample/probe."
            if run_meta["request_seed_applied"]
            else "The backend did not apply paired seeds; intervention estimates include extra decoding noise."
        ),
        "excluded_claims": config["excluded_claims"],
        "performance_gate": None,
    }
    output = Path(output_dir)
    report_path = output / "report.json"
    markdown_path = output / "report.zh.md"
    records_path = output / "records.jsonl"
    refuse_existing((report_path, markdown_path, records_path))
    write_jsonl(records_path, records)
    write_json(report_path, report)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    return report


def make_mock_responses(
    panel_dir: str | Path,
    output_path: str | Path,
    mode: str,
    *,
    base: str | Path | None = None,
) -> dict[str, Any]:
    """Create explicitly ineligible responses for scorer smoke tests."""

    if mode not in {"supplied", "true", "constant", "invalid"}:
        raise ContractError("mock mode must be supplied, true, constant or invalid")
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    panel = Path(panel_dir)
    public_path = panel / "public/requests.jsonl"
    public = unique_by(read_jsonl(public_path), "request_id", label="public request")
    labels = unique_by(
        read_jsonl(panel / "scorer_only/labels.jsonl"),
        "request_id",
        label="private label",
    )
    if set(public) != set(labels):
        raise ContractError("mock source public/private denominators differ")
    output = Path(output_path)
    meta_path = response_meta_path(output)
    refuse_existing((output, meta_path))
    responses: list[dict[str, Any]] = []
    for request_id, request in public.items():
        label = labels[request_id]
        if mode == "invalid":
            text = "not-json"
        elif mode == "constant":
            text = serialize_doors({"red": "closed", "blue": "closed"})
        elif mode == "true":
            text = serialize_doors(label["expected_under_true_rule"])
        else:
            target = label["expected_under_supplied_rule"]
            if target is None:
                target = label["expected_under_true_rule"]
            text = serialize_doors(target)
        responses.append(
            {
                "schema_version": 1,
                "request_id": request_id,
                "messages_sha256": request["messages_sha256"],
                "request_seed": request["request_seed"],
                "raw_text": text,
                "answer_text": text,
                "runtime_error": None,
                "truncated": False,
                "mock": True,
            }
        )
    write_jsonl(output, responses)
    write_json(
        meta_path,
        {
            "schema_version": 1,
            "protocol_id": config["protocol_id"],
            "backend_id": f"mock_{mode}",
            "model_id": config["model"]["model_id"],
            "revision": config["model"]["revision"],
            "adapter_path": None,
            "new_training": False,
            "precision": config["model"]["precision"],
            "quantization": config["model"]["quantization"],
            "generation_profile": config["generation_profile"],
            "request_seed_applied": True,
            "request_file_sha256": sha256_file(public_path),
            "response_file_sha256": sha256_file(output),
            "rows": len(responses),
            "runtime_errors": 0,
            "mock": True,
            "performance_gate": None,
        },
    )
    return {"mode": mode, "responses": len(responses), "output": str(output)}
