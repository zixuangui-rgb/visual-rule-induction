from __future__ import annotations

import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Mapping

from .common import (
    ContractError,
    package_root,
    read_json,
    read_jsonl,
    sha256_file,
    unique_by,
    write_json,
    write_jsonl,
)
from .config import load_config
from .data import (
    LABELS_RELATIVE,
    PROBES_RELATIVE,
    PUBLIC_RELATIVE,
    RECEIPT_RELATIVE,
    audit_dataset,
    h2_only,
)
from .deterministic import solve_bundle
from .dsl import RULE_FIELDS, parse_rule, rule_for_artifact
from .executor import apply_interact
from .inference import (
    ANSWER_EXTRACTION_ID,
    REQUEST_CONTEXT_MANAGEMENT_ID,
    SEMANTIC_POSTPROCESSING_ID,
    _validate_runtime,
    extract_answer,
    response_meta_path,
)
from .requests import audit_requests


def _bootstrap_ci(values: list[float], *, seed: int, resamples: int) -> list[float]:
    if not values:
        raise ContractError("cannot bootstrap an empty root panel")
    rng = random.Random(seed)
    estimates = [
        mean(values[rng.randrange(len(values))] for _ in values)
        for _ in range(resamples)
    ]
    estimates.sort()
    return [
        estimates[int(0.025 * (len(estimates) - 1))],
        estimates[int(0.975 * (len(estimates) - 1))],
    ]


def _root_values(records: Iterable[Mapping[str, Any]], field: str) -> dict[str, float]:
    by_root: dict[str, list[float]] = defaultdict(list)
    for record in records:
        by_root[str(record["root_id"])].append(float(record[field]))
    if any(len(values) != 4 for values in by_root.values()):
        raise ContractError("each scored root must carry all four rule tasks")
    return {root_id: mean(values) for root_id, values in by_root.items()}


def _panel_metrics(
    records: list[dict[str, Any]], *, seed: int, resamples: int
) -> dict[str, Any]:
    if not records:
        raise ContractError("scored panel is empty")
    roots = _root_values(records, "full_exact")
    predicted = Counter(str(row["predicted_rule_id"]) for row in records)
    confusion: dict[str, dict[str, int]] = {}
    for gold in RULE_FIELDS:
        confusion[gold] = dict(
            sorted(
                Counter(
                    str(row["predicted_rule_id"])
                    for row in records
                    if row["gold_rule_id"] == gold
                ).items()
            )
        )
    root_scores = list(roots.values())
    probe_total = sum(int(row["probe_total"]) for row in records)
    probe_correct = sum(int(row["probe_correct"]) for row in records)
    return {
        "tasks": len(records),
        "roots": len(roots),
        "root_macro_full_rule_exact": mean(root_scores),
        "root_cluster_bootstrap_95_ci": _bootstrap_ci(
            root_scores, seed=seed, resamples=resamples
        ),
        "task_full_rule_exact": mean(float(row["full_exact"]) for row in records),
        "parse_rate": mean(float(row["parse_valid"]) for row in records),
        "mapping_accuracy": mean(float(row["mapping_exact"]) for row in records),
        "response_accuracy": mean(float(row["response_exact"]) for row in records),
        "behavioral_all8_exact": mean(
            float(row["behavioral_all8_exact"]) for row in records
        ),
        "behavioral_probe_step_accuracy": probe_correct / probe_total,
        "runtime_error_count": sum(row["runtime_error"] is not None for row in records),
        "truncated_count": sum(bool(row["truncated"]) for row in records),
        "invalid_count": sum(not bool(row["parse_valid"]) for row in records),
        "prediction_distribution": dict(sorted(predicted.items())),
        "confusion": confusion,
    }


def _paired_gap(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
    *,
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    left_by_sample = unique_by(left, "sample_id")
    right_by_sample = unique_by(right, "sample_id")
    common = set(left_by_sample) & set(right_by_sample)
    if not common:
        raise ContractError("paired comparison has no common samples")
    left_by_root: dict[str, list[float]] = defaultdict(list)
    right_by_root: dict[str, list[float]] = defaultdict(list)
    for sample_id in common:
        left_row = left_by_sample[sample_id]
        right_row = right_by_sample[sample_id]
        if left_row["root_id"] != right_row["root_id"]:
            raise ContractError("paired comparison root identity differs")
        root_id = str(left_row["root_id"])
        left_by_root[root_id].append(float(left_row["full_exact"]))
        right_by_root[root_id].append(float(right_row["full_exact"]))
    if set(left_by_root) != set(right_by_root) or any(
        len(left_by_root[root_id]) != 4 or len(right_by_root[root_id]) != 4
        for root_id in left_by_root
    ):
        raise ContractError("paired comparison lacks complete four-rule roots")
    differences = [
        mean(left_by_root[root_id]) - mean(right_by_root[root_id])
        for root_id in sorted(left_by_root)
    ]
    return {
        "paired_tasks": len(common),
        "paired_roots": len(differences),
        "left_minus_right_root_macro_exact": mean(differences),
        "root_cluster_bootstrap_95_ci": _bootstrap_ci(
            differences, seed=seed, resamples=resamples
        ),
    }


def _validate_response_panel(
    *,
    profile: str,
    request_path: Path,
    response_path: Path,
    config: Mapping[str, Any],
    root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    meta_path = response_meta_path(response_path)
    if not response_path.is_file() or not meta_path.is_file():
        raise ContractError(f"missing response or response metadata for {profile}")
    requests = read_jsonl(request_path)
    responses = read_jsonl(response_path)
    meta = read_json(meta_path)
    runtime = meta.get("runtime")
    if (
        meta.get("schema_version") != 1
        or meta.get("protocol_id") != config["protocol_id"]
        or meta.get("model_id") != config["model"]["model_id"]
        or meta.get("model_revision") != config["model"]["revision"]
        or meta.get("adapter_path") is not None
        or meta.get("new_training") is not False
        or meta.get("precision") != config["model"]["precision"]
        or meta.get("quantization") != config["model"]["quantization"]
        or meta.get("profile") != profile
        or meta.get("generation_profile") != config["generation_profiles"][profile]
        or meta.get("config_sha256") != sha256_file(root / "config/experiment.json")
        or meta.get("requests_sha256") != sha256_file(request_path)
        or meta.get("responses_sha256") != sha256_file(response_path)
        or meta.get("rows") != len(responses)
        or not isinstance(meta.get("backend_id"), str)
        or not meta.get("backend_id")
        or not isinstance(runtime, Mapping)
        or meta.get("answer_extraction") != ANSWER_EXTRACTION_ID
        or meta.get("semantic_postprocessing") != SEMANTIC_POSTPROCESSING_ID
        or meta.get("request_context_management") != REQUEST_CONTEXT_MANAGEMENT_ID
    ):
        raise ContractError(f"response metadata identity differs: {profile}")
    _validate_runtime(runtime, config)
    if (
        runtime.get("model_id") != config["model"]["model_id"]
        or runtime.get("revision") != config["model"]["revision"]
        or runtime.get("adapter_path") is not None
        or runtime.get("precision") != config["model"]["precision"]
        or runtime.get("quantization") != config["model"]["quantization"]
        or runtime.get("backend_id") != meta.get("backend_id")
        or runtime.get("answer_extraction") != ANSWER_EXTRACTION_ID
        or runtime.get("semantic_postprocessing") != SEMANTIC_POSTPROCESSING_ID
        or runtime.get("request_context_management") != REQUEST_CONTEXT_MANAGEMENT_ID
    ):
        raise ContractError(f"recorded runtime identity differs: {profile}")
    requests_by_id = unique_by(requests, "request_id")
    responses_by_id = unique_by(responses, "request_id")
    if set(requests_by_id) != set(responses_by_id):
        raise ContractError(f"response coverage differs: {profile}")
    runtime_error_count = 0
    required = {
        "request_id",
        "sample_id",
        "root_id",
        "profile",
        "condition",
        "messages_sha256",
        "request_seed",
        "raw_text",
        "answer_text",
        "runtime_error",
        "truncated",
    }
    for request_id, response in responses_by_id.items():
        request = requests_by_id[request_id]
        if not required.issubset(response):
            raise ContractError(f"response fields are incomplete: {request_id}")
        if response.get("schema_version") != 1:
            raise ContractError(f"response schema differs: {request_id}")
        for key in (
            "sample_id",
            "root_id",
            "profile",
            "condition",
            "messages_sha256",
            "request_seed",
        ):
            if response.get(key) != request.get(key):
                raise ContractError(f"response/request {key} differs: {request_id}")
        if not isinstance(response["raw_text"], str) or not isinstance(
            response["answer_text"], str
        ):
            raise ContractError("response raw_text and answer_text must be strings")
        if not isinstance(response["truncated"], bool):
            raise ContractError("response truncated must be a boolean")
        if response["runtime_error"] is not None and (
            not isinstance(response["runtime_error"], str)
            or not response["runtime_error"]
        ):
            raise ContractError(
                "response runtime_error must be null or a nonempty string"
            )
        expected_answer = extract_answer(
            response["raw_text"],
            thinking=bool(config["generation_profiles"][profile]["enable_thinking"]),
        )
        if response["answer_text"] != expected_answer:
            raise ContractError(
                f"answer_text is not the registered extraction of raw_text: {request_id}"
            )
        runtime_error_count += int(response["runtime_error"] is not None)
    if meta.get("runtime_errors") != runtime_error_count:
        raise ContractError("response runtime-error count differs from metadata")
    if runtime_error_count:
        raise ContractError(
            f"formal panel has {runtime_error_count} infrastructure runtime errors; "
            "complete the same fixed requests before scoring"
        )
    return requests, list(responses_by_id.values()), dict(meta)


def _score_records(
    requests: list[dict[str, Any]],
    responses: list[dict[str, Any]],
    *,
    labels: Mapping[str, Mapping[str, Any]],
    probes_by_sample: Mapping[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    responses_by_id = unique_by(responses, "request_id")
    records: list[dict[str, Any]] = []
    for request in requests:
        response = responses_by_id[str(request["request_id"])]
        label = labels[str(request["sample_id"])]
        failed = bool(response["truncated"])
        predicted_rule = "INVALID"
        parse_valid = False
        artifact: dict[str, str] | None = None
        if not failed:
            try:
                artifact = parse_rule(str(response["answer_text"]))
                predicted_rule = rule_for_artifact(artifact)
                parse_valid = True
            except ContractError:
                pass
        gold_rule = str(label["gold_rule_id"])
        mapping_exact = parse_valid and (
            RULE_FIELDS[predicted_rule][0] == RULE_FIELDS[gold_rule][0]
        )
        response_exact = parse_valid and (
            RULE_FIELDS[predicted_rule][1] == RULE_FIELDS[gold_rule][1]
        )
        sample_probes = probes_by_sample[str(request["sample_id"])]
        probe_correct = (
            sum(
                apply_interact(probe["query"], artifact) == probe["gold_next_doors"]
                for probe in sample_probes
            )
            if artifact is not None
            else 0
        )
        records.append(
            {
                "schema_version": 1,
                "request_id": str(request["request_id"]),
                "sample_id": str(request["sample_id"]),
                "root_id": str(request["root_id"]),
                "profile": str(request["profile"]),
                "condition": str(request["condition"]),
                "gold_rule_id": gold_rule,
                "predicted_rule_id": predicted_rule,
                "parse_valid": parse_valid,
                "full_exact": parse_valid and predicted_rule == gold_rule,
                "mapping_exact": mapping_exact,
                "response_exact": response_exact,
                "behavioral_all8_exact": probe_correct == len(sample_probes),
                "probe_correct": probe_correct,
                "probe_total": len(sample_probes),
                "runtime_error": response["runtime_error"],
                "truncated": bool(response["truncated"]),
            }
        )
    return records


def _deterministic_reference(
    tasks: list[dict[str, Any]],
    receipt: Mapping[str, Any],
    labels: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    gold_by_sample = {
        str(sample_id): str(row["gold_rule_id"]) for sample_id, row in labels.items()
    }
    h2_roots = set(str(value) for value in receipt["h2_root_ids"])
    result: dict[str, Any] = {}
    for condition in ("predicted_query", "oracle_query", "observed_support", "h2_only"):
        rows = []
        for task in tasks:
            if condition == "h2_only":
                if str(task["root_id"]) not in h2_roots:
                    continue
                evidence = h2_only(task["evidence"]["predicted_query"])
            else:
                evidence = task["evidence"][condition]
            prediction = solve_bundle(evidence)
            rows.append(prediction == gold_by_sample[str(task["sample_id"])])
        result[condition] = {
            "tasks": len(rows),
            "full_rule_exact": mean(float(value) for value in rows),
            "invalid": sum(
                solve_bundle(
                    h2_only(task["evidence"]["predicted_query"])
                    if condition == "h2_only"
                    else task["evidence"][condition]
                )
                is None
                for task in tasks
                if condition != "h2_only" or str(task["root_id"]) in h2_roots
            ),
        }
    return result


def _markdown(report: Mapping[str, Any]) -> str:
    primary = report["primary"]
    lines = [
        "# SwitchDoor J4A 裸模型实验报告",
        "",
        "本报告由固定分母 scorer 自动生成。它没有性能通过门；低分也是正式结果。",
        "",
        "## 主结果",
        "",
        f"- 模型：`{report['model']['model_id']}`",
        f"- 主条件：`{primary['profile']} / {primary['condition']}`",
        f"- root-macro full exact：`{primary['root_macro_full_rule_exact']:.4%}`",
        (
            "- 95% root-cluster bootstrap CI："
            f"`[{primary['root_cluster_bootstrap_95_ci'][0]:.4%}, "
            f"{primary['root_cluster_bootstrap_95_ci'][1]:.4%}]`"
        ),
        "",
        "## 各条件",
        "",
        "| profile | condition | roots | tasks | full exact | parse | mapping | response | all-8 probes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, metrics in report["panels"].items():
        profile, condition = key.split("/", 1)
        lines.append(
            f"| {profile} | {condition} | {metrics['roots']} | {metrics['tasks']} | "
            f"{metrics['root_macro_full_rule_exact']:.2%} | {metrics['parse_rate']:.2%} | "
            f"{metrics['mapping_accuracy']:.2%} | {metrics['response_accuracy']:.2%} | "
            f"{metrics['behavioral_all8_exact']:.2%} |"
        )
    lines.extend(
        [
            "",
            "## 配对诊断（描述性）",
            "",
        ]
    )
    for name, diagnostic in report["paired_diagnostics"].items():
        lines.append(
            f"- `{name}`：left−right root-macro exact = "
            f"`{diagnostic['left_minus_right_root_macro_exact']:.2%}` "
            f"(paired roots = {diagnostic['paired_roots']})"
        )
    lines.extend(
        [
            "",
            "## 固定算法兼容性参考（不是 LLM 成绩）",
            "",
        ]
    )
    for condition, reference in report["deterministic_compatibility_reference"].items():
        lines.append(
            f"- `{condition}`：full exact = `{reference['full_rule_exact']:.2%}`"
        )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "该结果只说明裸 Qwen3.5-9B 能否从本项目固定的低层结构化证据输出四规则 DSL。",
            "它不证明 JEPA 优于直接 RGB，不代表开放式代码生成、规划或 ARC-AGI-3 成绩。",
            "thinking on/off 使用模型的两个原生工作点，因此只作描述性诊断，不解释为单变量因果效应。",
            "oracle、observed 与 predicted 的观测角色和记录数不同；它们的差值只用于定位接口，不是因果误差分解。",
            "",
        ]
    )
    return "\n".join(lines)


def score(
    request_dir: str | Path,
    response_dir: str | Path,
    output_dir: str | Path,
    *,
    base: str | Path | None = None,
) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    audit_dataset(root)
    audit_requests(request_dir, base=root)
    output = Path(output_dir)
    report_path = output / "report.json"
    markdown_path = output / "report.zh.md"
    records_path = output / "records.jsonl"
    if any(path.exists() for path in (report_path, markdown_path, records_path)):
        raise ContractError("refusing to overwrite scored results")

    labels = unique_by(read_jsonl(root / LABELS_RELATIVE), "sample_id")
    probes_by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for probe in read_jsonl(root / PROBES_RELATIVE):
        probes_by_sample[str(probe["sample_id"])].append(probe)
    all_records: list[dict[str, Any]] = []
    execution_metadata: dict[str, dict[str, Any]] = {}
    for profile in ("thinking_on", "thinking_off"):
        request_path = Path(request_dir) / f"{profile}.jsonl"
        response_path = Path(response_dir) / f"{profile}.jsonl"
        requests, responses, response_meta = _validate_response_panel(
            profile=profile,
            request_path=request_path,
            response_path=response_path,
            config=config,
            root=root,
        )
        execution_metadata[profile] = response_meta
        all_records.extend(
            _score_records(
                requests,
                responses,
                labels=labels,
                probes_by_sample=probes_by_sample,
            )
        )

    by_panel: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in all_records:
        by_panel[(str(record["profile"]), str(record["condition"]))].append(record)
    seed = int(config["evaluation"]["cluster_bootstrap_seed"])
    resamples = int(config["evaluation"]["cluster_bootstrap_resamples"])
    panels = {
        f"{profile}/{condition}": _panel_metrics(
            rows,
            seed=seed + index,
            resamples=resamples,
        )
        for index, ((profile, condition), rows) in enumerate(sorted(by_panel.items()))
    }

    def panel(profile: str, condition: str) -> list[dict[str, Any]]:
        return by_panel[(profile, condition)]

    paired = {
        "oracle_minus_predicted_thinking_on": _paired_gap(
            panel("thinking_on", "oracle_query"),
            panel("thinking_on", "predicted_query"),
            seed=seed + 101,
            resamples=resamples,
        ),
        "observed_minus_predicted_thinking_on": _paired_gap(
            panel("thinking_on", "observed_support"),
            panel("thinking_on", "predicted_query"),
            seed=seed + 102,
            resamples=resamples,
        ),
        "predicted_minus_h2_thinking_on": _paired_gap(
            panel("thinking_on", "predicted_query"),
            panel("thinking_on", "h2_only"),
            seed=seed + 103,
            resamples=resamples,
        ),
        "thinking_on_minus_off_predicted": _paired_gap(
            panel("thinking_on", "predicted_query"),
            panel("thinking_off", "predicted_query"),
            seed=seed + 104,
            resamples=resamples,
        ),
        "thinking_on_minus_off_oracle": _paired_gap(
            panel("thinking_on", "oracle_query"),
            panel("thinking_off", "oracle_query"),
            seed=seed + 105,
            resamples=resamples,
        ),
    }
    primary_key = (
        f"{config['evaluation']['primary_profile']}/"
        f"{config['evaluation']['primary_condition']}"
    )
    tasks = read_jsonl(root / PUBLIC_RELATIVE)
    receipt = read_json(root / RECEIPT_RELATIVE)
    report = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "stage": config["stage"],
        "model": config["model"],
        "execution_metadata": execution_metadata,
        "primary": {
            "profile": config["evaluation"]["primary_profile"],
            "condition": config["evaluation"]["primary_condition"],
            **panels[primary_key],
        },
        "panels": panels,
        "paired_diagnostics": paired,
        "deterministic_compatibility_reference": _deterministic_reference(
            tasks, receipt, labels
        ),
        "behavioral_probe_note": (
            "The eight private probes verify the predicted DSL artifact's behavior. "
            "In this four-rule DSL they are not an independent second capability."
        ),
        "thinking_comparison_note": (
            "Thinking-on and thinking-off are native operating points with different "
            "decoding and output budgets, not a pure one-variable causal ablation."
        ),
        "excluded_claims": config["excluded_claims"],
        "performance_gate": None,
    }
    write_jsonl(records_path, all_records)
    write_json(report_path, report)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    return report
