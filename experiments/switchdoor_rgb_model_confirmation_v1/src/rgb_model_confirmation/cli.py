"""Command-line entry points for data, inference, and scoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .common import ContractError, load_json, read_jsonl, write_jsonl
from .config import config_sha256, load_config
from .data import audit_confirmation_data, build_confirmation_data
from .identity import bind_runtime, index_source_datasets
from .inference import merge_response_shards, run_inference
from .rule_use import build_rule_use_panel
from .scoring import score_experiment


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2))


def _mock_responses(
    *,
    label_path: str | Path,
    output_path: str | Path,
    task: str,
    mode: str,
    condition_role: str = "candidate_model",
    runtime_binding_path: str | Path | None = None,
) -> dict[str, Any]:
    """Model-free scorer smoke data; never valid as experimental evidence."""

    labels = read_jsonl(label_path)
    binding = load_json(runtime_binding_path) if runtime_binding_path else None
    rows: list[dict[str, Any]] = []
    for label in labels:
        if task == "rule":
            answer: Any
            if mode == "gold":
                answer = label["target"]
            elif mode == "constant":
                answer = {
                    "switch_mapping": "same_color",
                    "door_response": "open_only",
                }
            elif mode == "invalid":
                answer = None
            else:
                raise ContractError("unsupported mock rule mode")
            raw = "not-json" if answer is None else json.dumps(
                answer, sort_keys=True, separators=(",", ":")
            )
            request_id = label["request_id"]
            episode_id = label["episode_id"]
            panel = label["panel"]
            if isinstance(binding, Mapping):
                bound_condition = binding["conditions"][condition_role]
                identity: Mapping[str, Any] = {
                    "backend_id": bound_condition["backend"]["id"],
                    "backend_sha256": bound_condition["backend_sha256"],
                    "model_identity_sha256": bound_condition["identity_sha256"],
                    "inference_interface_sha256": bound_condition[
                        "inference_interface_sha256"
                    ],
                    "generation_profile_sha256": binding[
                        "generation_profile_sha256"
                    ],
                }
            else:
                identity = {
                    "backend_id": "mock-backend-not-for-evidence",
                    "backend_sha256": "0" * 64,
                    "model_identity_sha256": "1" * 64,
                    "inference_interface_sha256": "2" * 64,
                    "generation_profile_sha256": "3" * 64,
                }
        elif task == "rule_use":
            if mode == "supplied":
                answer = label["expected_under_supplied_rule"]
                if answer is None:
                    answer = label["expected_under_true_rule"]
            elif mode == "true":
                answer = label["expected_under_true_rule"]
            elif mode == "invalid":
                answer = None
            else:
                raise ContractError("unsupported mock rule-use mode")
            raw = "not-json" if answer is None else json.dumps(
                answer, sort_keys=True, separators=(",", ":")
            )
            request_id = label["request_id"]
            episode_id = request_id
            panel = "rule_use"
            identity = label["expected_model_identity"]
        else:
            raise ContractError("mock task must be rule or rule_use")
        rows.append(
            {
                "request_id": request_id,
                "episode_id": episode_id,
                "panel": panel,
                "schema_version": "rgb-model-confirmation-response-v1",
                "condition_role": condition_role,
                "max_output_tokens": (
                    load_config()["inference_contract"]["max_output_tokens_rule_use"]
                    if task == "rule_use"
                    else load_config()["inference_contract"]["max_output_tokens_rule"]
                ),
                "expected_image_count": label.get("expected_image_count", 0),
                "observed_image_count": label.get("expected_image_count", 0),
                "input_sha256": label["input_sha256"],
                "observed_input_sha256": label["input_sha256"],
                "raw_text": raw,
                "answer_text": raw,
                **identity,
                "prompt_components_sha256": (
                    {"rule_use": load_config()["prompts"]["sha256"]["rule_use"]}
                    if task == "rule_use"
                    else {
                        "visual": load_config()["prompts"]["sha256"]["visual"],
                        "rule_inference": load_config()["prompts"]["sha256"][
                            "rule_inference"
                        ],
                    }
                ),
                "visual_condition_id": (
                    None
                    if task == "rule_use"
                    else load_config()["visual_interface"]["condition_id"]
                ),
                "backend_metadata": {"mock_mode": mode},
                "mock": True,
                "evidence_eligible": False,
            }
        )
    write_jsonl(output_path, rows)
    return {"warning": "MOCK DATA - NOT EXPERIMENTAL EVIDENCE", "responses": len(rows)}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rgb-model-confirmation",
        description="Model-neutral fresh RGB confirmation reference tools",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate-config")

    source = sub.add_parser("index-source")
    source.add_argument("--dataset-root", action="append", required=True)
    source.add_argument("--output", required=True)

    binding = sub.add_parser("bind-runtime")
    binding.add_argument("--runtime", required=True)
    binding.add_argument("--source-index", required=True)
    binding.add_argument("--output", required=True)

    build = sub.add_parser("build-data")
    build.add_argument("--runtime-binding", required=True)
    build.add_argument("--source-index", required=True)
    build.add_argument("--output-dir", required=True)
    build.add_argument("--smoke-roots", type=int)

    audit = sub.add_parser("audit-data")
    audit.add_argument("--dataset-root", required=True)

    infer = sub.add_parser("infer")
    infer.add_argument("--requests", required=True)
    infer.add_argument("--dataset-root", required=True)
    infer.add_argument("--runtime-binding", required=True)
    infer.add_argument("--output", required=True)
    infer.add_argument(
        "--condition-role",
        choices=("candidate_model", "reference_model"),
        required=True,
    )
    infer.add_argument("--shard-index", type=int, default=0)
    infer.add_argument("--num-shards", type=int, default=1)

    merge = sub.add_parser("merge-responses")
    merge.add_argument("--shard", action="append", required=True)
    merge.add_argument("--output", required=True)

    rule_use = sub.add_parser("build-rule-use")
    rule_use.add_argument("--source-labels", required=True)
    rule_use.add_argument("--main-candidate-responses", required=True)
    rule_use.add_argument("--public-output", required=True)
    rule_use.add_argument("--private-output", required=True)

    score = sub.add_parser("score")
    score.add_argument("--dataset-root", required=True)
    score.add_argument("--responses-root", required=True)
    score.add_argument("--runtime-binding", required=True)
    score.add_argument("--output-json", required=True)
    score.add_argument("--output-markdown", required=True)
    score.add_argument("--allow-smoke", action="store_true")
    score.add_argument("--allow-mock", action="store_true")

    mock = sub.add_parser("mock-responses")
    mock.add_argument("--labels", required=True)
    mock.add_argument("--output", required=True)
    mock.add_argument("--task", choices=("rule", "rule_use"), required=True)
    mock.add_argument(
        "--mode", choices=("gold", "constant", "invalid", "supplied", "true"), required=True
    )
    mock.add_argument(
        "--condition-role",
        choices=("candidate_model", "reference_model"),
        default="candidate_model",
    )
    mock.add_argument("--runtime-binding")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "validate-config":
            config = load_config()
            result = {"pass": True, "config_sha256": config_sha256(config)}
        elif args.command == "index-source":
            result = index_source_datasets(args.dataset_root, args.output)
        elif args.command == "bind-runtime":
            result = bind_runtime(
                runtime_config_path=args.runtime,
                source_index_path=args.source_index,
                output_path=args.output,
            )
        elif args.command == "build-data":
            result = build_confirmation_data(
                runtime_binding_path=args.runtime_binding,
                source_index_path=args.source_index,
                output_dir=args.output_dir,
                smoke_roots=args.smoke_roots,
            )
        elif args.command == "audit-data":
            result = audit_confirmation_data(args.dataset_root)
        elif args.command == "infer":
            result = run_inference(
                request_path=args.requests,
                dataset_root=args.dataset_root,
                runtime_binding_path=args.runtime_binding,
                output_path=args.output,
                condition_role=args.condition_role,
                shard_index=args.shard_index,
                num_shards=args.num_shards,
            )
        elif args.command == "merge-responses":
            result = merge_response_shards(args.shard, args.output)
        elif args.command == "build-rule-use":
            result = build_rule_use_panel(
                source_labels_path=args.source_labels,
                main_candidate_responses_path=args.main_candidate_responses,
                public_output_path=args.public_output,
                private_output_path=args.private_output,
            )
        elif args.command == "score":
            result = score_experiment(
                dataset_root=args.dataset_root,
                responses_root=args.responses_root,
                runtime_binding_path=args.runtime_binding,
                output_json=args.output_json,
                output_markdown=args.output_markdown,
                allow_smoke=args.allow_smoke,
                allow_mock=args.allow_mock,
            )
        elif args.command == "mock-responses":
            result = _mock_responses(
                label_path=args.labels,
                output_path=args.output,
                task=args.task,
                mode=args.mode,
                condition_role=args.condition_role,
                runtime_binding_path=args.runtime_binding,
            )
        else:  # pragma: no cover
            raise AssertionError("unreachable command")
    except (ContractError, ValueError, OSError) as exc:
        parser = _parser()
        parser.error(str(exc))
    _print(result)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
