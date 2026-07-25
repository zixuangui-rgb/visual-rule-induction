"""Public-input-only model evaluation.

Gold rules, symbolic traces, and private probes are intentionally absent from
this module's API.  Joining predictions to those files is a separate scoring
step in :mod:`switchdoor_mvp.scoring`.
"""

from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from .artifacts import read_jsonl, sha256_bytes, write_jsonl
from .contracts import Action
from .model_backend import (
    GenerationRequest,
    GenerationResult,
    ModelBackend,
    local_image_content,
)


PUBLIC_SCHEMA_VERSION = "switchdoor-rgb-v1"


def _validate_generation_result(
    request: GenerationRequest,
    result: GenerationResult,
) -> None:
    """Bind every stored completion to the exact request and returned text."""

    if result.request_id != request.request_id:
        raise ValueError("backend returned a mismatched request ID")
    if result.request_sha256 != request.request_sha256:
        raise ValueError("backend returned a mismatched request SHA-256")
    expected_completion = sha256_bytes(result.raw_text.encode("utf-8"))
    if result.completion_sha256 != expected_completion:
        raise ValueError("backend returned a mismatched completion SHA-256")


def _require_public_path(path: Path, public_root: Path) -> Path:
    if path.is_symlink():
        raise ValueError(f"model input may not be a symlink: {path}")
    resolved_root = public_root.resolve()
    resolved = path.resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"model input escapes public root: {path}") from exc
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def _resolve_frame_path(raw: str, *, public_root: Path) -> Path:
    if not isinstance(raw, str) or not raw:
        raise ValueError("frame path must be non-empty text")
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = public_root / candidate
    return _require_public_path(candidate, public_root)


def validate_public_episode(
    row: Mapping[str, Any],
    *,
    public_root: Path,
    allow_empty_history: bool = False,
) -> dict[str, Any]:
    """Validate the narrow manifest contract and resolve frame paths."""

    if set(row) != {"schema_version", "episode_id", "input"}:
        raise ValueError("public episode must contain only schema_version/id/input")
    if row["schema_version"] != PUBLIC_SCHEMA_VERSION:
        raise ValueError("unsupported public episode schema")
    episode_id = row["episode_id"]
    if not isinstance(episode_id, str) or not episode_id:
        raise ValueError("episode_id must be non-empty text")
    inputs = row["input"]
    if not isinstance(inputs, dict) or set(inputs) != {"frame_paths", "actions"}:
        raise ValueError("public input must contain only frame_paths and actions")
    raw_paths = inputs["frame_paths"]
    raw_actions = inputs["actions"]
    if not isinstance(raw_paths, list) or not isinstance(raw_actions, list):
        raise ValueError("frame_paths and actions must be lists")
    if len(raw_paths) != len(raw_actions) + 1:
        raise ValueError("episode requires exactly one more frame than action")
    if not raw_actions and not allow_empty_history:
        raise ValueError("history must contain at least one action")
    actions: list[str] = []
    for raw_action in raw_actions:
        if not isinstance(raw_action, str):
            raise ValueError("action token must be text")
        actions.append(Action(raw_action).value)
    frame_paths = [
        str(_resolve_frame_path(raw, public_root=public_root)) for raw in raw_paths
    ]
    return {
        "schema_version": PUBLIC_SCHEMA_VERSION,
        "episode_id": episode_id,
        "input": {"frame_paths": frame_paths, "actions": actions},
    }


def load_public_manifest(
    manifest_path: Path,
    *,
    public_root: Path,
    allow_empty_history: bool = False,
    allow_external_manifest: bool = False,
) -> tuple[dict[str, Any], ...]:
    """Load one public manifest without opening any sibling private files."""

    if allow_external_manifest:
        if manifest_path.is_symlink():
            raise ValueError("external public manifest may not be a symlink")
        manifest = manifest_path.resolve(strict=True)
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
    else:
        manifest = _require_public_path(manifest_path, public_root)
    rows = tuple(
        validate_public_episode(
            row,
            public_root=public_root,
            allow_empty_history=allow_empty_history,
        )
        for row in read_jsonl(manifest)
    )
    if not rows:
        raise ValueError("public manifest is empty")
    ids = [row["episode_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("public manifest contains duplicate episode IDs")
    return rows


def build_rgb_messages(
    *,
    prompt_text: str,
    frame_paths: Sequence[str],
    actions: Sequence[str],
) -> tuple[dict[str, Any], ...]:
    """Interleave RGB observations and the action that follows each frame."""

    if len(frame_paths) != len(actions) + 1:
        raise ValueError("frames/actions are not temporally aligned")
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text.strip()}]
    for index, frame_path in enumerate(frame_paths):
        # Transformers' multimodal chat-content contract uses ``path`` for a
        # local image.  ``image`` is not a portable AutoProcessor input key and
        # can silently produce a text-only batch on some versions.
        content.append(local_image_content(frame_path))
        content.append(
            {
                "type": "text",
                "text": f"Frame {index}.",
            }
        )
        if index < len(actions):
            content.append(
                {
                    "type": "text",
                    "text": f"Action {index}: {Action(actions[index]).value}",
                }
            )
    return ({"role": "user", "content": content},)


def requests_from_public_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    prompt_text: str,
    protocol: Mapping[str, Any],
    condition: str,
    seed: int | None,
) -> tuple[GenerationRequest, ...]:
    decoding = protocol["decoding"]
    if decoding.get("retry_count") != 0:
        raise ValueError("formal evaluation requires zero retry")
    requests: list[GenerationRequest] = []
    for row in rows:
        inputs = row["input"]
        requests.append(
            GenerationRequest(
                request_id=f"{condition}.{seed if seed is not None else 'frozen'}.{row['episode_id']}",
                messages=build_rgb_messages(
                    prompt_text=prompt_text,
                    frame_paths=inputs["frame_paths"],
                    actions=inputs["actions"],
                ),
                max_new_tokens=int(decoding["max_new_tokens"]),
                do_sample=False,
                num_beams=1,
                seed=seed,
            )
        )
    return tuple(requests)


def evaluate_requests(
    *,
    backend: ModelBackend,
    requests: Sequence[GenerationRequest],
    episode_ids: Sequence[str],
    condition: str,
    seed: int | None,
) -> tuple[dict[str, Any], ...]:
    """Evaluate once per request; backend errors propagate with no retry."""

    if len(requests) != len(episode_ids):
        raise ValueError("request and episode denominators differ")
    if len(set(episode_ids)) != len(episode_ids):
        raise ValueError("episode IDs must be unique")
    rows: list[dict[str, Any]] = []
    for request, episode_id in zip(requests, episode_ids, strict=True):
        result = backend.generate(request)
        _validate_generation_result(request, result)
        rows.append(
            {
                "schema_version": "switchdoor-prediction-v1",
                "episode_id": episode_id,
                "condition": condition,
                "seed": seed,
                "raw_text": result.raw_text,
                "request": request.to_dict(),
                "request_sha256": result.request_sha256,
                "completion_sha256": result.completion_sha256,
                "generation": {
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "backend": result.backend,
                    "metadata": result.metadata,
                },
            }
        )
    return tuple(rows)


def evaluate_public_manifest(
    *,
    backend: ModelBackend,
    protocol: Mapping[str, Any],
    manifest_path: Path,
    public_root: Path,
    prompt_path: Path,
    output_path: Path,
    condition: str,
    seed: int | None,
    allow_external_manifest: bool = False,
) -> tuple[dict[str, Any], ...]:
    """Run a fixed panel and atomically write one raw completion per episode."""

    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite predictions: {output_path}")
    prompt_text = prompt_path.read_text(encoding="utf-8")
    rows = load_public_manifest(
        manifest_path,
        public_root=public_root,
        allow_empty_history=condition == "final_frame_only",
        allow_external_manifest=allow_external_manifest,
    )
    requests = requests_from_public_rows(
        rows,
        prompt_text=prompt_text,
        protocol=protocol,
        condition=condition,
        seed=seed,
    )
    predictions = evaluate_requests(
        backend=backend,
        requests=requests,
        episode_ids=[str(row["episode_id"]) for row in rows],
        condition=condition,
        seed=seed,
    )
    write_jsonl(output_path, predictions)
    return predictions


def make_mock_predictions(
    rows: Iterable[Mapping[str, Any]],
    *,
    raw_text: str,
    condition: str = "mock",
    seed: int | None = None,
) -> tuple[dict[str, Any], ...]:
    """Tiny helper used only by local plumbing tests."""

    return tuple(
        {
            "schema_version": "switchdoor-prediction-v1",
            "episode_id": str(row["episode_id"]),
            "condition": condition,
            "seed": seed,
            "raw_text": raw_text,
            "request": None,
            "request_sha256": "0" * 64,
            "completion_sha256": "0" * 64,
            "generation": {
                "prompt_tokens": None,
                "completion_tokens": None,
                "backend": "mock",
                "metadata": {"formal_model": False},
            },
        }
        for row in rows
    )


def build_oracle_messages(
    *,
    prompt_text: str,
    states: Sequence[Mapping[str, Any]],
    actions: Sequence[str],
) -> tuple[dict[str, Any], ...]:
    if len(states) != len(actions) + 1:
        raise ValueError("oracle states/actions are not temporally aligned")
    lines = [prompt_text.strip(), "", "History:"]
    for index, state in enumerate(states):
        lines.append(
            f"State {index}: "
            + __import__("json").dumps(
                state,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        if index < len(actions):
            lines.append(f"Action {index}: {Action(actions[index]).value}")
    return ({"role": "user", "content": [{"type": "text", "text": "\n".join(lines)}]},)


def load_oracle_manifest(path: Path) -> tuple[dict[str, Any], ...]:
    rows = read_jsonl(path)
    result: list[dict[str, Any]] = []
    for row in rows:
        if set(row) != {"schema_version", "episode_id", "input"}:
            raise ValueError("oracle row has unsupported fields")
        if row["schema_version"] != "switchdoor-oracle-history-v1":
            raise ValueError("oracle schema version changed")
        inputs = row["input"]
        if not isinstance(inputs, dict) or set(inputs) != {"states", "actions"}:
            raise ValueError("oracle input contract changed")
        if len(inputs["states"]) != len(inputs["actions"]) + 1:
            raise ValueError("oracle history is misaligned")
        result.append(dict(row))
    if not result or len({row["episode_id"] for row in result}) != len(result):
        raise ValueError("oracle manifest is empty or has duplicate IDs")
    return tuple(result)


def evaluate_oracle_manifest(
    *,
    backend: ModelBackend,
    protocol: Mapping[str, Any],
    manifest_path: Path,
    prompt_path: Path,
    output_path: Path,
    condition: str = "oracle_symbolic",
    seed: int | None = None,
) -> tuple[dict[str, Any], ...]:
    if output_path.exists():
        raise FileExistsError(output_path)
    rows = load_oracle_manifest(manifest_path)
    prompt_text = prompt_path.read_text(encoding="utf-8")
    requests = tuple(
        GenerationRequest(
            request_id=(
                f"{condition}.{seed if seed is not None else 'frozen'}."
                f"{row['episode_id']}"
            ),
            messages=build_oracle_messages(
                prompt_text=prompt_text,
                states=row["input"]["states"],
                actions=row["input"]["actions"],
            ),
            max_new_tokens=int(protocol["decoding"]["max_new_tokens"]),
            do_sample=False,
            num_beams=1,
            seed=seed,
        )
        for row in rows
    )
    predictions = evaluate_requests(
        backend=backend,
        requests=requests,
        episode_ids=[str(row["episode_id"]) for row in rows],
        condition=condition,
        seed=seed,
    )
    write_jsonl(output_path, predictions)
    return predictions


def load_perception_manifest(
    path: Path,
    *,
    public_root: Path,
) -> tuple[dict[str, Any], ...]:
    manifest = _require_public_path(path, public_root)
    rows = read_jsonl(manifest)
    result: list[dict[str, Any]] = []
    for row in rows:
        if set(row) != {"schema_version", "fixture_id", "image_path"}:
            raise ValueError("perception fixture exposes unsupported fields")
        if row["schema_version"] != "switchdoor-perception-v1":
            raise ValueError("perception fixture schema changed")
        fixture_id = row["fixture_id"]
        if not isinstance(fixture_id, str) or not fixture_id:
            raise ValueError("invalid perception fixture ID")
        image_path = str(
            _resolve_frame_path(row["image_path"], public_root=public_root)
        )
        result.append(
            {
                "schema_version": row["schema_version"],
                "fixture_id": fixture_id,
                "image_path": image_path,
            }
        )
    if not result or len({row["fixture_id"] for row in result}) != len(result):
        raise ValueError("perception fixture panel is empty or duplicated")
    return tuple(result)


def evaluate_perception_manifest(
    *,
    backend: ModelBackend,
    protocol: Mapping[str, Any],
    manifest_path: Path,
    public_root: Path,
    prompt_path: Path,
    output_path: Path,
) -> tuple[dict[str, Any], ...]:
    if output_path.exists():
        raise FileExistsError(output_path)
    rows = load_perception_manifest(manifest_path, public_root=public_root)
    prompt_text = prompt_path.read_text(encoding="utf-8").strip()
    requests = tuple(
        GenerationRequest(
            request_id=f"perception_calibration.frozen.{row['fixture_id']}",
            messages=(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        local_image_content(row["image_path"]),
                    ],
                },
            ),
            max_new_tokens=int(protocol["decoding"]["max_new_tokens"]),
            do_sample=False,
            num_beams=1,
        )
        for row in rows
    )
    generated = evaluate_requests(
        backend=backend,
        requests=requests,
        episode_ids=[str(row["fixture_id"]) for row in rows],
        condition="perception_calibration",
        seed=None,
    )
    perception_rows: list[dict[str, Any]] = []
    for item in generated:
        row = dict(item)
        fixture_id = row.pop("episode_id")
        row["fixture_id"] = fixture_id
        perception_rows.append(row)
    predictions = tuple(perception_rows)
    write_jsonl(output_path, predictions)
    return predictions


@dataclass(frozen=True, slots=True)
class RuleUsePlan:
    episode_id: str
    scenario_group_id: str
    condition: str
    request: GenerationRequest | None
    skipped_reason: str | None


def load_rule_use_subset(path: Path) -> tuple[dict[str, Any], ...]:
    rows = read_jsonl(path)
    required = {
        "schema_version",
        "subset_index",
        "episode_id",
        "scenario_group_id",
        "gold_config_id",
        "oracle_rule",
        "wrong_one_field_rule",
        "wrong_field",
        "transition_input_signature",
        "history_disjoint",
        "world_spec",
        "before_state",
        "action",
        "gold_next_state",
        "wrong_rule_next_state",
        "conditions",
    }
    result: list[dict[str, Any]] = []
    expected_conditions = {
        "oracle_rule",
        "predicted_rule",
        "wrong_one_field_rule",
        "no_rule",
    }
    for row in rows:
        if set(row) != required:
            raise ValueError("rule-use subset row fields differ")
        if row["schema_version"] != "switchdoor-rule-use-v1":
            raise ValueError("rule-use subset schema changed")
        if (
            not isinstance(row["transition_input_signature"], str)
            or len(row["transition_input_signature"]) != 64
            or row["history_disjoint"] is not True
        ):
            raise ValueError("rule-use transition novelty contract changed")
        if set(row["conditions"]) != expected_conditions:
            raise ValueError("rule-use conditions changed")
        Action(row["action"])
        result.append(row)
    if not result:
        raise ValueError("rule-use subset is empty")
    if len({row["episode_id"] for row in result}) != len(result):
        raise ValueError("rule-use subset episode IDs are duplicated")
    if len({row["scenario_group_id"] for row in result}) != len(result):
        raise ValueError("rule-use subset must use distinct scenario groups")
    return tuple(result)


def build_rule_use_messages(
    *,
    prompt_text: str,
    condition: str,
    world_spec: Mapping[str, Any],
    before_state: Mapping[str, Any],
    action: str,
    supplied_rule: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], ...]:
    import json

    if condition not in {
        "oracle_rule",
        "predicted_rule",
        "wrong_one_field_rule",
        "no_rule",
    }:
        raise ValueError(f"unknown rule-use condition: {condition}")
    lines = [
        prompt_text.strip(),
        "",
        "World specification:",
        json.dumps(world_spec, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        "Before state:",
        json.dumps(before_state, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        f"Action: {Action(action).value}",
    ]
    if supplied_rule is None:
        lines.append("Supplied rule: NONE")
    else:
        # Validate and serialize only the two public rule fields.
        from .contracts import rule_from_mapping

        rule = rule_from_mapping(supplied_rule)
        lines.append(
            "Supplied rule: "
            + json.dumps(
                rule.public_rule(),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
    return ({"role": "user", "content": [{"type": "text", "text": "\n".join(lines)}]},)


def build_rule_use_plans(
    *,
    protocol: Mapping[str, Any],
    subset_rows: Sequence[Mapping[str, Any]],
    main_prediction_rows: Sequence[Mapping[str, Any]],
    prompt_text: str,
    seed: int | None,
) -> tuple[RuleUsePlan, ...]:
    """Build four fixed conditions; invalid main rules skip exactly one call."""

    from .scoring import try_parse_rule

    main_by_id: dict[str, Mapping[str, Any]] = {}
    for prediction in main_prediction_rows:
        episode_id = prediction.get("episode_id")
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError("main prediction has invalid episode_id")
        if episode_id in main_by_id:
            raise ValueError(f"duplicate main prediction: {episode_id}")
        main_by_id[episode_id] = prediction
    plans: list[RuleUsePlan] = []
    for row in subset_rows:
        episode_id = str(row["episode_id"])
        if episode_id not in main_by_id:
            raise ValueError(f"missing main prediction for rule-use episode {episode_id}")
        parsed_main = try_parse_rule(str(main_by_id[episode_id].get("raw_text", "")))
        for condition in protocol["probes"]["rule_use_conditions"]:
            supplied: Mapping[str, Any] | None
            skipped_reason: str | None = None
            if condition == "oracle_rule":
                supplied = row["oracle_rule"]
            elif condition == "wrong_one_field_rule":
                supplied = row["wrong_one_field_rule"]
            elif condition == "no_rule":
                supplied = None
            elif condition == "predicted_rule":
                if parsed_main.rule is None:
                    supplied = None
                    skipped_reason = "main_rule_parse_failed"
                else:
                    supplied = parsed_main.rule.public_rule()
            else:
                raise ValueError(f"unknown protocol rule-use condition: {condition}")
            request: GenerationRequest | None = None
            if skipped_reason is None:
                request = GenerationRequest(
                    request_id=(
                        f"rule_use.{condition}."
                        f"{seed if seed is not None else 'frozen'}.{episode_id}"
                    ),
                    messages=build_rule_use_messages(
                        prompt_text=prompt_text,
                        condition=condition,
                        world_spec=row["world_spec"],
                        before_state=row["before_state"],
                        action=str(row["action"]),
                        supplied_rule=supplied,
                    ),
                    max_new_tokens=int(protocol["decoding"]["max_new_tokens"]),
                    do_sample=False,
                    num_beams=1,
                    seed=seed,
                )
            plans.append(
                RuleUsePlan(
                    episode_id=episode_id,
                    scenario_group_id=str(row["scenario_group_id"]),
                    condition=str(condition),
                    request=request,
                    skipped_reason=skipped_reason,
                )
            )
    expected = len(subset_rows) * len(protocol["probes"]["rule_use_conditions"])
    if len(plans) != expected:
        raise AssertionError("rule-use plan denominator changed")
    return tuple(plans)


def evaluate_rule_use_subset(
    *,
    backend: ModelBackend,
    protocol: Mapping[str, Any],
    subset_path: Path,
    main_prediction_path: Path,
    prompt_path: Path,
    output_path: Path,
    seed: int | None,
) -> tuple[dict[str, Any], ...]:
    """Run rule-use diagnostics; main parse failures remain fixed zero rows."""

    if output_path.exists():
        raise FileExistsError(output_path)
    subset = load_rule_use_subset(subset_path)
    main_predictions = read_jsonl(main_prediction_path)
    plans = build_rule_use_plans(
        protocol=protocol,
        subset_rows=subset,
        main_prediction_rows=main_predictions,
        prompt_text=prompt_path.read_text(encoding="utf-8"),
        seed=seed,
    )
    rows: list[dict[str, Any]] = []
    for plan in plans:
        if plan.request is None:
            rows.append(
                {
                    "schema_version": "switchdoor-rule-use-prediction-v1",
                    "episode_id": plan.episode_id,
                    "scenario_group_id": plan.scenario_group_id,
                    "condition": plan.condition,
                    "seed": seed,
                    "raw_text": "",
                    "request": None,
                    "request_sha256": None,
                    "completion_sha256": None,
                    "generation": {
                        "backend": "not_invoked",
                        "skipped_reason": plan.skipped_reason,
                    },
                }
            )
            continue
        result = backend.generate(plan.request)
        _validate_generation_result(plan.request, result)
        rows.append(
            {
                "schema_version": "switchdoor-rule-use-prediction-v1",
                "episode_id": plan.episode_id,
                "scenario_group_id": plan.scenario_group_id,
                "condition": plan.condition,
                "seed": seed,
                "raw_text": result.raw_text,
                "request": plan.request.to_dict(),
                "request_sha256": result.request_sha256,
                "completion_sha256": result.completion_sha256,
                "generation": {
                    "backend": result.backend,
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "metadata": result.metadata,
                },
            }
        )
    write_jsonl(output_path, rows)
    return tuple(rows)
