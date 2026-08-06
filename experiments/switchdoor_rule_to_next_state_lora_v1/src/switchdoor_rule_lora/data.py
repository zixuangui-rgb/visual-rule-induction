from __future__ import annotations

import json
import random
from itertools import product
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .common import (
    ContractError,
    canonical_json,
    package_root,
    read_jsonl,
    sha256_file,
    sha256_text,
    unique_by,
    write_json,
    write_jsonl,
)
from .config import load_config, prompt_text, scientific_contract_sha256
from .domain import (
    apply_rule,
    door_pattern,
    semantic_id,
    semantic_key,
    semantic_payload,
    serialize_doors,
)


TRAIN_FILE = "development_train.jsonl"
DEV_REQUEST_FILE = "development_holdout_requests.jsonl"
FINAL_TRAIN_FILE = "final_train.jsonl"
CONFIRMATION_REQUEST_FILE = "confirmation_requests.jsonl"
SEEN_REQUEST_FILE = "seen_requests.jsonl"
RECEIPT_FILE = "data_receipt.json"


def _messages(payload: Mapping[str, Any], system_prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": canonical_json(dict(payload))},
    ]


def _dev_case_keys(config: Mapping[str, Any]) -> set[tuple[str, str, str, str]]:
    keys: set[tuple[str, str, str, str]] = set()
    for case in config["data"]["development_holdout"]["cases"]:
        key = (
            str(case["agent_on_switch"]),
            str(case["door_pattern"]),
            str(case["switch_mapping"]),
            str(case["door_response"]),
        )
        if key in keys:
            raise ContractError(f"duplicate development holdout case: {key}")
        keys.add(key)
    return keys


def enumerate_cells(config: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    cfg = load_config() if config is None else dict(config)
    system_prompt = prompt_text(package_root())
    dev_keys = _dev_case_keys(cfg)
    rows: list[dict[str, Any]] = []
    for pattern, switch, mapping, response in product(
        cfg["domain"]["door_pattern_order"],
        cfg["domain"]["switch_values"],
        cfg["domain"]["switch_mapping_values"],
        cfg["domain"]["door_response_values"],
    ):
        payload = semantic_payload(
            switch=str(switch),
            pattern=str(pattern),
            mapping=str(mapping),
            response=str(response),
        )
        if pattern in cfg["data"]["confirmation"]["door_patterns"]:
            split = "confirmation"
        elif (switch, pattern, mapping, response) in dev_keys:
            split = "development_holdout"
        else:
            split = "development_train"
        target = apply_rule(payload["state"], payload["supplied_rule"])
        messages = _messages(payload, system_prompt)
        row: dict[str, Any] = {
            "schema_version": 1,
            "semantic_id": semantic_id(payload),
            "split": split,
            "door_pattern": pattern,
            "state": payload["state"],
            "action": payload["action"],
            "supplied_rule": payload["supplied_rule"],
            "messages": messages,
            "messages_sha256": sha256_text(canonical_json(messages)),
            "target_text": serialize_doors(target),
        }
        if split == "confirmation":
            if pattern == "00":
                row.update(
                    {
                        "edge_kind": "mapping",
                        "edge_id": f"mapping_{switch}_{response}",
                        "edge_endpoint": mapping,
                    }
                )
            elif pattern == "11":
                row.update(
                    {
                        "edge_kind": "response",
                        "edge_id": f"response_{switch}_{mapping}",
                        "edge_endpoint": response,
                    }
                )
            else:  # pragma: no cover - guarded by config validation and tests
                raise ContractError("confirmation contains an unsupported door pattern")
        rows.append(row)
    return rows


def split_cells(
    cells: Sequence[Mapping[str, Any]], split: str
) -> list[dict[str, Any]]:
    return [dict(row) for row in cells if row.get("split") == split]


def _training_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "semantic_id": row["semantic_id"],
        "messages": row["messages"],
        "messages_sha256": row["messages_sha256"],
        "target_text": row["target_text"],
    }


def build_requests(
    cells: Sequence[Mapping[str, Any]],
    seeds: Sequence[int],
    *,
    request_order_seed: int,
    panel: str,
) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []
    for row in cells:
        for seed in seeds:
            request_id = (
                "req_"
                + sha256_text(
                    f"{panel}\0{row['semantic_id']}\0{int(seed)}"
                )[:20]
            )
            request: dict[str, Any] = {
                "schema_version": 1,
                "request_id": request_id,
                "panel": panel,
                "semantic_id": row["semantic_id"],
                "request_seed": int(seed),
                "messages": row["messages"],
                "messages_sha256": row["messages_sha256"],
                "state": row["state"],
                "action": row["action"],
                "supplied_rule": row["supplied_rule"],
            }
            for field in ("edge_kind", "edge_id", "edge_endpoint"):
                if field in row:
                    request[field] = row[field]
            requests.append(request)
    random.Random(int(request_order_seed)).shuffle(requests)
    return requests


def prepare(
    output_dir: str | Path, config_path: str | Path | None = None
) -> dict[str, Any]:
    cfg = load_config(config_path)
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise ContractError(f"refusing to mix prepared data in non-empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    cells = enumerate_cells(cfg)
    development_train = split_cells(cells, "development_train")
    development_holdout = split_cells(cells, "development_holdout")
    confirmation = split_cells(cells, "confirmation")
    final_train = development_train + development_holdout

    train_rows = [_training_row(row) for row in development_train]
    final_rows = [_training_row(row) for row in final_train]
    dev_requests = build_requests(
        development_holdout,
        cfg["generation"]["dev_decode_seeds"],
        request_order_seed=int(cfg["generation"]["request_order_seed"]),
        panel="development_holdout",
    )
    confirmation_requests = build_requests(
        confirmation,
        cfg["generation"]["confirmation_decode_seeds"],
        request_order_seed=int(cfg["generation"]["request_order_seed"]),
        panel="confirmation",
    )
    seen_requests = build_requests(
        final_train,
        cfg["generation"]["seen_diagnostic_decode_seeds"],
        request_order_seed=int(cfg["generation"]["request_order_seed"]),
        panel="seen_diagnostic",
    )

    paths = {
        TRAIN_FILE: train_rows,
        FINAL_TRAIN_FILE: final_rows,
        DEV_REQUEST_FILE: dev_requests,
        CONFIRMATION_REQUEST_FILE: confirmation_requests,
        SEEN_REQUEST_FILE: seen_requests,
    }
    for name, rows in paths.items():
        write_jsonl(output / name, rows)
    receipt = {
        "schema_version": 1,
        "protocol_id": cfg["protocol_id"],
        "scientific_contract_sha256": scientific_contract_sha256(),
        "unique_semantic_cells": len(cells),
        "split_unique_cells": {
            "development_train": len(development_train),
            "development_holdout": len(development_holdout),
            "final_train": len(final_train),
            "confirmation": len(confirmation),
        },
        "request_rows": {
            "development_holdout": len(dev_requests),
            "confirmation": len(confirmation_requests),
            "seen_diagnostic": len(seen_requests),
        },
        "files": {
            name: {"rows": len(rows), "sha256": sha256_file(output / name)}
            for name, rows in paths.items()
        },
    }
    write_json(output / RECEIPT_FILE, receipt)
    audit_result = audit(output, config_path=config_path)
    return {"output_dir": str(output), "receipt": receipt, "audit": audit_result}


FORBIDDEN_MESSAGE_FRAGMENTS = (
    "target_text",
    "expected_under",
    "root_id",
    "sample_id",
    "edge_id",
    "edge_kind",
    "development_train",
    "development_holdout",
    "confirmation",
)


def _audit_messages(row: Mapping[str, Any]) -> None:
    messages = row.get("messages")
    if not isinstance(messages, list) or [item.get("role") for item in messages] != [
        "system",
        "user",
    ]:
        raise ContractError("messages must contain exactly system then user")
    text = canonical_json(messages)
    if any(fragment in text for fragment in FORBIDDEN_MESSAGE_FRAGMENTS):
        raise ContractError("model messages contain a private or split field")
    if sha256_text(text) != row.get("messages_sha256"):
        raise ContractError("messages_sha256 mismatch")


def _semantic_key_from_request(row: Mapping[str, Any]) -> tuple[str, ...]:
    return semantic_key(
        {
            "state": row["state"],
            "action": row["action"],
            "supplied_rule": row["supplied_rule"],
        }
    )


def _audit_request_panel(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_rows: int,
    expected_unique_cells: int,
    expected_seeds: Sequence[int],
    panel: str,
) -> set[tuple[str, ...]]:
    if len(rows) != expected_rows:
        raise ContractError(f"{panel} row count differs: {len(rows)} != {expected_rows}")
    unique_by(rows, "request_id", label=panel)
    grouped: dict[tuple[str, ...], set[int]] = {}
    for row in rows:
        if row.get("panel") != panel:
            raise ContractError(f"request has wrong panel: {row.get('panel')}")
        _audit_messages(row)
        key = _semantic_key_from_request(row)
        grouped.setdefault(key, set()).add(int(row["request_seed"]))
    if len(grouped) != expected_unique_cells:
        raise ContractError(f"{panel} unique semantic count differs")
    expected_seed_set = {int(seed) for seed in expected_seeds}
    if any(seeds != expected_seed_set for seeds in grouped.values()):
        raise ContractError(f"{panel} decode seed coverage differs by semantic cell")
    return set(grouped)


def audit_request_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    panel: str,
    config: Mapping[str, Any] | None = None,
) -> set[tuple[str, ...]]:
    cfg = load_config() if config is None else config
    registered = {
        "development_holdout": (
            12,
            4,
            cfg["generation"]["dev_decode_seeds"],
        ),
        "confirmation": (
            48,
            16,
            cfg["generation"]["confirmation_decode_seeds"],
        ),
        "seen_diagnostic": (
            16,
            16,
            cfg["generation"]["seen_diagnostic_decode_seeds"],
        ),
    }
    if panel not in registered:
        raise ContractError(f"unsupported request panel: {panel}")
    expected_rows, expected_cells, seeds = registered[panel]
    keys = _audit_request_panel(
        rows,
        expected_rows=expected_rows,
        expected_unique_cells=expected_cells,
        expected_seeds=seeds,
        panel=panel,
    )

    cells = enumerate_cells(cfg)
    if panel == "development_holdout":
        panel_cells = split_cells(cells, "development_holdout")
    elif panel == "confirmation":
        panel_cells = split_cells(cells, "confirmation")
    else:
        panel_cells = split_cells(cells, "development_train") + split_cells(
            cells, "development_holdout"
        )
    expected_rows_value = build_requests(
        panel_cells,
        seeds,
        request_order_seed=int(cfg["generation"]["request_order_seed"]),
        panel=panel,
    )
    expected_by_id = {str(row["request_id"]): row for row in expected_rows_value}
    actual_by_id = {str(row["request_id"]): dict(row) for row in rows}
    if actual_by_id != expected_by_id:
        raise ContractError(f"{panel} requests differ from the registered canonical panel")

    if panel != "confirmation":
        if any(field in row for row in rows for field in ("edge_id", "edge_kind", "edge_endpoint")):
            raise ContractError(f"{panel} must not contain confirmation edge metadata")
        return keys

    edge_rows: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for row in rows:
        if set(("edge_id", "edge_kind", "edge_endpoint")) - set(row):
            raise ContractError("confirmation request is missing causal edge metadata")
        edge_rows.setdefault((str(row["edge_id"]), int(row["request_seed"])), []).append(row)
    if len({edge_id for edge_id, _ in edge_rows}) != 8:
        raise ContractError("confirmation must contain eight unique causal edges")
    if len(edge_rows) != 24:
        raise ContractError("confirmation must contain eight edges for each of three seeds")
    for (edge_id, _), pair in edge_rows.items():
        if len(pair) != 2:
            raise ContractError(f"causal edge {edge_id} does not contain two endpoints")
        left, right = pair
        if left["edge_kind"] != right["edge_kind"]:
            raise ContractError(f"causal edge {edge_id} changes edge kind")
        if left["state"] != right["state"] or left["action"] != right["action"]:
            raise ContractError(f"causal edge {edge_id} changes state or action")
        left_target = apply_rule(left["state"], left["supplied_rule"])
        right_target = apply_rule(right["state"], right["supplied_rule"])
        if left_target == right_target:
            raise ContractError(f"causal edge {edge_id} does not change consequence")
        changed_fields = [
            field
            for field in ("switch_mapping", "door_response")
            if left["supplied_rule"][field] != right["supplied_rule"][field]
        ]
        expected_field = "switch_mapping" if left["edge_kind"] == "mapping" else "door_response"
        if changed_fields != [expected_field]:
            raise ContractError(f"causal edge {edge_id} changes the wrong rule field")
        if left["edge_endpoint"] == right["edge_endpoint"]:
            raise ContractError(f"causal edge {edge_id} repeats an endpoint")
    return keys


def audit_training_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    config: Mapping[str, Any] | None = None,
) -> set[tuple[str, ...]]:
    """Require the actual training artifact to equal the registered canonical split."""

    cfg = load_config() if config is None else config
    expected_rows = registered_training_rows(mode=mode, config=cfg)
    unique_by(rows, "semantic_id", label=f"{mode} training")
    expected_by_id = {str(row["semantic_id"]): row for row in expected_rows}
    actual_by_id = {str(row.get("semantic_id")): dict(row) for row in rows}
    if actual_by_id != expected_by_id:
        raise ContractError(f"{mode} training data differ from the registered canonical split")
    return {
        semantic_key(json.loads(row["messages"][1]["content"]))
        for row in expected_rows
    }


def registered_training_rows(
    *, mode: str, config: Mapping[str, Any] | None = None
) -> list[dict[str, Any]]:
    cfg = load_config() if config is None else config
    cells = enumerate_cells(cfg)
    if mode == "tuning":
        expected_cells = split_cells(cells, "development_train")
    elif mode == "final":
        expected_cells = split_cells(cells, "development_train") + split_cells(
            cells, "development_holdout"
        )
    else:
        raise ContractError("training mode must be tuning or final")
    return [_training_row(row) for row in expected_cells]


def canonical_training_sha256(
    *, mode: str, config: Mapping[str, Any] | None = None
) -> str:
    rows = registered_training_rows(mode=mode, config=config)
    return sha256_text("".join(canonical_json(row) + "\n" for row in rows))


def audit(
    data_dir: str | Path, config_path: str | Path | None = None
) -> dict[str, Any]:
    cfg = load_config(config_path)
    root = Path(data_dir)
    train = read_jsonl(root / TRAIN_FILE)
    final_train = read_jsonl(root / FINAL_TRAIN_FILE)
    dev = read_jsonl(root / DEV_REQUEST_FILE)
    confirmation = read_jsonl(root / CONFIRMATION_REQUEST_FILE)
    seen = read_jsonl(root / SEEN_REQUEST_FILE)

    for rows, expected, label in (
        (train, 12, "development_train"),
        (final_train, 16, "final_train"),
    ):
        if len(rows) != expected:
            raise ContractError(f"{label} must contain {expected} rows")
        unique_by(rows, "semantic_id", label=label)
        for row in rows:
            _audit_messages(row)
            user_payload = json.loads(row["messages"][1]["content"])
            expected_target = serialize_doors(
                apply_rule(user_payload["state"], user_payload["supplied_rule"])
            )
            if row.get("target_text") != expected_target:
                raise ContractError(f"{label} target differs from executor")

    dev_keys = audit_request_rows(dev, panel="development_holdout", config=cfg)
    confirmation_keys = audit_request_rows(confirmation, panel="confirmation", config=cfg)
    seen_keys = audit_request_rows(seen, panel="seen_diagnostic", config=cfg)
    train_keys = {
        semantic_key(json.loads(row["messages"][1]["content"]))
        for row in train
    }
    final_keys = {
        semantic_key(json.loads(row["messages"][1]["content"]))
        for row in final_train
    }
    if train_keys & dev_keys or final_keys & confirmation_keys or dev_keys & confirmation_keys:
        raise ContractError("train/dev/confirmation semantic keys overlap")
    if seen_keys != final_keys or final_keys != train_keys | dev_keys:
        raise ContractError("final_train must equal development train plus holdout")
    if len(train_keys | dev_keys | confirmation_keys) != 32:
        raise ContractError("split union does not cover exactly 32 semantic cells")

    return {
        "protocol_id": cfg["protocol_id"],
        "scientific_contract_sha256": scientific_contract_sha256(),
        "audit": "PASS",
        "unique_semantic_cells": 32,
        "split_unique_cells": {"train": 12, "dev": 4, "final_train": 16, "confirmation": 16},
        "request_rows": {"dev": 12, "confirmation": 48, "seen": 16},
        "unique_causal_edges": 8,
        "performance_gate": None,
    }


def expected_answer_for_request(row: Mapping[str, Any]) -> str:
    return serialize_doors(apply_rule(row["state"], row["supplied_rule"]))
