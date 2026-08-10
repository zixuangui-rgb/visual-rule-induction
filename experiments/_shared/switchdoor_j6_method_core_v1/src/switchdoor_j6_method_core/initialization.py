from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .contract import EXPECTED_RECIPE_IDS
from .errors import ContractError
from .io import is_sha256, sha256_file, sha256_json

GLOBAL16_RECIPES = (
    "common.global16_reference",
    "j64.multitask_qformer",
    "j65.semantic_embedding",
    "j66.latent_reconstruction",
    "j67.global16_distilled_student",
    "j68.local16_soft_grid",
)


def make_initialization_receipt(
    artifact_path: str | Path, *, kind: str, training_seed: int
) -> dict[str, Any]:
    path = Path(artifact_path)
    if not path.is_file():
        raise ContractError("initialization artifact does not exist")
    if kind == "global16_raw":
        recipes = GLOBAL16_RECIPES
    elif kind == "direct49_raw":
        recipes = ("j67.direct49_teacher",)
    elif kind == "rank16_lora_raw":
        recipes = EXPECTED_RECIPE_IDS
    else:
        raise ContractError("initialization kind is not registered")
    return {
        "schema_version": 1,
        "kind": kind,
        "training_seed": training_seed,
        "artifact_path": str(path.resolve()),
        "artifact_sha256": sha256_file(path),
        "paired_recipes": list(recipes),
    }


def _live_initialization(
    value: Any,
    *,
    seed: int,
    kind: str,
    paired_recipes: tuple[str, ...],
) -> tuple[dict[str, Any], str]:
    if not isinstance(value, Mapping):
        raise ContractError(f"runtime {kind} initialization receipt is required")
    expected_fields = {
        "schema_version",
        "kind",
        "training_seed",
        "artifact_path",
        "artifact_sha256",
        "paired_recipes",
    }
    path = value.get("artifact_path")
    if (
        set(value) != expected_fields
        or value.get("schema_version") != 1
        or value.get("kind") != kind
        or value.get("training_seed") != seed
        or value.get("paired_recipes") != list(paired_recipes)
        or not isinstance(path, str)
        or not path
        or not is_sha256(value.get("artifact_sha256"))
        or not Path(path).is_file()
        or sha256_file(path) != value.get("artifact_sha256")
    ):
        raise ContractError(f"live {kind} initialization artifact differs")
    normalized = dict(value)
    normalized["artifact_path"] = str(Path(path).resolve())
    return normalized, sha256_json(
        {
            "kind": kind,
            "training_seed": seed,
            "artifact_sha256": value["artifact_sha256"],
            "paired_recipes": list(paired_recipes),
        }
    )


def paired_stream_contract(seed: int) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "training_seed": seed,
        "alignment_stream_seed": int(sha256_json([seed, "alignment"])[:15], 16),
        "rule_stream_seed": int(sha256_json([seed, "rule_sft"])[:15], 16),
        "reset_before_alignment": True,
        "reset_before_rule_sft": True,
        "same_rule_dropout_stream_across_recipes": True,
    }


def validate_runtime_initialization(
    runtime: Mapping[str, Any], *, seed: int, recipe_id: str
) -> dict[str, Any]:
    if recipe_id not in EXPECTED_RECIPE_IDS:
        raise ContractError("initialization recipe is not registered")
    raw_kind = "direct49_raw" if recipe_id == "j67.direct49_teacher" else "global16_raw"
    raw_pairing = (
        ("j67.direct49_teacher",)
        if recipe_id == "j67.direct49_teacher"
        else GLOBAL16_RECIPES
    )
    raw, raw_identity = _live_initialization(
        runtime.get("raw_projector_initialization"),
        seed=seed,
        kind=raw_kind,
        paired_recipes=raw_pairing,
    )
    lora, lora_identity = _live_initialization(
        runtime.get("lora_initialization"),
        seed=seed,
        kind="rank16_lora_raw",
        paired_recipes=EXPECTED_RECIPE_IDS,
    )
    stream = runtime.get("paired_stochastic_stream")
    expected_stream = paired_stream_contract(seed)
    if stream != expected_stream:
        raise ContractError("paired stochastic stream contract differs")
    return {
        "raw_receipt": raw,
        "raw_initialization_identity": raw_identity,
        "lora_receipt": lora,
        "lora_initialization_identity": lora_identity,
        "paired_stochastic_stream": expected_stream,
        "paired_stochastic_stream_identity": sha256_json(expected_stream),
    }
