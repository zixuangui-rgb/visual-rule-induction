from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .common import ContractError, canonical_json, package_root, read_json, sha256_text


REGISTERED_SCIENTIFIC_CONTRACT_SHA256 = (
    "ae57bc816cd844bdf52e387ac1c201b0597ed0e43f6e549a8911e6ddcf9f257c"
)


def config_path(base: str | Path | None = None) -> Path:
    if base is None:
        return package_root() / "config" / "experiment.json"
    path = Path(base)
    return path if path.is_file() else path / "config" / "experiment.json"


def load_config(base: str | Path | None = None) -> dict[str, Any]:
    path = config_path(base)
    value = read_json(path)
    if not isinstance(value, dict):
        raise ContractError("experiment config must be one JSON object")
    validate_config(value)
    prompt_path = path.parent.parent / "prompts" / "apply_rule.txt"
    if not prompt_path.is_file():
        raise ContractError(f"missing prompt: {prompt_path}")
    actual_contract = sha256_text(
        canonical_json(value) + "\0" + prompt_path.read_text(encoding="utf-8").strip()
    )
    if actual_contract != REGISTERED_SCIENTIFIC_CONTRACT_SHA256:
        raise ContractError(
            "experiment config or prompt differs from the registered v1 scientific contract"
        )
    return value


def scientific_contract_sha256() -> str:
    return REGISTERED_SCIENTIFIC_CONTRACT_SHA256


def _require(mapping: Mapping[str, Any], field: str) -> Any:
    if field not in mapping:
        raise ContractError(f"missing config field: {field}")
    return mapping[field]


def validate_config(config: Mapping[str, Any]) -> None:
    if _require(config, "schema_version") != 1:
        raise ContractError("unsupported config schema_version")
    if _require(config, "protocol_id") != "switchdoor-rule-to-next-state-lora-v1":
        raise ContractError("unexpected protocol_id")

    domain = _require(config, "domain")
    if not isinstance(domain, Mapping):
        raise ContractError("domain must be an object")
    expected_domain = {
        "switch_values": ["red", "blue"],
        "door_values": ["closed", "open"],
        "switch_mapping_values": ["same_color", "cross_color"],
        "door_response_values": ["open_only", "toggle"],
        "action": "INTERACT",
        "door_pattern_order": ["00", "01", "10", "11"],
    }
    for field, expected in expected_domain.items():
        if domain.get(field) != expected:
            raise ContractError(f"domain.{field} differs from the registered contract")

    data = _require(config, "data")
    if not isinstance(data, Mapping):
        raise ContractError("data must be an object")
    counts = (
        int(data["development_train"]["unique_cells"]),
        int(data["development_holdout"]["unique_cells"]),
        int(data["confirmation"]["unique_cells"]),
    )
    if counts != (12, 4, 16) or int(data["unique_semantic_cells"]) != 32:
        raise ContractError("registered semantic cell counts must be 12/4/16 of 32")
    if int(data["final_train"]["unique_cells"]) != 16:
        raise ContractError("final_train must contain 16 unique cells")
    if len(data["development_holdout"]["cases"]) != 4:
        raise ContractError("development_holdout must register four cases")

    training = _require(config, "training")
    if not isinstance(training, Mapping):
        raise ContractError("training must be an object")
    if int(training["lora_alpha"]) != 2 * int(training["lora_rank"]):
        raise ContractError("LoRA alpha must equal two times rank")
    if training["tuning"]["candidate_epochs"] != [10, 20, 40]:
        raise ContractError("candidate epochs must remain 10/20/40")
    if len(set(training["final_seeds"])) != 3:
        raise ContractError("exactly three unique final training seeds are required")
    if int(training["global_effective_batch"]) != 4:
        raise ContractError("global effective batch must remain four")

    evaluation = _require(config, "evaluation")
    if evaluation.get("performance_gate") is not None:
        raise ContractError("this experiment must not define a performance gate")
    if evaluation.get("confidence_interval") is not None:
        raise ContractError("finite-panel experiment must not register a CI")
    if int(evaluation["confirmation_requests_per_model_state"]) != 48:
        raise ContractError("confirmation denominator per model state must be 48")
    if int(evaluation["main_confirmation_request_total"]) != 192:
        raise ContractError("main confirmation total must be 192")


def prompt_text(base: str | Path | None = None) -> str:
    root = package_root() if base is None else Path(base)
    if root.is_file():
        root = root.parent.parent
    path = root / "prompts" / "apply_rule.txt"
    if not path.is_file():
        raise ContractError(f"missing prompt: {path}")
    return path.read_text(encoding="utf-8").strip()
