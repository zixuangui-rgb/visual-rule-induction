from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import DEFAULT_CONFIG, load_config


def load_contracts(
    method_config_path: str | Path = DEFAULT_CONFIG,
) -> tuple[dict[str, Any], dict[str, Any]]:
    method = load_config(method_config_path)
    suite_path = (
        Path(method_config_path).resolve().parent.parent
        / method["shared_suite_contract"]["config_relative_path"]
    )
    try:
        from switchdoor_j6_method_core import load_suite_config
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "install the checked-in switchdoor_j6_method_core package first"
        ) from exc
    suite = load_suite_config(suite_path.resolve())
    if suite.get("protocol_id") != method["shared_suite_contract"]["protocol_id"]:
        raise RuntimeError("method and suite protocol IDs differ")
    return method, suite


def build_paired_projectors(
    *, llm_hidden_size: int, suite_config: dict[str, Any]
) -> tuple[Any, Any]:
    try:
        from switchdoor_j6_method_core import build_global16_projector
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("shared suite core is not installed") from exc
    from .method import Local16SoftGridProjector, copy_paired_initialization

    global16 = build_global16_projector(llm_hidden_size, suite_config)
    projector = suite_config["global16_reference"]
    local16 = Local16SoftGridProjector(
        latent_dim=int(projector["input_dim"]),
        llm_hidden_size=llm_hidden_size,
        soft_tokens_per_frame=int(projector["soft_tokens_per_frame"]),
        attention_heads=int(projector["attention_heads"]),
        mlp_width=int(projector["mlp_width"]),
        dropout=float(projector["dropout"]),
        max_history_frames=int(
            suite_config["data"]["history_contract"]["maximum_frames"]
        ),
    )
    copy_paired_initialization(global16, local16)
    return global16, local16
