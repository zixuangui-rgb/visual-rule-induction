"""Structural rule-blind SwitchDoor predictor baseline."""

from .contracts import ContractError, load_config, validate_config
from .scoring import score_rows

__all__ = ["ContractError", "load_config", "score_rows", "validate_config"]
