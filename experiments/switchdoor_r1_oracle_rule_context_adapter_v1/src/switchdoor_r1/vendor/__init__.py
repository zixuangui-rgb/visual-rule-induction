"""Self-contained compatibility definitions for frozen R1 sources."""

from .j2_predictor import (
    FrameSummaryEncoder,
    J2PredictorConfig,
    NextLatentPredictor,
    predictor_parameter_count,
)

__all__ = [
    "FrameSummaryEncoder",
    "J2PredictorConfig",
    "NextLatentPredictor",
    "predictor_parameter_count",
]
