"""Experiment B: rule-conditioned prediction of immediate SwitchDoor consequences.

The module consumes only parsed features obtainable from the current public RGB
observation, the candidate action, and a typed rule supplied by the upstream
belief module.  It deliberately contains no navigation, vision, planner,
episode identity, hidden environment rule, or private trajectory interface.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from dataclasses import asdict, dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

import torch
from switchdoor_three_level.model import Action
from torch import Tensor, nn

from .contracts import DoorEffect, TypedRule
from .parser import ParsedFrame


class SwitchColor(str, Enum):
    NONE = "none"
    RED = "red"
    BLUE = "blue"


Consequence = DoorEffect


SWITCH_COLORS: tuple[SwitchColor, ...] = tuple(SwitchColor)
ACTIONS: tuple[Action, ...] = tuple(Action)
TYPED_RULES: tuple[TypedRule, ...] = (
    TypedRule.SAME_COLOR,
    TypedRule.CROSS_COLOR,
)
CONSEQUENCES: tuple[Consequence, ...] = tuple(Consequence)

_SWITCH_INDEX = {value: index for index, value in enumerate(SWITCH_COLORS)}
_ACTION_INDEX = {value: index for index, value in enumerate(ACTIONS)}
_RULE_INDEX = {value: index for index, value in enumerate(TYPED_RULES)}
_CONSEQUENCE_INDEX = {value: index for index, value in enumerate(CONSEQUENCES)}


@dataclass(frozen=True, slots=True)
class PredictorInput:
    """Exact typed input; all state features must come from public RGB parsing."""

    # Color of the switch under the agent; NONE when the agent is not on one.
    switch_color: SwitchColor
    red_door_open: bool
    blue_door_open: bool
    action: Action
    typed_rule: TypedRule

    def __post_init__(self) -> None:
        if not isinstance(self.switch_color, SwitchColor):
            raise TypeError("switch_color must be a SwitchColor")
        if type(self.red_door_open) is not bool:  # bool, not truthy integers.
            raise TypeError("red_door_open must be a bool")
        if type(self.blue_door_open) is not bool:
            raise TypeError("blue_door_open must be a bool")
        if not isinstance(self.action, Action):
            raise TypeError("action must be an Action")
        if self.typed_rule not in TYPED_RULES:
            raise TypeError("typed_rule must be SAME_COLOR or CROSS_COLOR")

    @classmethod
    def from_values(
        cls,
        *,
        switch_color: str,
        red_door_open: bool,
        blue_door_open: bool,
        action: str,
        typed_rule: str,
    ) -> PredictorInput:
        """Parse an external record and fail closed on unknown enum values."""

        try:
            parsed_switch = SwitchColor(switch_color)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid switch_color: {switch_color!r}") from exc
        try:
            parsed_action = Action(action)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid action: {action!r}") from exc
        try:
            parsed_rule = TypedRule(typed_rule)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid typed_rule: {typed_rule!r}") from exc
        if parsed_rule not in TYPED_RULES:
            raise ValueError(f"invalid typed_rule: {typed_rule!r}")
        return cls(
            switch_color=parsed_switch,
            red_door_open=red_door_open,
            blue_door_open=blue_door_open,
            action=parsed_action,
            typed_rule=parsed_rule,
        )


def predictor_input_from_parsed_frame(
    frame: ParsedFrame,
    *,
    action: Action,
    typed_rule: TypedRule,
) -> PredictorInput:
    """Project only current public-pixel features into Experiment B."""

    if not isinstance(frame, ParsedFrame):
        raise TypeError("frame must be a ParsedFrame produced by the public RGB parser")
    if not isinstance(action, Action):
        raise TypeError("action must be a registered Action")
    if typed_rule not in TYPED_RULES:
        raise ValueError("Experiment B requires a known typed rule")
    switch = frame.layout.spec.switch_at(frame.state.agent)
    return PredictorInput(
        switch_color=SwitchColor.NONE if switch is None else SwitchColor(switch.value),
        red_door_open=frame.state.red_door_open,
        blue_door_open=frame.state.blue_door_open,
        action=action,
        typed_rule=typed_rule,
    )


@dataclass(frozen=True, slots=True)
class SemanticExample:
    inputs: PredictorInput
    target: Consequence

    def __post_init__(self) -> None:
        if not isinstance(self.inputs, PredictorInput):
            raise TypeError("inputs must be a PredictorInput")
        if not isinstance(self.target, Consequence):
            raise TypeError("target must be a Consequence")
        expected = exact_consequence(self.inputs)
        if self.target is not expected:
            raise ValueError(
                f"target {self.target.value} differs from exact semantics {expected.value}"
            )


def exact_consequence(inputs: PredictorInput) -> Consequence:
    """Registered open-only one-step semantics, used as the exact-next control."""

    if not isinstance(inputs, PredictorInput):
        raise TypeError("inputs must be a PredictorInput")
    if inputs.action is not Action.INTERACT or inputs.switch_color is SwitchColor.NONE:
        return Consequence.NO_CHANGE

    if inputs.typed_rule is TypedRule.SAME_COLOR:
        target_color = inputs.switch_color
    elif inputs.switch_color is SwitchColor.RED:
        target_color = SwitchColor.BLUE
    else:
        target_color = SwitchColor.RED

    if target_color is SwitchColor.RED:
        return Consequence.NO_CHANGE if inputs.red_door_open else Consequence.OPEN_RED
    return Consequence.NO_CHANGE if inputs.blue_door_open else Consequence.OPEN_BLUE


def enumerate_semantic_space() -> tuple[SemanticExample, ...]:
    """Enumerate the complete finite input space without reading episode data."""

    rows: list[SemanticExample] = []
    for switch_color in SWITCH_COLORS:
        for red_door_open in (False, True):
            for blue_door_open in (False, True):
                for action in ACTIONS:
                    for typed_rule in TYPED_RULES:
                        inputs = PredictorInput(
                            switch_color=switch_color,
                            red_door_open=red_door_open,
                            blue_door_open=blue_door_open,
                            action=action,
                            typed_rule=typed_rule,
                        )
                        rows.append(
                            SemanticExample(inputs=inputs, target=exact_consequence(inputs))
                        )
    return tuple(rows)


def semantic_space_sha256() -> str:
    """Stable identity of the enumerated scientific input/target contract."""

    records = [
        {
            "switch_color": row.inputs.switch_color.value,
            "red_door_open": row.inputs.red_door_open,
            "blue_door_open": row.inputs.blue_door_open,
            "action": row.inputs.action.value,
            "typed_rule": row.inputs.typed_rule.value,
            "target": row.target.value,
        }
        for row in enumerate_semantic_space()
    ]
    payload = json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def encode_input(inputs: PredictorInput, *, rule_conditioned: bool) -> Tensor:
    """Encode one input using explicit one-hot public features."""

    if not isinstance(inputs, PredictorInput):
        raise TypeError("inputs must be a PredictorInput")
    if type(rule_conditioned) is not bool:
        raise TypeError("rule_conditioned must be a bool")

    # Both arms keep the exact same input width and parameter count.  The blind
    # arm receives the registered all-zero rule channel; removing the channel
    # would create a capacity confound.
    width = len(SWITCH_COLORS) + 2 + len(ACTIONS) + len(TYPED_RULES)
    encoded = torch.zeros(width, dtype=torch.float32)
    cursor = 0
    encoded[cursor + _SWITCH_INDEX[inputs.switch_color]] = 1.0
    cursor += len(SWITCH_COLORS)
    encoded[cursor] = float(inputs.red_door_open)
    encoded[cursor + 1] = float(inputs.blue_door_open)
    cursor += 2
    encoded[cursor + _ACTION_INDEX[inputs.action]] = 1.0
    cursor += len(ACTIONS)
    if rule_conditioned:
        encoded[cursor + _RULE_INDEX[inputs.typed_rule]] = 1.0
    return encoded


def encode_semantic_space(
    *,
    rule_conditioned: bool,
) -> tuple[Tensor, Tensor]:
    rows = enumerate_semantic_space()
    features = torch.stack(
        [encode_input(row.inputs, rule_conditioned=rule_conditioned) for row in rows]
    )
    targets = torch.tensor(
        [_CONSEQUENCE_INDEX[row.target] for row in rows],
        dtype=torch.long,
    )
    return features, targets


@dataclass(frozen=True, slots=True)
class ModelConfig:
    rule_conditioned: bool
    hidden_dim: int = 32

    def __post_init__(self) -> None:
        if type(self.rule_conditioned) is not bool:
            raise TypeError("rule_conditioned must be a bool")
        if isinstance(self.hidden_dim, bool) or not isinstance(self.hidden_dim, int):
            raise TypeError("hidden_dim must be an integer")
        if self.hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")


class ConsequenceMLP(nn.Module):
    """Small MLP over the complete semantic feature vector."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if not isinstance(config, ModelConfig):
            raise TypeError("config must be a ModelConfig")
        self.config = config
        input_dim = len(SWITCH_COLORS) + 2 + len(ACTIONS) + len(TYPED_RULES)
        self.input_dim = input_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, len(CONSEQUENCES)),
        )

    def forward(self, features: Tensor) -> Tensor:
        if not isinstance(features, Tensor):
            raise TypeError("features must be a torch.Tensor")
        if features.ndim not in {1, 2} or features.shape[-1] != self.input_dim:
            raise ValueError(
                f"features must have shape [{self.input_dim}] or [N, {self.input_dim}]"
            )
        if not torch.is_floating_point(features):
            raise TypeError("features must use a floating dtype")
        if not bool(torch.isfinite(features).all()):
            raise ValueError("features must contain only finite values")
        return self.network(features)

    def predict(self, inputs: PredictorInput) -> Consequence:
        features = encode_input(inputs, rule_conditioned=self.config.rule_conditioned)
        self.eval()
        with torch.no_grad():
            prediction = int(self(features).argmax(dim=-1).item())
        return CONSEQUENCES[prediction]


class RuleConditionedMLP(ConsequenceMLP):
    def __init__(self, hidden_dim: int = 32) -> None:
        super().__init__(ModelConfig(rule_conditioned=True, hidden_dim=hidden_dim))


class RuleBlindMLP(ConsequenceMLP):
    def __init__(self, hidden_dim: int = 32) -> None:
        super().__init__(ModelConfig(rule_conditioned=False, hidden_dim=hidden_dim))


class ExactNextControl:
    """Positive control with no learned parameters and no private trajectory access."""

    @staticmethod
    def predict(inputs: PredictorInput) -> Consequence:
        return exact_consequence(inputs)


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    seed: int = 20260826
    epochs: int = 600
    learning_rate: float = 0.03
    weight_decay: float = 0.0
    class_balanced_loss: bool = True

    def __post_init__(self) -> None:
        for name in ("seed", "epochs"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
        if not 0 <= self.seed < 2**63:
            raise ValueError("seed must lie in [0, 2**63)")
        if self.epochs < 1:
            raise ValueError("epochs must be positive")
        for name in ("learning_rate", "weight_decay"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a real number")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative")
        if type(self.class_balanced_loss) is not bool:
            raise TypeError("class_balanced_loss must be a bool")


@dataclass(slots=True)
class TrainingResult:
    model: ConsequenceMLP
    model_config: ModelConfig
    training_config: TrainingConfig
    final_loss: float
    train_accuracy: float
    semantic_space_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.model, ConsequenceMLP):
            raise TypeError("model must be a ConsequenceMLP")
        if not isinstance(self.model_config, ModelConfig):
            raise TypeError("model_config must be a ModelConfig")
        if self.model.config != self.model_config:
            raise ValueError("model and model_config disagree")
        if not isinstance(self.training_config, TrainingConfig):
            raise TypeError("training_config must be a TrainingConfig")
        if not math.isfinite(self.final_loss) or self.final_loss < 0:
            raise ValueError("final_loss must be finite and non-negative")
        if not math.isfinite(self.train_accuracy) or not 0 <= self.train_accuracy <= 1:
            raise ValueError("train_accuracy must lie in [0, 1]")
        if self.semantic_space_sha256 != semantic_space_sha256():
            raise ValueError("semantic_space_sha256 differs from the registered contract")


def _class_weights(targets: Tensor) -> Tensor:
    counts = torch.bincount(targets, minlength=len(CONSEQUENCES)).to(torch.float32)
    if bool((counts == 0).any()):
        raise RuntimeError("semantic space does not cover every consequence class")
    return targets.numel() / (len(CONSEQUENCES) * counts)


def train_mlp(
    model_config: ModelConfig,
    training_config: TrainingConfig | None = None,
) -> TrainingResult:
    """Full-batch, CPU-only deterministic training on the finite semantic space."""

    if not isinstance(model_config, ModelConfig):
        raise TypeError("model_config must be a ModelConfig")
    active_training = TrainingConfig() if training_config is None else training_config
    if not isinstance(active_training, TrainingConfig):
        raise TypeError("training_config must be a TrainingConfig")

    features, targets = encode_semantic_space(rule_conditioned=model_config.rule_conditioned)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(active_training.seed)
        model: ConsequenceMLP
        if model_config.rule_conditioned:
            model = RuleConditionedMLP(model_config.hidden_dim)
        else:
            model = RuleBlindMLP(model_config.hidden_dim)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(active_training.learning_rate),
            weight_decay=float(active_training.weight_decay),
        )
        weight = _class_weights(targets) if active_training.class_balanced_loss else None
        criterion = nn.CrossEntropyLoss(weight=weight)
        model.train()
        loss = torch.tensor(float("nan"))
        for _ in range(active_training.epochs):
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, targets)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("training produced a non-finite loss")
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        predictions = model(features).argmax(dim=-1)
        accuracy = float((predictions == targets).to(torch.float32).mean().item())
    return TrainingResult(
        model=model,
        model_config=model_config,
        training_config=active_training,
        final_loss=float(loss.detach().item()),
        train_accuracy=accuracy,
        semantic_space_sha256=semantic_space_sha256(),
    )


class Predictor(Protocol):
    def predict(self, inputs: PredictorInput) -> Consequence: ...


@dataclass(frozen=True, slots=True)
class RuleFlipAssayResult:
    informative_pairs: int
    predicted_flips: int
    exact_directional_pairs: int
    same_rule_correct: int
    cross_rule_correct: int

    @property
    def passed(self) -> bool:
        return self.exact_directional_pairs == self.informative_pairs


def paired_rule_flip_assay(predictor: Predictor) -> RuleFlipAssayResult:
    """Hold public state/action fixed and flip only the typed candidate rule."""

    if not hasattr(predictor, "predict") or not callable(predictor.predict):
        raise TypeError("predictor must provide predict(PredictorInput)")
    informative_pairs = 0
    predicted_flips = 0
    exact_pairs = 0
    same_correct = 0
    cross_correct = 0
    for switch_color in SWITCH_COLORS:
        for red_door_open in (False, True):
            for blue_door_open in (False, True):
                for action in ACTIONS:
                    same = PredictorInput(
                        switch_color=switch_color,
                        red_door_open=red_door_open,
                        blue_door_open=blue_door_open,
                        action=action,
                        typed_rule=TypedRule.SAME_COLOR,
                    )
                    cross = replace(same, typed_rule=TypedRule.CROSS_COLOR)
                    same_target = exact_consequence(same)
                    cross_target = exact_consequence(cross)
                    if same_target is cross_target:
                        continue
                    informative_pairs += 1
                    same_prediction = predictor.predict(same)
                    cross_prediction = predictor.predict(cross)
                    if not isinstance(same_prediction, Consequence) or not isinstance(
                        cross_prediction, Consequence
                    ):
                        raise TypeError("predictor must return a Consequence")
                    predicted_flips += int(same_prediction is not cross_prediction)
                    same_is_correct = same_prediction is same_target
                    cross_is_correct = cross_prediction is cross_target
                    same_correct += int(same_is_correct)
                    cross_correct += int(cross_is_correct)
                    exact_pairs += int(same_is_correct and cross_is_correct)
    return RuleFlipAssayResult(
        informative_pairs=informative_pairs,
        predicted_flips=predicted_flips,
        exact_directional_pairs=exact_pairs,
        same_rule_correct=same_correct,
        cross_rule_correct=cross_correct,
    )


@dataclass(frozen=True, slots=True)
class RuleInsensitiveAssayResult:
    paired_cells: int
    prediction_consistent_pairs: int
    exact_pairs: int

    @property
    def passed(self) -> bool:
        return self.prediction_consistent_pairs == self.paired_cells


def rule_insensitive_pair_assay(predictor: Predictor) -> RuleInsensitiveAssayResult:
    """Check every rule flip whose registered target should remain unchanged."""

    if not hasattr(predictor, "predict") or not callable(predictor.predict):
        raise TypeError("predictor must provide predict(PredictorInput)")
    pairs = 0
    consistent = 0
    exact = 0
    for switch_color in SWITCH_COLORS:
        for red_door_open in (False, True):
            for blue_door_open in (False, True):
                for action in ACTIONS:
                    same = PredictorInput(
                        switch_color=switch_color,
                        red_door_open=red_door_open,
                        blue_door_open=blue_door_open,
                        action=action,
                        typed_rule=TypedRule.SAME_COLOR,
                    )
                    cross = replace(same, typed_rule=TypedRule.CROSS_COLOR)
                    target = exact_consequence(same)
                    if target is not exact_consequence(cross):
                        continue
                    same_prediction = predictor.predict(same)
                    cross_prediction = predictor.predict(cross)
                    if not isinstance(same_prediction, Consequence) or not isinstance(
                        cross_prediction, Consequence
                    ):
                        raise TypeError("predictor must return a Consequence")
                    pairs += 1
                    consistent += int(same_prediction is cross_prediction)
                    exact += int(same_prediction is target and cross_prediction is target)
    return RuleInsensitiveAssayResult(pairs, consistent, exact)


def finite_table_prediction_rows(predictor: Predictor) -> list[dict[str, Any]]:
    """Return one auditable prediction row for every registered semantic cell."""

    if not hasattr(predictor, "predict") or not callable(predictor.predict):
        raise TypeError("predictor must provide predict(PredictorInput)")
    rows: list[dict[str, Any]] = []
    for index, example in enumerate(enumerate_semantic_space()):
        prediction = predictor.predict(example.inputs)
        if not isinstance(prediction, Consequence):
            raise TypeError("predictor must return a Consequence")
        rows.append(
            {
                "cell_id": f"b{index:03d}",
                "switch_color": example.inputs.switch_color.value,
                "red_door_open": example.inputs.red_door_open,
                "blue_door_open": example.inputs.blue_door_open,
                "action": example.inputs.action.value,
                "typed_rule": example.inputs.typed_rule.value,
                "target": example.target.value,
                "prediction": prediction.value,
                "correct": prediction is example.target,
            }
        )
    if len(rows) != 120 or len({row["cell_id"] for row in rows}) != 120:
        raise RuntimeError("Experiment B finite-table denominator did not close")
    return rows


CHECKPOINT_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class CheckpointInfo:
    checkpoint_sha256: str
    semantic_space_sha256: str
    model_config: ModelConfig
    training_config: TrainingConfig
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class LoadedCheckpoint:
    model: ConsequenceMLP
    info: CheckpointInfo


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    raw = {} if metadata is None else metadata
    if not isinstance(raw, dict) or any(not isinstance(key, str) for key in raw):
        raise TypeError("metadata must be a string-keyed dictionary")
    try:
        return json.loads(json.dumps(raw, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("metadata must contain only finite JSON values") from exc


def save_checkpoint(
    path: str | Path,
    result: TrainingResult,
    *,
    metadata: dict[str, Any] | None = None,
) -> CheckpointInfo:
    if not isinstance(result, TrainingResult):
        raise TypeError("result must be a TrainingResult")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    clean_metadata = _json_metadata(metadata)
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model_config": asdict(result.model_config),
        "training_config": asdict(result.training_config),
        "semantic_space_sha256": result.semantic_space_sha256,
        "metadata": clean_metadata,
        "state_dict": result.model.state_dict(),
    }
    torch.save(payload, destination)
    return CheckpointInfo(
        checkpoint_sha256=_file_sha256(destination),
        semantic_space_sha256=result.semantic_space_sha256,
        model_config=result.model_config,
        training_config=result.training_config,
        metadata=clean_metadata,
    )


def load_checkpoint(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
) -> LoadedCheckpoint:
    source = Path(path)
    actual_sha256 = _file_sha256(source)
    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
            raise ValueError("expected_sha256 must be a 64-character hex digest")
        if not _sha256_matches(actual_sha256, expected_sha256.lower()):
            raise ValueError("checkpoint SHA-256 mismatch")

    payload = torch.load(source, map_location="cpu", weights_only=True)
    required = {
        "schema_version",
        "model_config",
        "training_config",
        "semantic_space_sha256",
        "metadata",
        "state_dict",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("checkpoint has missing or extra fields")
    if payload["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("checkpoint schema version changed")
    if payload["semantic_space_sha256"] != semantic_space_sha256():
        raise ValueError("checkpoint semantic-space identity mismatch")
    try:
        model_config = ModelConfig(**payload["model_config"])
        training_config = TrainingConfig(**payload["training_config"])
    except (TypeError, ValueError) as exc:
        raise ValueError("checkpoint configuration is invalid") from exc
    metadata = _json_metadata(payload["metadata"])
    model: ConsequenceMLP
    if model_config.rule_conditioned:
        model = RuleConditionedMLP(model_config.hidden_dim)
    else:
        model = RuleBlindMLP(model_config.hidden_dim)
    try:
        model.load_state_dict(payload["state_dict"], strict=True)
    except (RuntimeError, TypeError) as exc:
        raise ValueError("checkpoint state_dict is incompatible") from exc
    model.eval()
    return LoadedCheckpoint(
        model=model,
        info=CheckpointInfo(
            checkpoint_sha256=actual_sha256,
            semantic_space_sha256=payload["semantic_space_sha256"],
            model_config=model_config,
            training_config=training_config,
            metadata=metadata,
        ),
    )


def _sha256_matches(left: str, right: str) -> bool:
    """Constant-time digest comparison without accepting non-hex input silently."""

    try:
        left_bytes = bytes.fromhex(left)
        right_bytes = bytes.fromhex(right)
    except ValueError as exc:
        raise ValueError("SHA-256 values must be hexadecimal") from exc
    return hmac.compare_digest(left_bytes, right_bytes)


__all__ = [
    "ACTIONS",
    "CONSEQUENCES",
    "TYPED_RULES",
    "Action",
    "CheckpointInfo",
    "Consequence",
    "ConsequenceMLP",
    "ExactNextControl",
    "LoadedCheckpoint",
    "ModelConfig",
    "PredictorInput",
    "RuleBlindMLP",
    "RuleConditionedMLP",
    "RuleFlipAssayResult",
    "SemanticExample",
    "SwitchColor",
    "TrainingConfig",
    "TrainingResult",
    "TypedRule",
    "encode_input",
    "encode_semantic_space",
    "enumerate_semantic_space",
    "exact_consequence",
    "load_checkpoint",
    "paired_rule_flip_assay",
    "save_checkpoint",
    "semantic_space_sha256",
    "train_mlp",
]
