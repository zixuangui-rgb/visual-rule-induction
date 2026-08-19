"""Fixed-budget R1 training and adapter-only checkpoint receipts."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from .adapter import (
    EXPECTED_ADAPTER_PARAMETERS,
    AdapterContractError,
    RuleConditionedPrediction,
    RuleContextAdapter,
    adapter_parameter_count,
    build_adapter,
    predict_rule_conditioned,
    predict_rule_conditioned_delta,
)
from .config import (
    ADAPTER_SEEDS,
    ARMS,
    PREDICTOR_LINEAGES,
    scientific_config_sha256,
    validate_config,
)
from .contracts import canonical_json_bytes, read_json, sha256_bytes
from .losses import ZERO_ENERGY_EPSILON, LossContractError, R1LossTerms, compute_r1_loss
from .query_only import expand_query_only_context, prepare_query_only_context
from .schedules import (
    NO_REPLACEMENT_PASSES,
    OPTIMIZER_UPDATES,
    ROOTS_PER_UPDATE,
    ShuffledRuleSchedule,
    TrainingRunSpec,
    build_root_schedule,
    build_training_plan,
    load_shuffled_rule_schedule,
    rule_codes_for_arm,
    schedule_root_counts,
    validate_shuffled_rule_schedule,
)
from .sources import (
    COMPATIBLE_SOURCE_PAIRS,
    R1_PROTOCOL_ID,
    BoundPredictor,
    assert_frozen,
    sha256_file,
    source_file_identities,
    state_dict_sha256,
)
from .vendor.j2_predictor import LATENT_DIM, LATENT_TOKENS

ROWS_PER_ROOT = 32
LEARNING_RATE = 1.0e-3
WEIGHT_DECAY = 0.0
CLIP_GRAD_NORM = 1.0
SCHEDULER = "none"
CHECKPOINT_SCHEMA_VERSION = 1
COLLECTION_SCHEMA_VERSION = 1
TRAIN_FEATURE_RECEIPT_FIELD = "train_feature_cache_receipt"
TRAINING_SEMANTIC_SOURCE_FILES = (
    "adapter.py",
    "cli.py",
    "config.py",
    "contracts.py",
    "data.py",
    "environment.py",
    "features.py",
    "losses.py",
    "query_only.py",
    "rule_api.py",
    "schedules.py",
    "splits.py",
    "training.py",
)
ALGORITHMIC_TRAINING_FAILURE = "algorithmic_training_failure"
FAILURE_GRADIENTS_MISSING_OR_NONFINITE = "adapter_gradients_missing_or_non_finite"
FAILURE_GRADIENT_NORM_NONFINITE = "adapter_gradient_norm_non_finite"
FAILURE_PARAMETERS_NONFINITE = "adapter_parameters_non_finite_after_optimizer_step"
FAILURE_CONDITIONED_PREDICTION_NONFINITE = "adapter_conditioned_prediction_non_finite"
FAILURE_LOSS_NONFINITE = "r1_loss_non_finite"
ALGORITHMIC_FAILURE_REASONS = frozenset(
    {
        FAILURE_GRADIENTS_MISSING_OR_NONFINITE,
        FAILURE_GRADIENT_NORM_NONFINITE,
        FAILURE_PARAMETERS_NONFINITE,
        FAILURE_CONDITIONED_PREDICTION_NONFINITE,
        FAILURE_LOSS_NONFINITE,
    }
)


class TrainingContractError(RuntimeError):
    """A fixed R1 training or checkpoint contract was violated."""


@dataclass(frozen=True)
class TrainingBatch:
    """One or more complete roots after frozen latent materialization."""

    row_root_ids: tuple[str, ...]
    current_latent: torch.Tensor
    target_latent: torch.Tensor
    action: torch.Tensor
    gold_rule_index: torch.Tensor
    row_factor: torch.Tensor
    counterfactual_pairs: torch.Tensor
    counterfactual_pair_factor: torch.Tensor
    neutral_pairs: torch.Tensor
    neutral_mask: torch.Tensor
    absolute_mask: torch.Tensor | None = None

    def to(self, device: str | torch.device) -> TrainingBatch:
        return TrainingBatch(
            row_root_ids=self.row_root_ids,
            current_latent=self.current_latent.to(device),
            target_latent=self.target_latent.to(device),
            action=self.action.to(device),
            gold_rule_index=self.gold_rule_index.to(device),
            row_factor=self.row_factor.to(device),
            counterfactual_pairs=self.counterfactual_pairs.to(device),
            counterfactual_pair_factor=self.counterfactual_pair_factor.to(device),
            neutral_pairs=self.neutral_pairs.to(device),
            neutral_mask=self.neutral_mask.to(device),
            absolute_mask=(None if self.absolute_mask is None else self.absolute_mask.to(device)),
        )

    def validate(
        self,
        *,
        expected_root_ids: Sequence[str],
        rows_per_root: int = ROWS_PER_ROOT,
        expected_cache_dtype: torch.dtype = torch.float16,
    ) -> None:
        rows = len(self.row_root_ids)
        expected = tuple(str(root_id) for root_id in expected_root_ids)
        if len(expected) == 0 or len(set(expected)) != len(expected):
            raise TrainingContractError("expected batch roots must be unique")
        counts = Counter(self.row_root_ids)
        if set(counts) != set(expected):
            raise TrainingContractError("materialized batch root IDs differ")
        if set(counts.values()) != {int(rows_per_root)}:
            raise TrainingContractError(f"each materialized root must contain {rows_per_root} rows")
        if rows != len(expected) * rows_per_root:
            raise TrainingContractError("materialized batch row count differs")
        expected_latent_shape = (rows, LATENT_TOKENS, LATENT_DIM)
        if tuple(self.current_latent.shape) != expected_latent_shape:
            raise TrainingContractError("current latent shape differs")
        if tuple(self.target_latent.shape) != expected_latent_shape:
            raise TrainingContractError("target latent shape differs")
        if (
            self.current_latent.dtype != expected_cache_dtype
            or self.target_latent.dtype != expected_cache_dtype
        ):
            raise TrainingContractError(f"cached latent dtype must be {expected_cache_dtype}")
        if tuple(self.action.shape) != (rows,):
            raise TrainingContractError("action shape differs")
        if self.action.dtype == torch.bool or self.action.is_floating_point():
            raise TrainingContractError("action must use an integer dtype")
        if bool(((self.action < 0) | (self.action > 4)).any()):
            raise TrainingContractError("action is outside the five-action vocabulary")
        if tuple(self.gold_rule_index.shape) != (rows,):
            raise TrainingContractError("gold rule index shape differs")
        if (
            self.gold_rule_index.dtype == torch.bool
            or self.gold_rule_index.is_floating_point()
            or bool(((self.gold_rule_index < 0) | (self.gold_rule_index > 3)).any())
        ):
            raise TrainingContractError("gold rule index is outside C0-C3")
        if tuple(self.row_factor.shape) != (rows,):
            raise TrainingContractError("row factor shape differs")
        if self.row_factor.dtype == torch.bool or self.row_factor.is_floating_point():
            raise TrainingContractError("row factor must use an integer dtype")
        if bool(((self.row_factor < 0) | (self.row_factor > 2)).any()):
            raise TrainingContractError("row factor is outside mapping/response/neutral")
        if tuple(self.neutral_mask.shape) != (rows,):
            raise TrainingContractError("neutral mask shape differs")
        if self.neutral_mask.dtype != torch.bool:
            raise TrainingContractError("neutral mask must be boolean")
        if not torch.equal(self.neutral_mask, self.row_factor.eq(2)):
            raise TrainingContractError("neutral mask/row factor differ")
        if tuple(self.counterfactual_pair_factor.shape) != (self.counterfactual_pairs.shape[0],):
            raise TrainingContractError("counterfactual pair factor shape differs")
        if (
            self.counterfactual_pair_factor.dtype == torch.bool
            or self.counterfactual_pair_factor.is_floating_point()
            or bool(
                (
                    (self.counterfactual_pair_factor < 0) | (self.counterfactual_pair_factor > 1)
                ).any()
            )
        ):
            raise TrainingContractError("counterfactual pair factor must encode mapping/response")
        if self.absolute_mask is not None and (
            tuple(self.absolute_mask.shape) != (rows,) or self.absolute_mask.dtype != torch.bool
        ):
            raise TrainingContractError("absolute mask must be bool [N]")
        tensors = (
            self.current_latent,
            self.target_latent,
            self.action,
            self.gold_rule_index,
            self.row_factor,
            self.counterfactual_pairs,
            self.counterfactual_pair_factor,
            self.neutral_pairs,
            self.neutral_mask,
        )
        if self.absolute_mask is not None:
            tensors = (*tensors, self.absolute_mask)
        if len({value.device for value in tensors}) != 1:
            raise TrainingContractError("batch tensors are on different devices")
        if not bool(torch.isfinite(self.current_latent).all()):
            raise TrainingContractError("current latent is non-finite")
        if not bool(torch.isfinite(self.target_latent).all()):
            raise TrainingContractError("target latent is non-finite")

    def root_index(self) -> torch.Tensor:
        mapping: dict[str, int] = {}
        values: list[int] = []
        for root_id in self.row_root_ids:
            if root_id not in mapping:
                mapping[root_id] = len(mapping)
            values.append(mapping[root_id])
        return torch.as_tensor(
            values,
            dtype=torch.long,
            device=self.current_latent.device,
        )


BatchProvider = Callable[[tuple[str, ...]], TrainingBatch]


@dataclass(frozen=True)
class TrainingResult:
    adapter: RuleContextAdapter
    receipt: Mapping[str, Any]
    checkpoint_path: str
    checkpoint_sha256: str


@dataclass(frozen=True)
class LoadedAdapterCheckpoint:
    adapter: RuleContextAdapter
    receipt: Mapping[str, Any]
    source_identities: Mapping[str, Any]
    checkpoint_sha256: str


def _require_sha256(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise TrainingContractError(f"{label} must be a lowercase SHA-256")
    return value


def _validate_factory_identity(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TrainingContractError(f"train feature-cache {label} identity is missing")
    result = dict(value)
    supplied = _require_sha256(
        result.pop("identity_sha256", None),
        label=f"train feature-cache {label} identity digest",
    )
    observed = sha256_bytes(canonical_json_bytes(result))
    if supplied != observed:
        raise TrainingContractError(f"train feature-cache {label} identity digest differs")
    result["identity_sha256"] = supplied
    return result


def _validate_feature_source_grid(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {"predictors", "probes"}:
        raise TrainingContractError("train feature-cache frozen source grid differs")
    result = dict(value)
    expected = {
        "predictors": ("j2f_predictor", PREDICTOR_LINEAGES),
        "probes": (
            "j3_probe_head",
            tuple(probe_seed for _, probe_seed in COMPATIBLE_SOURCE_PAIRS),
        ),
    }
    for group, (source_type, seeds) in expected.items():
        sources = result.get(group)
        if not isinstance(sources, Mapping) or set(sources) != {str(seed) for seed in seeds}:
            raise TrainingContractError(f"train feature-cache {group} grid differs")
        for seed in seeds:
            identity = sources[str(seed)]
            if not isinstance(identity, Mapping):
                raise TrainingContractError(f"train feature-cache {group} identity is invalid")
            if (
                identity.get("source_type") != source_type
                or identity.get("seed") != seed
                or isinstance(identity.get("parameter_count"), bool)
                or not isinstance(identity.get("parameter_count"), int)
                or identity["parameter_count"] <= 0
                or not isinstance(identity.get("metadata"), Mapping)
            ):
                raise TrainingContractError(f"train feature-cache {group} identity differs")
            _require_sha256(
                identity.get("checkpoint_sha256"),
                label=f"train feature-cache {group} checkpoint",
            )
            _require_sha256(
                identity.get("state_sha256"),
                label=f"train feature-cache {group} state",
            )
    canonical_json_bytes(result)
    return result


def _validate_stored_train_feature_receipt(value: Any) -> dict[str, Any]:
    """Validate the path-independent FeatureStore identity stored in checkpoints."""

    if not isinstance(value, Mapping):
        raise TrainingContractError("checkpoint lacks train feature-cache receipt")
    result = dict(value)
    if "receipt_path" in result:
        raise TrainingContractError("stored train feature-cache identity contains a runtime path")
    required = {
        "schema_version": 1,
        "protocol_id": R1_PROTOCOL_ID,
        "split": "train",
        "roots": 4096,
        "symbolic_rows": 4096 * ROWS_PER_ROOT,
        "feature_rows": 4096 * ROWS_PER_ROOT * len(PREDICTOR_LINEAGES),
    }
    for key, expected in required.items():
        if result.get(key) != expected:
            raise TrainingContractError(f"train feature-cache receipt differs at {key}")
    for key in (
        "receipt_sha256",
        "scientific_config_sha256",
        "root_manifest_sha256",
        "context_manifest_sha256",
        "frame_manifest_sha256",
        "feature_manifest_sha256",
    ):
        _require_sha256(result.get(key), label=f"train feature-cache {key}")
    feature_path = result.get("feature_manifest_path")
    if not isinstance(feature_path, str) or not feature_path:
        raise TrainingContractError("train feature-cache feature manifest path is invalid")
    result["renderer_identity"] = _validate_factory_identity(
        result.get("renderer_identity"), label="renderer"
    )
    result["encoder_identity"] = _validate_factory_identity(
        result.get("encoder_identity"), label="encoder"
    )
    result["source_identities"] = _validate_feature_source_grid(result.get("source_identities"))
    canonical_json_bytes(result)
    return result


def _bind_train_feature_receipt(
    value: Mapping[str, Any],
    *,
    scientific_config: Mapping[str, Any],
    scientific_config_digest: str,
    bound_predictor: BoundPredictor,
) -> dict[str, Any]:
    """Verify a live train FeatureStore receipt and return its stable identity."""

    receipt_path_value = value.get("receipt_path")
    if not isinstance(receipt_path_value, str) or not receipt_path_value:
        raise TrainingContractError("train FeatureStore receipt path is missing")
    receipt_path = Path(receipt_path_value).expanduser().resolve()
    if not receipt_path.is_file():
        raise TrainingContractError("train FeatureStore receipt artifact is missing")
    receipt_sha256 = _require_sha256(
        value.get("receipt_sha256"), label="train FeatureStore receipt"
    )
    if sha256_file(receipt_path) != receipt_sha256:
        raise TrainingContractError("train FeatureStore receipt artifact identity differs")
    raw = read_json(receipt_path)
    if not isinstance(raw, Mapping):
        raise TrainingContractError("train FeatureStore receipt artifact must be an object")
    supplied_raw = dict(value)
    supplied_raw.pop("receipt_path", None)
    supplied_raw.pop("receipt_sha256", None)
    if supplied_raw != dict(raw):
        raise TrainingContractError("train FeatureStore receipt/artifact content differs")
    stable = _validate_stored_train_feature_receipt({**dict(raw), "receipt_sha256": receipt_sha256})
    if stable["scientific_config_sha256"] != scientific_config_digest:
        raise TrainingContractError("train feature-cache scientific config differs")

    encoder_config = scientific_config["source_bindings"]["encoder"]
    renderer = stable["renderer_identity"]
    encoder = stable["encoder_identity"]
    renderer_expected = {
        "visual_condition_id": encoder_config["visual_condition_id"],
        "profile": encoder_config["renderer_profile"],
        "resolution": encoder_config["render_resolution"],
    }
    encoder_expected = {
        "source_commit": encoder_config["source_commit"],
        "checkpoint_sha256": encoder_config["checkpoint_sha256"],
        "checkpoint_key": encoder_config["checkpoint_key"],
        "output_shape": encoder_config["pooled_feature_shape"],
        "cache_dtype": encoder_config["cache_dtype"],
        "scoring_dtype": encoder_config["scoring_dtype"],
    }
    for key, expected in renderer_expected.items():
        if renderer.get(key) != expected:
            raise TrainingContractError(f"train feature-cache renderer differs at {key}")
    for key, expected in encoder_expected.items():
        if encoder.get(key) != expected:
            raise TrainingContractError(f"train feature-cache encoder differs at {key}")

    source_config = scientific_config["source_bindings"]
    source_grid = stable["source_identities"]
    for group, config_key in (
        ("predictors", "predictor_lineages"),
        ("probes", "decoder_heads"),
    ):
        registered = {
            str(row["seed"]): row["checkpoint_sha256"] for row in source_config[config_key]
        }
        observed = source_grid[group]
        if set(observed) != set(registered) or any(
            observed[seed].get("checkpoint_sha256") != digest for seed, digest in registered.items()
        ):
            raise TrainingContractError(f"train feature-cache {group} checkpoints differ")
    current_predictor = source_grid["predictors"].get(str(bound_predictor.identity.seed))
    if current_predictor != bound_predictor.identity.to_dict():
        raise TrainingContractError("train feature-cache/runtime Predictor identity differs")

    if receipt_path.parent.name != "audits" or receipt_path.parent.parent.name != "data":
        raise TrainingContractError("train FeatureStore receipt is outside the data audit layout")
    data_root = receipt_path.parent.parent
    experiment_root = data_root.parent
    feature_manifest_path = (experiment_root / stable["feature_manifest_path"]).resolve()
    try:
        feature_manifest_path.relative_to(experiment_root)
    except ValueError as exc:
        raise TrainingContractError("train feature manifest escaped the experiment root") from exc
    manifest_paths = {
        "root_manifest_sha256": data_root / "roots" / "train.jsonl",
        "context_manifest_sha256": data_root / "contexts" / "train.jsonl",
        "frame_manifest_sha256": data_root / "frames" / "train.jsonl",
        "feature_manifest_sha256": feature_manifest_path,
    }
    for key, path in manifest_paths.items():
        if not path.is_file() or sha256_file(path) != stable[key]:
            raise TrainingContractError(f"train FeatureStore artifact differs at {key}")
    return stable


def validate_training_recipe(config: Mapping[str, Any]) -> str:
    """Bind the executable training constants to the scientific config."""

    validate_config(config)
    training = config["training"]
    data = config["data"]
    adapter = config["adapter"]
    loss = config["loss"]
    source = config["source_bindings"]["encoder"]
    checks = (
        (tuple(training["arms"]) == ARMS, "training arms"),
        (tuple(training["adapter_seeds"]) == ADAPTER_SEEDS, "adapter seeds"),
        (
            tuple(training["predictor_lineages"]) == PREDICTOR_LINEAGES,
            "Predictor lineages",
        ),
        (training["instances"] == 45, "training instance count"),
        (training["optimizer"] == "AdamW", "optimizer"),
        (training["learning_rate"] == LEARNING_RATE, "learning rate"),
        (training["weight_decay"] == WEIGHT_DECAY, "weight decay"),
        (training["gradient_clip_norm"] == CLIP_GRAD_NORM, "gradient clip"),
        (training["scheduler"] == SCHEDULER, "scheduler"),
        (training["dropout"] == 0.0, "dropout"),
        (training["optimizer_updates"] == OPTIMIZER_UPDATES, "optimizer updates"),
        (
            training["complete_roots_per_update"] == ROOTS_PER_UPDATE,
            "roots per update",
        ),
        (
            training["without_replacement_passes"] == NO_REPLACEMENT_PASSES,
            "no-replacement passes",
        ),
        (data["splits"]["train"]["root_count"] == 4096, "train root count"),
        (data["rows_per_root"] == ROWS_PER_ROOT, "rows per root"),
        (adapter["parameter_count"] == EXPECTED_ADAPTER_PARAMETERS, "adapter size"),
        (
            loss["relative_mse_denominator_epsilon"] == ZERO_ENERGY_EPSILON,
            "loss epsilon",
        ),
        (source["renderer_profile"] == "salient", "renderer profile"),
        (source["render_resolution"] == 896, "render resolution"),
        (source["cache_dtype"] == "float16", "feature cache dtype"),
        (source["scoring_dtype"] == "float32", "loss/scoring dtype"),
    )
    failed = [label for condition, label in checks if not condition]
    if failed:
        raise TrainingContractError(f"scientific config/training implementation differ: {failed}")
    return scientific_config_sha256(config)


def _predictor_device(bound: BoundPredictor) -> torch.device:
    try:
        return next(bound.model.parameters()).device
    except StopIteration as exc:
        raise TrainingContractError("bound Predictor has no parameters") from exc


def _source_receipt(bound: BoundPredictor) -> dict[str, Any]:
    package = Path(__file__).resolve().parent
    identities = source_file_identities(
        tuple(package / name for name in TRAINING_SEMANTIC_SOURCE_FILES)
    )
    return {
        "predictor": bound.identity.to_dict(),
        "source_files": identities,
    }


def compute_training_batch_loss(
    *,
    predictor: Any,
    adapter: RuleContextAdapter,
    h_null_singleton: torch.Tensor,
    residual_scale: float,
    batch: TrainingBatch,
    arm: str,
    shuffled_schedule: ShuffledRuleSchedule | None,
    expected_root_ids: Sequence[str],
    rows_per_root: int = ROWS_PER_ROOT,
    expected_cache_dtype: torch.dtype = torch.float16,
    zero_energy_epsilon: float = ZERO_ENERGY_EPSILON,
) -> R1LossTerms:
    """Public feature-batch forward/loss entry point used by train and smoke."""

    batch.validate(
        expected_root_ids=expected_root_ids,
        rows_per_root=rows_per_root,
        expected_cache_dtype=expected_cache_dtype,
    )
    if float(residual_scale) <= 0 or not math.isfinite(float(residual_scale)):
        raise TrainingContractError("residual scale must be finite and positive")
    rows = batch.current_latent.shape[0]
    h_null = expand_query_only_context(h_null_singleton, rows)
    code = rule_codes_for_arm(
        batch.gold_rule_index,
        batch.row_root_ids,
        arm=arm,
        shuffled=shuffled_schedule,
        dtype=h_null.dtype,
    )
    valid_rule = torch.ones(rows, dtype=torch.bool, device=h_null.device)
    # Keep P0 on the same autograd kernel path as the conditioned call. Some
    # torch Transformer fast paths differ by tiny round-off under no_grad,
    # which would make a mathematically exact MOVE bypass look non-identical.
    base_context = h_null.detach().clone().requires_grad_(True)
    base_delta = predictor.predict_normalized_delta(
        base_context,
        batch.current_latent,
        batch.action,
    ).detach()
    if not bool(torch.isfinite(base_delta).all()):
        raise TrainingContractError("frozen Predictor base normalized delta is non-finite")
    predicted_delta = predict_rule_conditioned_delta(
        predictor,
        adapter,
        h_null=h_null,
        current=batch.current_latent,
        action=batch.action,
        rule_code=code,
        valid_rule=valid_rule,
        allow_blind_code=arm == "rule_blind_capacity",
    )
    move = batch.action.ne(4)
    if bool(move.any()) and not torch.equal(
        predicted_delta[move],
        base_delta[move],
    ):
        raise TrainingContractError("MOVE prediction does not exactly bypass Adapter")
    target_delta = (batch.target_latent.float() - batch.current_latent.float()) / float(
        residual_scale
    )
    return compute_r1_loss(
        predicted_delta,
        target_delta,
        base_delta,
        root_index=batch.root_index(),
        row_factor=batch.row_factor,
        counterfactual_pairs=batch.counterfactual_pairs,
        counterfactual_pair_factor=batch.counterfactual_pair_factor,
        neutral_pairs=batch.neutral_pairs,
        neutral_mask=batch.neutral_mask,
        absolute_mask=batch.absolute_mask,
        zero_energy_epsilon=zero_energy_epsilon,
    )


def _adapter_gradients_finite(adapter: RuleContextAdapter) -> bool:
    parameters = tuple(adapter.parameters())
    gradients = tuple(parameter.grad for parameter in parameters)
    return bool(parameters) and all(
        gradient is not None and bool(torch.isfinite(gradient).all()) for gradient in gradients
    )


def _adapter_parameters_finite(adapter: RuleContextAdapter) -> bool:
    return all(bool(torch.isfinite(parameter).all()) for parameter in adapter.parameters())


def _clone_adapter_state(adapter: RuleContextAdapter) -> dict[str, torch.Tensor]:
    if not _adapter_parameters_finite(adapter):
        raise TrainingContractError("cannot snapshot a non-finite adapter")
    return {key: value.detach().cpu().clone() for key, value in adapter.state_dict().items()}


def _build_training_receipt(
    *,
    config_sha256: str,
    run: TrainingRunSpec,
    microbatch_roots: int,
    initial_adapter_state: str,
    final_adapter_state: str,
    schedule: Any,
    train_root_ids: Sequence[str],
    shuffled_schedule: ShuffledRuleSchedule,
    shuffled_schedule_file_sha256: str,
    query_receipt: Mapping[str, Any],
    source_identities: Mapping[str, Any],
    train_feature_receipt: Mapping[str, Any],
    loss_curve: Sequence[Mapping[str, float | int]],
    status: str,
    fixed_final: bool,
    completed_updates: int,
    failure_reason: str | None = None,
    failure_update: int | None = None,
) -> dict[str, Any]:
    receipt: dict[str, Any] = {
        "schema_version": 1,
        "protocol_id": R1_PROTOCOL_ID,
        "scientific_config_sha256": config_sha256,
        "status": status,
        "run": asdict(run),
        "fixed_final": fixed_final,
        "completed_updates": completed_updates,
        "optimizer": {
            "name": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "clip_grad_norm": CLIP_GRAD_NORM,
            "scheduler": SCHEDULER,
            "updates": OPTIMIZER_UPDATES,
            "roots_per_update": ROOTS_PER_UPDATE,
            "microbatch_roots": microbatch_roots,
            "no_replacement_passes": NO_REPLACEMENT_PASSES,
        },
        "loss": {
            "formula": "L_abs+L_cf+0.25*(0.5*L_neutral_pair+0.5*L_neutral_base)",
            "zero_energy_epsilon": ZERO_ENERGY_EPSILON,
            "space": "normalized_delta",
        },
        "adapter": {
            "architecture": "Linear(4,32)-GELU-Linear(32,128)",
            "parameter_count": EXPECTED_ADAPTER_PARAMETERS,
            "output_zero_initialized": True,
            "dropout": 0.0,
            "initial_state_sha256": initial_adapter_state,
            "final_state_sha256": final_adapter_state,
        },
        "schedule": {
            "sha256": schedule.sha256,
            "updates": len(schedule.batches),
            "root_count": len(train_root_ids),
            "root_use_count": NO_REPLACEMENT_PASSES,
        },
        "shuffled_rule_schedule": {
            "seed": shuffled_schedule.seed,
            "sha256": shuffled_schedule.sha256,
            "artifact_file_sha256": shuffled_schedule_file_sha256,
            "global_contingency": shuffled_schedule.contingency,
            "global_mi_nats": shuffled_schedule.mutual_information_nats,
            "conditional_contingency": shuffled_schedule.conditional_contingency,
            "conditional_mi_nats": shuffled_schedule.conditional_mutual_information_nats,
        },
        "query_only": dict(query_receipt),
        "source_identities": dict(source_identities),
        TRAIN_FEATURE_RECEIPT_FIELD: dict(train_feature_receipt),
        "loss_curve": [dict(row) for row in loss_curve],
    }
    if status == ALGORITHMIC_TRAINING_FAILURE:
        receipt["failure_reason"] = failure_reason
        receipt["failure_update"] = failure_update
    _validate_training_outcome_receipt(receipt)
    return receipt


def _validate_training_outcome_receipt(receipt: Mapping[str, Any]) -> str:
    """Validate the mutually exclusive complete/fixed-denominator failure outcomes."""

    status = receipt.get("status")
    if status not in {"complete", ALGORITHMIC_TRAINING_FAILURE}:
        raise TrainingContractError("adapter checkpoint training status differs")
    optimizer = receipt.get("optimizer")
    if not isinstance(optimizer, Mapping) or optimizer.get("updates") != OPTIMIZER_UPDATES:
        raise TrainingContractError("adapter checkpoint planned update count differs")
    completed = receipt.get("completed_updates")
    if isinstance(completed, bool) or not isinstance(completed, int):
        raise TrainingContractError("adapter checkpoint completed update count is invalid")
    curve = receipt.get("loss_curve")
    if not isinstance(curve, list) or len(curve) != completed:
        raise TrainingContractError("adapter checkpoint loss curve/update count differs")
    for index, row in enumerate(curve, start=1):
        if not isinstance(row, Mapping) or row.get("update") != index:
            raise TrainingContractError("adapter checkpoint loss curve order differs")
    adapter = receipt.get("adapter")
    if not isinstance(adapter, Mapping):
        raise TrainingContractError("adapter checkpoint adapter receipt is invalid")
    if adapter.get("parameter_count") != EXPECTED_ADAPTER_PARAMETERS:
        raise TrainingContractError("adapter checkpoint parameter count differs")
    _require_sha256(adapter.get("initial_state_sha256"), label="initial adapter state")
    _require_sha256(adapter.get("final_state_sha256"), label="final adapter state")

    if status == "complete":
        if receipt.get("fixed_final") is not True or completed != OPTIMIZER_UPDATES:
            raise TrainingContractError("complete adapter checkpoint is not fixed-final")
        if "failure_reason" in receipt or "failure_update" in receipt:
            raise TrainingContractError("complete adapter checkpoint contains failure fields")
        return status

    failure_reason = receipt.get("failure_reason")
    failure_update = receipt.get("failure_update")
    if receipt.get("fixed_final") is not False:
        raise TrainingContractError("algorithmic failure checkpoint is marked fixed-final")
    if failure_reason not in ALGORITHMIC_FAILURE_REASONS:
        raise TrainingContractError("algorithmic failure reason is not registered")
    if (
        isinstance(failure_update, bool)
        or not isinstance(failure_update, int)
        or failure_update != completed + 1
        or failure_update < 1
        or failure_update > OPTIMIZER_UPDATES
    ):
        raise TrainingContractError("algorithmic failure update/progress differs")
    return status


def _validate_run_receipt(value: Any) -> TrainingRunSpec:
    if not isinstance(value, Mapping) or set(value) != {
        "lineage_seed",
        "adapter_seed",
        "arm",
    }:
        raise TrainingContractError("adapter checkpoint run identity fields differ")
    lineage_seed = value.get("lineage_seed")
    adapter_seed = value.get("adapter_seed")
    arm = value.get("arm")
    if (
        isinstance(lineage_seed, bool)
        or not isinstance(lineage_seed, int)
        or isinstance(adapter_seed, bool)
        or not isinstance(adapter_seed, int)
        or not isinstance(arm, str)
    ):
        raise TrainingContractError("adapter checkpoint run identity types differ")
    run = TrainingRunSpec(
        lineage_seed=lineage_seed,
        adapter_seed=adapter_seed,
        arm=arm,
    )
    if run not in build_training_plan() or dict(value) != asdict(run):
        raise TrainingContractError("adapter checkpoint run is unregistered")
    return run


def train_job(
    *,
    scientific_config: Mapping[str, Any],
    bound_predictor: BoundPredictor,
    feature_cache_receipt: Mapping[str, Any],
    run: TrainingRunSpec,
    train_root_ids: Sequence[str],
    root_to_stratum: Mapping[str, str],
    shuffled_schedule_path: str | Path,
    shuffled_schedule_file_sha256: str,
    batch_provider: BatchProvider,
    checkpoint_path: str | Path,
    microbatch_roots: int = ROOTS_PER_UPDATE,
) -> TrainingResult:
    """Train one job to fixed-final or freeze its registered algorithmic failure."""

    config_sha256 = validate_training_recipe(scientific_config)
    train_feature_receipt = _bind_train_feature_receipt(
        feature_cache_receipt,
        scientific_config=scientific_config,
        scientific_config_digest=config_sha256,
        bound_predictor=bound_predictor,
    )
    if run not in build_training_plan():
        raise TrainingContractError("run is outside the registered 45-job plan")
    if run.lineage_seed != bound_predictor.identity.seed:
        raise TrainingContractError("run/Predictor lineage mismatch")
    if microbatch_roots <= 0 or ROOTS_PER_UPDATE % microbatch_roots:
        raise TrainingContractError("microbatch roots must divide 32")
    device = _predictor_device(bound_predictor)
    predictor = bound_predictor.model
    predictor_state_before = bound_predictor.identity.state_sha256
    assert_frozen(predictor, expected_state_sha256=predictor_state_before)
    schedule = build_root_schedule(train_root_ids, adapter_seed=run.adapter_seed)
    schedule_root_counts(schedule)
    shuffled_schedule = load_shuffled_rule_schedule(
        shuffled_schedule_path,
        expected_file_sha256=shuffled_schedule_file_sha256,
    )
    validate_shuffled_rule_schedule(
        shuffled_schedule,
        root_ids=train_root_ids,
        root_to_stratum=root_to_stratum,
    )
    adapter = build_adapter(run.adapter_seed, device=device).train()
    initial_adapter_state = state_dict_sha256(adapter)
    h_null, query_receipt = prepare_query_only_context(predictor, batch_size=1)
    optimizer = torch.optim.AdamW(
        adapter.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    loss_curve: list[dict[str, float | int]] = []
    source_identities = _source_receipt(bound_predictor)

    def finish_algorithmic_failure(
        *,
        reason: str,
        failure_update: int,
        restore_state: Mapping[str, torch.Tensor] | None = None,
    ) -> TrainingResult:
        if restore_state is not None:
            incompatible = adapter.load_state_dict(restore_state, strict=True)
            if incompatible.missing_keys or incompatible.unexpected_keys:
                raise TrainingContractError("finite adapter recovery did not strict-load")
        if not _adapter_parameters_finite(adapter):
            raise TrainingContractError("algorithmic failure adapter recovery is non-finite")
        assert_frozen(predictor, expected_state_sha256=predictor_state_before)
        final_adapter_state = state_dict_sha256(adapter)
        receipt = _build_training_receipt(
            config_sha256=config_sha256,
            run=run,
            microbatch_roots=microbatch_roots,
            initial_adapter_state=initial_adapter_state,
            final_adapter_state=final_adapter_state,
            schedule=schedule,
            train_root_ids=train_root_ids,
            shuffled_schedule=shuffled_schedule,
            shuffled_schedule_file_sha256=shuffled_schedule_file_sha256,
            query_receipt=query_receipt.to_dict(),
            source_identities=source_identities,
            train_feature_receipt=train_feature_receipt,
            loss_curve=loss_curve,
            status=ALGORITHMIC_TRAINING_FAILURE,
            fixed_final=False,
            completed_updates=len(loss_curve),
            failure_reason=reason,
            failure_update=failure_update,
        )
        saved_path, checkpoint_hash = save_adapter_checkpoint(
            checkpoint_path,
            adapter=adapter,
            receipt=receipt,
            source_identities=source_identities,
        )
        return TrainingResult(
            adapter=adapter.eval(),
            receipt=receipt,
            checkpoint_path=str(saved_path),
            checkpoint_sha256=checkpoint_hash,
        )

    for update in schedule.batches:
        optimizer.zero_grad(set_to_none=True)
        aggregate = {
            "total": 0.0,
            "absolute": 0.0,
            "counterfactual": 0.0,
            "neutral_pair": 0.0,
            "neutral_base": 0.0,
        }
        for start in range(0, ROOTS_PER_UPDATE, microbatch_roots):
            roots = update.root_ids[start : start + microbatch_roots]
            batch = batch_provider(tuple(roots)).to(device)
            try:
                terms = compute_training_batch_loss(
                    predictor=predictor,
                    adapter=adapter,
                    h_null_singleton=h_null,
                    residual_scale=bound_predictor.residual_scale,
                    batch=batch,
                    arm=run.arm,
                    shuffled_schedule=shuffled_schedule,
                    expected_root_ids=roots,
                )
            except AdapterContractError as exc:
                if str(exc) != "Predictor normalized delta is non-finite":
                    raise
                return finish_algorithmic_failure(
                    reason=FAILURE_CONDITIONED_PREDICTION_NONFINITE,
                    failure_update=update.update_index + 1,
                )
            except LossContractError as exc:
                if str(exc) != "R1 total loss is non-finite":
                    raise
                return finish_algorithmic_failure(
                    reason=FAILURE_LOSS_NONFINITE,
                    failure_update=update.update_index + 1,
                )
            if not all(
                bool(torch.isfinite(value))
                for value in (
                    terms.total,
                    terms.absolute,
                    terms.counterfactual,
                    terms.neutral_pair,
                    terms.neutral_base,
                )
            ):
                return finish_algorithmic_failure(
                    reason=FAILURE_LOSS_NONFINITE,
                    failure_update=update.update_index + 1,
                )
            fraction = len(roots) / ROOTS_PER_UPDATE
            (terms.total * fraction).backward()
            detached = terms.detached()
            for key in aggregate:
                aggregate[key] += detached[key] * fraction
        failure_update = update.update_index + 1
        if not _adapter_gradients_finite(adapter):
            return finish_algorithmic_failure(
                reason=FAILURE_GRADIENTS_MISSING_OR_NONFINITE,
                failure_update=failure_update,
            )
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            adapter.parameters(),
            CLIP_GRAD_NORM,
        )
        if not bool(torch.isfinite(gradient_norm)):
            return finish_algorithmic_failure(
                reason=FAILURE_GRADIENT_NORM_NONFINITE,
                failure_update=failure_update,
            )
        assert_frozen(predictor)
        finite_state_before_step = _clone_adapter_state(adapter)
        optimizer.step()
        if not _adapter_parameters_finite(adapter):
            return finish_algorithmic_failure(
                reason=FAILURE_PARAMETERS_NONFINITE,
                failure_update=failure_update,
                restore_state=finite_state_before_step,
            )
        loss_curve.append(
            {
                "update": update.update_index + 1,
                "pass": update.pass_index + 1,
                **aggregate,
                "gradient_norm_before_clip": float(gradient_norm.detach().cpu()),
            }
        )

    if len(loss_curve) != OPTIMIZER_UPDATES:
        raise TrainingContractError("fixed-final update count differs")
    assert_frozen(predictor, expected_state_sha256=predictor_state_before)
    final_adapter_state = state_dict_sha256(adapter)
    receipt = _build_training_receipt(
        config_sha256=config_sha256,
        run=run,
        microbatch_roots=microbatch_roots,
        initial_adapter_state=initial_adapter_state,
        final_adapter_state=final_adapter_state,
        schedule=schedule,
        train_root_ids=train_root_ids,
        shuffled_schedule=shuffled_schedule,
        shuffled_schedule_file_sha256=shuffled_schedule_file_sha256,
        query_receipt=query_receipt.to_dict(),
        source_identities=source_identities,
        train_feature_receipt=train_feature_receipt,
        loss_curve=loss_curve,
        status="complete",
        fixed_final=True,
        completed_updates=OPTIMIZER_UPDATES,
    )
    saved_path, checkpoint_hash = save_adapter_checkpoint(
        checkpoint_path,
        adapter=adapter,
        receipt=receipt,
        source_identities=source_identities,
    )
    return TrainingResult(
        adapter=adapter.eval(),
        receipt=receipt,
        checkpoint_path=str(saved_path),
        checkpoint_sha256=checkpoint_hash,
    )


def save_adapter_checkpoint(
    path: str | Path,
    *,
    adapter: RuleContextAdapter,
    receipt: Mapping[str, Any],
    source_identities: Mapping[str, Any],
) -> tuple[Path, str]:
    """Write an adapter-only checkpoint; frozen P0/probe weights are forbidden."""

    if adapter_parameter_count(adapter) != EXPECTED_ADAPTER_PARAMETERS:
        raise TrainingContractError("adapter parameter count differs at save")
    _validate_training_outcome_receipt(receipt)
    if not _adapter_parameters_finite(adapter):
        raise TrainingContractError("adapter checkpoint state is non-finite at save")
    expected_state = receipt.get("adapter", {}).get("final_state_sha256")
    if expected_state != state_dict_sha256(adapter):
        raise TrainingContractError("receipt/final adapter identity differs")
    if receipt.get("source_identities") != source_identities:
        raise TrainingContractError("receipt/top-level source identities differ")
    train_feature_receipt = _validate_stored_train_feature_receipt(
        receipt.get(TRAIN_FEATURE_RECEIPT_FIELD)
    )
    if train_feature_receipt["scientific_config_sha256"] != receipt.get("scientific_config_sha256"):
        raise TrainingContractError("checkpoint feature/config identity differs")
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "adapter_state_dict": {
            key: value.detach().cpu().clone() for key, value in adapter.state_dict().items()
        },
        "receipt": dict(receipt),
        "source_identities": dict(source_identities),
    }
    target = Path(path).expanduser().resolve()
    if target.exists():
        raise TrainingContractError(f"terminal checkpoint already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    if temporary.exists():
        raise TrainingContractError(f"checkpoint temporary path exists: {temporary}")
    torch.save(payload, temporary)
    temporary.replace(target)
    return target, sha256_file(target)


def load_adapter_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    expected_sha256: str | None = None,
    expected_scientific_config_sha256: str | None = None,
) -> LoadedAdapterCheckpoint:
    target = Path(path).expanduser().resolve()
    if not target.is_file():
        raise TrainingContractError(f"adapter checkpoint is missing: {target}")
    observed_sha256 = sha256_file(target)
    if expected_sha256 is not None and observed_sha256 != expected_sha256:
        raise TrainingContractError("adapter checkpoint identity differs")
    payload = torch.load(target, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping) or set(payload) != {
        "schema_version",
        "adapter_state_dict",
        "receipt",
        "source_identities",
    }:
        raise TrainingContractError("adapter checkpoint fields differ")
    if payload["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        raise TrainingContractError("adapter checkpoint schema differs")
    receipt = payload["receipt"]
    source_identities = payload["source_identities"]
    if not isinstance(receipt, Mapping) or not isinstance(source_identities, Mapping):
        raise TrainingContractError("adapter checkpoint receipt fields are invalid")
    if receipt.get("protocol_id") != R1_PROTOCOL_ID:
        raise TrainingContractError("adapter checkpoint protocol differs")
    _validate_training_outcome_receipt(receipt)
    config_sha256 = receipt.get("scientific_config_sha256")
    if not isinstance(config_sha256, str) or len(config_sha256) != 64:
        raise TrainingContractError("adapter checkpoint config identity is invalid")
    if (
        expected_scientific_config_sha256 is not None
        and config_sha256 != expected_scientific_config_sha256
    ):
        raise TrainingContractError("adapter checkpoint scientific config differs")
    if receipt.get("source_identities") != source_identities:
        raise TrainingContractError("checkpoint source identity copies differ")
    train_feature_receipt = _validate_stored_train_feature_receipt(
        receipt.get(TRAIN_FEATURE_RECEIPT_FIELD)
    )
    if train_feature_receipt["scientific_config_sha256"] != config_sha256:
        raise TrainingContractError("checkpoint feature/config identity differs")
    run = _validate_run_receipt(receipt.get("run"))
    adapter = build_adapter(run.adapter_seed, device=device)
    state = payload["adapter_state_dict"]
    if not isinstance(state, Mapping):
        raise TrainingContractError("adapter state_dict is invalid")
    incompatible = adapter.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise TrainingContractError("adapter checkpoint did not strict-load")
    if not _adapter_parameters_finite(adapter):
        raise TrainingContractError("loaded adapter checkpoint is non-finite")
    final_state = receipt.get("adapter", {}).get("final_state_sha256")
    if final_state != state_dict_sha256(adapter):
        raise TrainingContractError("loaded adapter state identity differs")
    adapter.eval()
    return LoadedAdapterCheckpoint(
        adapter=adapter,
        receipt=receipt,
        source_identities=source_identities,
        checkpoint_sha256=observed_sha256,
    )


def _assert_checkpoint_predictor_match(
    checkpoint: LoadedAdapterCheckpoint,
    bound_predictor: BoundPredictor,
) -> None:
    run = checkpoint.receipt.get("run", {})
    if run.get("lineage_seed") != bound_predictor.identity.seed:
        raise TrainingContractError("checkpoint/Predictor lineage differs")
    registered = checkpoint.source_identities.get("predictor")
    if registered != bound_predictor.identity.to_dict():
        raise TrainingContractError("checkpoint/Predictor source identity differs")
    if checkpoint.source_identities != _source_receipt(bound_predictor):
        raise TrainingContractError("checkpoint/runtime source file identity differs")
    assert_frozen(
        bound_predictor.model,
        expected_state_sha256=bound_predictor.identity.state_sha256,
    )


def load_bound_adapter_checkpoint(
    path: str | Path,
    *,
    bound_predictor: BoundPredictor,
    scientific_config: Mapping[str, Any],
    expected_checkpoint_sha256: str | None = None,
) -> LoadedAdapterCheckpoint:
    """Strict-load one adapter once for repeated cached-row evaluation."""

    config_sha256 = validate_training_recipe(scientific_config)
    loaded = load_adapter_checkpoint(
        path,
        device=_predictor_device(bound_predictor),
        expected_sha256=expected_checkpoint_sha256,
        expected_scientific_config_sha256=config_sha256,
    )
    _assert_checkpoint_predictor_match(loaded, bound_predictor)
    return loaded


def predict_checkpoint_rows(
    checkpoint_path: str | Path,
    *,
    bound_predictor: BoundPredictor,
    scientific_config: Mapping[str, Any],
    current_latent: torch.Tensor,
    action: torch.Tensor,
    rule_code: torch.Tensor,
    valid_rule: torch.Tensor,
    expected_checkpoint_sha256: str | None = None,
) -> tuple[RuleConditionedPrediction, Mapping[str, Any]]:
    """Narrow evaluation API for cached rows: checkpoint → delta and next latent."""

    device = _predictor_device(bound_predictor)
    loaded = load_bound_adapter_checkpoint(
        checkpoint_path,
        bound_predictor=bound_predictor,
        scientific_config=scientific_config,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
    )
    if loaded.receipt.get("status") == ALGORITHMIC_TRAINING_FAILURE:
        raise TrainingContractError(
            "algorithmic-failure checkpoint has no prediction surface; "
            "score its registered run as model_failure in the fixed denominator"
        )
    current = current_latent.to(device)
    actions = action.to(device)
    code = rule_code.to(device)
    valid = valid_rule.to(device)
    h_null_singleton, _ = prepare_query_only_context(
        bound_predictor.model,
        batch_size=1,
    )
    h_null = expand_query_only_context(h_null_singleton, current.shape[0])
    with torch.no_grad():
        prediction = predict_rule_conditioned(
            bound_predictor.model,
            loaded.adapter,
            h_null=h_null,
            current=current,
            action=actions,
            rule_code=code,
            valid_rule=valid,
            residual_scale=bound_predictor.residual_scale,
            allow_blind_code=(loaded.receipt.get("run", {}).get("arm") == "rule_blind_capacity"),
        )
    return prediction, loaded.receipt


def collect_training_collection(
    checkpoint_paths: Sequence[str | Path],
) -> dict[str, Any]:
    """Collect one terminal checkpoint for every job on the fixed denominator."""

    expected = {row.run_id: row for row in build_training_plan()}
    entries: dict[str, Any] = {}
    feature_receipts: dict[str, dict[str, Any]] = {}
    for path in checkpoint_paths:
        loaded = load_adapter_checkpoint(path)
        run = _validate_run_receipt(loaded.receipt.get("run"))
        if run.run_id not in expected or expected[run.run_id] != run:
            raise TrainingContractError("collection contains an unregistered run")
        if run.run_id in entries:
            raise TrainingContractError("collection contains a duplicate run")
        predictor_identity = loaded.source_identities.get("predictor")
        source_files = loaded.source_identities.get("source_files")
        if (
            not isinstance(predictor_identity, Mapping)
            or predictor_identity.get("seed") != run.lineage_seed
            or predictor_identity.get("source_type") != "j2f_predictor"
            or not isinstance(source_files, Mapping)
            or not source_files
        ):
            raise TrainingContractError("collection source/run identity differs")
        optimizer = loaded.receipt.get("optimizer", {})
        status = _validate_training_outcome_receipt(loaded.receipt)
        if (
            optimizer.get("updates") != OPTIMIZER_UPDATES
            or optimizer.get("learning_rate") != LEARNING_RATE
            or optimizer.get("weight_decay") != WEIGHT_DECAY
            or optimizer.get("clip_grad_norm") != CLIP_GRAD_NORM
            or optimizer.get("scheduler") != SCHEDULER
        ):
            raise TrainingContractError("collection optimizer contract differs")
        adapter_receipt = loaded.receipt.get("adapter", {})
        schedule_receipt = loaded.receipt.get("schedule", {})
        shuffled_receipt = loaded.receipt.get("shuffled_rule_schedule", {})
        if (
            adapter_receipt.get("parameter_count") != EXPECTED_ADAPTER_PARAMETERS
            or not isinstance(adapter_receipt.get("initial_state_sha256"), str)
            or not isinstance(schedule_receipt.get("sha256"), str)
            or not isinstance(shuffled_receipt.get("sha256"), str)
            or not isinstance(
                shuffled_receipt.get("artifact_file_sha256"),
                str,
            )
        ):
            raise TrainingContractError("collection scientific receipt is incomplete")
        train_feature_receipt = _validate_stored_train_feature_receipt(
            loaded.receipt.get(TRAIN_FEATURE_RECEIPT_FIELD)
        )
        feature_receipts[run.run_id] = train_feature_receipt
        entries[run.run_id] = {
            "path": str(Path(path).expanduser().resolve()),
            "checkpoint_sha256": loaded.checkpoint_sha256,
            "adapter_state_sha256": loaded.receipt["adapter"]["final_state_sha256"],
            "adapter_initial_state_sha256": adapter_receipt["initial_state_sha256"],
            "root_schedule_sha256": schedule_receipt["sha256"],
            "shuffled_schedule_sha256": shuffled_receipt["sha256"],
            "shuffled_schedule_file_sha256": shuffled_receipt["artifact_file_sha256"],
            "run": asdict(run),
            "status": status,
            "fixed_final": loaded.receipt["fixed_final"],
            "completed_updates": loaded.receipt["completed_updates"],
            "failure_reason": loaded.receipt.get("failure_reason"),
            "failure_update": loaded.receipt.get("failure_update"),
            "scientific_config_sha256": loaded.receipt["scientific_config_sha256"],
            "train_feature_cache_receipt_sha256": train_feature_receipt["receipt_sha256"],
            "source_identities": loaded.source_identities,
        }
    if set(entries) != set(expected):
        missing = sorted(set(expected) - set(entries))
        raise TrainingContractError(
            f"training collection is incomplete; missing {len(missing)} runs"
        )
    for adapter_seed in sorted({row.adapter_seed for row in expected.values()}):
        paired = [
            value for value in entries.values() if value["run"]["adapter_seed"] == adapter_seed
        ]
        if len({value["adapter_initial_state_sha256"] for value in paired}) != 1:
            raise TrainingContractError("paired arms do not share initialization")
        if len({value["root_schedule_sha256"] for value in paired}) != 1:
            raise TrainingContractError("paired arms do not share root order")
    if len({value["shuffled_schedule_sha256"] for value in entries.values()}) != 1:
        raise TrainingContractError("collection uses multiple shuffled schedules")
    if len({value["shuffled_schedule_file_sha256"] for value in entries.values()}) != 1:
        raise TrainingContractError("collection uses multiple shuffled artifacts")
    source_file_receipts = {
        json.dumps(
            value["source_identities"]["source_files"],
            sort_keys=True,
            separators=(",", ":"),
        )
        for value in entries.values()
    }
    if len(source_file_receipts) != 1:
        raise TrainingContractError("collection uses multiple source revisions")
    config_hashes = {value["scientific_config_sha256"] for value in entries.values()}
    if len(config_hashes) != 1:
        raise TrainingContractError("collection uses multiple scientific configs")
    feature_receipt_values = {canonical_json_bytes(value) for value in feature_receipts.values()}
    if len(feature_receipt_values) != 1:
        raise TrainingContractError("collection uses multiple train FeatureStore receipts")
    train_feature_receipt = next(iter(feature_receipts.values()))
    config_sha256 = next(iter(config_hashes))
    if train_feature_receipt["scientific_config_sha256"] != config_sha256:
        raise TrainingContractError("collection feature/config identity differs")
    return {
        "schema_version": COLLECTION_SCHEMA_VERSION,
        "protocol_id": R1_PROTOCOL_ID,
        "status": "collection_complete",
        "checkpoint_count": 45,
        "complete_run_count": sum(entry["status"] == "complete" for entry in entries.values()),
        "algorithmic_failure_count": sum(
            entry["status"] == ALGORITHMIC_TRAINING_FAILURE for entry in entries.values()
        ),
        "algorithmic_failure_run_ids": sorted(
            run_id
            for run_id, entry in entries.items()
            if entry["status"] == ALGORITHMIC_TRAINING_FAILURE
        ),
        "scientific_config_sha256": config_sha256,
        TRAIN_FEATURE_RECEIPT_FIELD: train_feature_receipt,
        "entries": dict(sorted(entries.items())),
    }


def freeze_training_collection(
    checkpoint_paths: Sequence[str | Path],
    registry_path: str | Path,
) -> tuple[dict[str, Any], str]:
    """Write the immutable 45-checkpoint registry after collection validation."""

    registry = collect_training_collection(checkpoint_paths)
    target = Path(registry_path).expanduser().resolve()
    if target.exists():
        raise TrainingContractError(f"freeze registry already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    if temporary.exists():
        raise TrainingContractError(f"freeze registry temporary exists: {temporary}")
    temporary.write_text(
        json.dumps(registry, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(target)
    return registry, sha256_file(target)


def load_freeze_registry(
    registry_path: str | Path,
    *,
    verify_checkpoint_files: bool = True,
) -> Mapping[str, Any]:
    path = Path(registry_path).expanduser().resolve()
    if not path.is_file():
        raise TrainingContractError("freeze registry is missing")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainingContractError("freeze registry is invalid JSON") from exc
    if (
        not isinstance(value, Mapping)
        or value.get("schema_version") != COLLECTION_SCHEMA_VERSION
        or value.get("protocol_id") != R1_PROTOCOL_ID
        or value.get("checkpoint_count") != 45
        or value.get("status") != "collection_complete"
        or not isinstance(value.get("scientific_config_sha256"), str)
        or len(value["scientific_config_sha256"]) != 64
    ):
        raise TrainingContractError("freeze registry contract differs")
    entries = value.get("entries")
    if not isinstance(entries, Mapping) or len(entries) != 45:
        raise TrainingContractError("freeze registry entry count differs")
    expected_runs = {run.run_id: run for run in build_training_plan()}
    if set(entries) != set(expected_runs):
        raise TrainingContractError("freeze registry run grid differs")
    failure_run_ids = sorted(
        run_id
        for run_id, entry in entries.items()
        if isinstance(entry, Mapping) and entry.get("status") == ALGORITHMIC_TRAINING_FAILURE
    )
    if (
        value.get("complete_run_count") != 45 - len(failure_run_ids)
        or value.get("algorithmic_failure_count") != len(failure_run_ids)
        or value.get("algorithmic_failure_run_ids") != failure_run_ids
    ):
        raise TrainingContractError("freeze registry outcome summary differs")
    train_feature_receipt = _validate_stored_train_feature_receipt(
        value.get(TRAIN_FEATURE_RECEIPT_FIELD)
    )
    if train_feature_receipt["scientific_config_sha256"] != value["scientific_config_sha256"]:
        raise TrainingContractError("freeze registry feature/config identity differs")
    for run_id, entry in entries.items():
        if not isinstance(entry, Mapping):
            raise TrainingContractError("freeze registry entry is invalid")
        run = expected_runs[run_id]
        status = entry.get("status")
        completed_updates = entry.get("completed_updates")
        if entry.get("run") != asdict(run):
            raise TrainingContractError("freeze registry entry/run identity differs")
        if status == "complete":
            valid_outcome = (
                entry.get("fixed_final") is True
                and completed_updates == OPTIMIZER_UPDATES
                and entry.get("failure_reason") is None
                and entry.get("failure_update") is None
            )
        elif status == ALGORITHMIC_TRAINING_FAILURE:
            valid_outcome = (
                entry.get("fixed_final") is False
                and isinstance(completed_updates, int)
                and not isinstance(completed_updates, bool)
                and 0 <= completed_updates < OPTIMIZER_UPDATES
                and entry.get("failure_reason") in ALGORITHMIC_FAILURE_REASONS
                and entry.get("failure_update") == completed_updates + 1
            )
        else:
            valid_outcome = False
        if not valid_outcome:
            raise TrainingContractError("freeze registry entry outcome differs")
        if entry.get("scientific_config_sha256") != value["scientific_config_sha256"]:
            raise TrainingContractError("freeze registry entry config identity differs")
        if (
            entry.get("train_feature_cache_receipt_sha256")
            != train_feature_receipt["receipt_sha256"]
        ):
            raise TrainingContractError("freeze registry entry feature identity differs")
        if verify_checkpoint_files:
            checkpoint_path = entry.get("path")
            checkpoint_sha = entry.get("checkpoint_sha256")
            if (
                not isinstance(checkpoint_path, str)
                or not isinstance(checkpoint_sha, str)
                or sha256_file(checkpoint_path) != checkpoint_sha
            ):
                raise TrainingContractError("frozen checkpoint identity differs")
            checkpoint = load_adapter_checkpoint(
                checkpoint_path,
                expected_sha256=checkpoint_sha,
                expected_scientific_config_sha256=value["scientific_config_sha256"],
            )
            if checkpoint.receipt.get(TRAIN_FEATURE_RECEIPT_FIELD) != train_feature_receipt:
                raise TrainingContractError("frozen checkpoint feature identity differs")
            if (
                checkpoint.receipt.get("run") != entry.get("run")
                or checkpoint.receipt.get("status") != status
                or checkpoint.receipt.get("fixed_final") != entry.get("fixed_final")
                or checkpoint.receipt.get("completed_updates") != completed_updates
                or checkpoint.receipt.get("failure_reason") != entry.get("failure_reason")
                or checkpoint.receipt.get("failure_update") != entry.get("failure_update")
                or checkpoint.receipt.get("adapter", {}).get("final_state_sha256")
                != entry.get("adapter_state_sha256")
                or checkpoint.receipt.get("schedule", {}).get("sha256")
                != entry.get("root_schedule_sha256")
            ):
                raise TrainingContractError("frozen checkpoint/registry entry differs")
    for adapter_seed in ADAPTER_SEEDS:
        paired = [
            entry
            for entry in entries.values()
            if entry.get("run", {}).get("adapter_seed") == adapter_seed
        ]
        if len(paired) != len(PREDICTOR_LINEAGES) * len(ARMS):
            raise TrainingContractError("freeze registry paired run count differs")
        if len({entry.get("adapter_initial_state_sha256") for entry in paired}) != 1:
            raise TrainingContractError("freeze registry paired initialization differs")
        if len({entry.get("root_schedule_sha256") for entry in paired}) != 1:
            raise TrainingContractError("freeze registry paired root order differs")
    return value
