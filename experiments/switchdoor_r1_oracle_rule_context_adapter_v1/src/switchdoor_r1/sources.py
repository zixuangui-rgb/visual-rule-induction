"""Strict runtime binding for the frozen J2f/J3 sources used by R1."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .vendor.j2_predictor import (
    J2PredictorConfig,
    NextLatentPredictor,
    predictor_parameter_count,
)

R1_PROTOCOL_ID = "switchdoor-r1-oracle-rule-context-adapter-v1"
J2F_PROTOCOL_ID = "switchdoor-j2f-replay-balanced-retention-v1"
EXPECTED_PREDICTOR_PARAMETERS = 1_014_584
EXPECTED_RESIDUAL_SCALE = 0.04085762798786163
PROBE_INPUT_DIM = 768
PROBE_OUTPUT_DIM = 7
SOURCE_RENDERER = "salient"
SOURCE_RENDER_RESOLUTION = 896
SOURCE_VISUAL_CONDITION_ID = "r896__salient__operational"
FEATURE_CACHE_DTYPE = "float16"
LOSS_COMPUTE_DTYPE = "float32"

PREDICTOR_CONFIG = J2PredictorConfig(
    d_model=128,
    history_patch_dim=24,
    transformer_layers=2,
    attention_heads=4,
    feedforward_dim=256,
    dropout=0.0,
    action_embedding_dim=32,
    action_vocabulary_size=5,
)


class SourceBindingError(RuntimeError):
    """A frozen source cannot be identified or strict-loaded."""


@dataclass(frozen=True)
class PredictorLineageSpec:
    seed: int
    sha256: str
    selected_step: int


@dataclass(frozen=True)
class ProbeHeadSpec:
    seed: int
    sha256: str


PREDICTOR_LINEAGES = (
    PredictorLineageSpec(
        seed=2026073101,
        sha256="b0ca88f8e1f735291c59c22c6864e6d231f31ed164321a5a4c738c4a80177081",
        selected_step=1800,
    ),
    PredictorLineageSpec(
        seed=2026073102,
        sha256="5d5f737c1d1d5295691821590860642c026ebfcb190fe276e3e95f63f8aa2cc5",
        selected_step=1600,
    ),
    PredictorLineageSpec(
        seed=2026073103,
        sha256="2a5e2df9dad876c37f33fc77884b0b83984c6543ef66ab7950e988d2d5b66244",
        selected_step=1800,
    ),
)

PROBE_HEADS = (
    ProbeHeadSpec(
        seed=2026072901,
        sha256="e89f36f97c726838909ec093d8ccd26e6826058a99d8115a497d4579e9f860df",
    ),
    ProbeHeadSpec(
        seed=2026072902,
        sha256="dba8a3776ff262d3d321096033474034357dfe8bc96a332a5d835d5ecc05afad",
    ),
    ProbeHeadSpec(
        seed=2026072903,
        sha256="27bee18d81050672b4bbc939d771c4c9ab004e200123aca30176abbc6bd788b2",
    ),
)
COMPATIBLE_SOURCE_PAIRS = (
    (2026073101, 2026072901),
    (2026073102, 2026072902),
    (2026073103, 2026072903),
)


@dataclass(frozen=True)
class BoundSourceIdentity:
    source_type: str
    seed: int
    checkpoint_sha256: str
    state_sha256: str
    parameter_count: int
    metadata: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BoundPredictor:
    model: NextLatentPredictor
    residual_scale: float
    identity: BoundSourceIdentity


@dataclass(frozen=True)
class BoundProbe:
    model: nn.Linear
    identity: BoundSourceIdentity


@dataclass(frozen=True)
class BoundRuntimeSources:
    predictors: Mapping[int, BoundPredictor]
    probes: Mapping[int, BoundProbe]

    def identities(self) -> dict[str, Any]:
        return {
            "predictors": {
                str(seed): bound.identity.to_dict()
                for seed, bound in sorted(self.predictors.items())
            },
            "probes": {
                str(seed): bound.identity.to_dict() for seed, bound in sorted(self.probes.items())
            },
        }

    def paired(self) -> tuple[tuple[BoundPredictor, BoundProbe], ...]:
        return tuple(
            (self.predictors[predictor_seed], self.probes[probe_seed])
            for predictor_seed, probe_seed in COMPATIBLE_SOURCE_PAIRS
        )


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_bytes(value: torch.Tensor) -> bytes:
    tensor = value.detach().cpu().contiguous()
    return tensor.view(torch.uint8).numpy().tobytes()


def state_dict_sha256(module: nn.Module) -> str:
    """Hash names, shapes, dtypes and exact tensor bytes in canonical order."""

    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        header = json.dumps(
            {
                "name": name,
                "shape": list(value.shape),
                "dtype": str(value.dtype),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        payload = _tensor_bytes(value)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _require_file_identity(path: str | Path, expected_sha256: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise SourceBindingError(f"registered source is missing: {resolved}")
    observed = sha256_file(resolved)
    if observed != expected_sha256:
        raise SourceBindingError(
            f"registered source identity differs: expected {expected_sha256}, observed {observed}"
        )
    return resolved


def predictor_spec(seed: int) -> PredictorLineageSpec:
    matches = [row for row in PREDICTOR_LINEAGES if row.seed == int(seed)]
    if len(matches) != 1:
        raise SourceBindingError(f"unregistered Predictor lineage: {seed}")
    return matches[0]


def probe_spec(seed: int) -> ProbeHeadSpec:
    matches = [row for row in PROBE_HEADS if row.seed == int(seed)]
    if len(matches) != 1:
        raise SourceBindingError(f"unregistered probe head: {seed}")
    return matches[0]


def _require_checkpoint_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SourceBindingError(f"{label} checkpoint must be a mapping")
    return value


def bind_predictor(
    checkpoint_path: str | Path,
    *,
    seed: int,
    device: str | torch.device = "cpu",
) -> BoundPredictor:
    """Strict-load one of the three registered J2f Predictor lineages."""

    spec = predictor_spec(seed)
    path = _require_file_identity(checkpoint_path, spec.sha256)
    checkpoint = _require_checkpoint_mapping(
        torch.load(path, map_location="cpu", weights_only=True),
        "Predictor",
    )
    required_metadata = {
        "protocol_id": J2F_PROTOCOL_ID,
        "seed": spec.seed,
        "condition": "history",
        "history": True,
        "parameter_count": EXPECTED_PREDICTOR_PARAMETERS,
        "selected_step": spec.selected_step,
    }
    for key, expected in required_metadata.items():
        if checkpoint.get(key) != expected:
            raise SourceBindingError(
                f"Predictor checkpoint field {key!r} differs: "
                f"expected {expected!r}, observed {checkpoint.get(key)!r}"
            )
    residual_scale = checkpoint.get("residual_scale")
    if (
        isinstance(residual_scale, bool)
        or not isinstance(residual_scale, (int, float))
        or not math.isfinite(float(residual_scale))
        or float(residual_scale) != EXPECTED_RESIDUAL_SCALE
    ):
        raise SourceBindingError("Predictor residual_scale differs")
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, Mapping):
        raise SourceBindingError("Predictor checkpoint lacks model_state_dict")

    model = NextLatentPredictor(PREDICTOR_CONFIG)
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise SourceBindingError("Predictor checkpoint did not strict-load")
    parameter_count = predictor_parameter_count(model)
    if parameter_count != EXPECTED_PREDICTOR_PARAMETERS:
        raise SourceBindingError("Predictor parameter count differs")
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    identity = BoundSourceIdentity(
        source_type="j2f_predictor",
        seed=spec.seed,
        checkpoint_sha256=spec.sha256,
        state_sha256=state_dict_sha256(model),
        parameter_count=parameter_count,
        metadata={
            "protocol_id": J2F_PROTOCOL_ID,
            "selected_step": spec.selected_step,
            "residual_scale": EXPECTED_RESIDUAL_SCALE,
            "condition": "history",
        },
    )
    assert_frozen(model, expected_state_sha256=identity.state_sha256)
    return BoundPredictor(
        model=model,
        residual_scale=EXPECTED_RESIDUAL_SCALE,
        identity=identity,
    )


def bind_probe(
    checkpoint_path: str | Path,
    *,
    seed: int,
    device: str | torch.device = "cpu",
) -> BoundProbe:
    """Strict-load one registered J3 token-state probe head."""

    spec = probe_spec(seed)
    path = _require_file_identity(checkpoint_path, spec.sha256)
    checkpoint = _require_checkpoint_mapping(
        torch.load(path, map_location="cpu", weights_only=True),
        "probe",
    )
    if set(checkpoint) != {"weight", "bias"}:
        raise SourceBindingError("probe checkpoint fields differ")
    weight = checkpoint["weight"]
    bias = checkpoint["bias"]
    if not isinstance(weight, torch.Tensor) or tuple(weight.shape) != (
        PROBE_OUTPUT_DIM,
        PROBE_INPUT_DIM,
    ):
        raise SourceBindingError("probe weight shape differs")
    if not isinstance(bias, torch.Tensor) or tuple(bias.shape) != (PROBE_OUTPUT_DIM,):
        raise SourceBindingError("probe bias shape differs")
    model = nn.Linear(PROBE_INPUT_DIM, PROBE_OUTPUT_DIM)
    model.load_state_dict({"weight": weight, "bias": bias}, strict=True)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    identity = BoundSourceIdentity(
        source_type="j3_probe_head",
        seed=spec.seed,
        checkpoint_sha256=spec.sha256,
        state_sha256=state_dict_sha256(model),
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
        metadata={"input_dim": PROBE_INPUT_DIM, "output_dim": PROBE_OUTPUT_DIM},
    )
    assert_frozen(model, expected_state_sha256=identity.state_sha256)
    return BoundProbe(model=model, identity=identity)


def assert_frozen(
    module: nn.Module,
    *,
    expected_state_sha256: str | None = None,
) -> None:
    if module.training:
        raise SourceBindingError("frozen module is not in eval mode")
    trainable = [name for name, value in module.named_parameters() if value.requires_grad]
    if trainable:
        raise SourceBindingError(f"frozen parameters require gradients: {trainable}")
    gradients = [name for name, value in module.named_parameters() if value.grad is not None]
    if gradients:
        raise SourceBindingError(f"frozen parameters accumulated gradients: {gradients}")
    if expected_state_sha256 is not None and state_dict_sha256(module) != expected_state_sha256:
        raise SourceBindingError("frozen module state changed")


def source_file_identities(
    extra_paths: Sequence[str | Path] = (),
) -> dict[str, str]:
    """Return runtime source identities for receipts without path assumptions."""

    package = Path(__file__).resolve().parent
    paths = [Path(__file__), package / "vendor/j2_predictor.py"]
    paths.extend(Path(value) for value in extra_paths)
    result: dict[str, str] = {}
    for path in paths:
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            raise SourceBindingError(f"receipt source file is missing: {resolved}")
        try:
            label = str(resolved.relative_to(package.parent))
        except ValueError:
            label = resolved.name
        if label in result:
            raise SourceBindingError(f"duplicate source receipt label: {label}")
        result[label] = sha256_file(resolved)
    return dict(sorted(result.items()))


def registered_source_contract() -> dict[str, Any]:
    return {
        "protocol_id": R1_PROTOCOL_ID,
        "predictor_protocol_id": J2F_PROTOCOL_ID,
        "predictor_parameter_count": EXPECTED_PREDICTOR_PARAMETERS,
        "residual_scale": EXPECTED_RESIDUAL_SCALE,
        "observation_source": {
            "renderer": SOURCE_RENDERER,
            "render_resolution": SOURCE_RENDER_RESOLUTION,
            "visual_condition_id": SOURCE_VISUAL_CONDITION_ID,
            "feature_cache_dtype": FEATURE_CACHE_DTYPE,
            "loss_compute_dtype": LOSS_COMPUTE_DTYPE,
        },
        "predictor_config": asdict(PREDICTOR_CONFIG),
        "predictor_lineages": [asdict(row) for row in PREDICTOR_LINEAGES],
        "probe_heads": [asdict(row) for row in PROBE_HEADS],
        "compatible_source_pairs": [list(row) for row in COMPATIBLE_SOURCE_PAIRS],
    }


def bind_runtime_sources(
    *,
    predictor_paths: Mapping[int, str | Path],
    probe_paths: Mapping[int, str | Path],
    device: str | torch.device = "cpu",
) -> BoundRuntimeSources:
    """Bind the complete three-Predictor/three-probe registered source panel."""

    expected_predictors = {row.seed for row in PREDICTOR_LINEAGES}
    expected_probes = {row.seed for row in PROBE_HEADS}
    normalized_predictor_paths = {int(seed): path for seed, path in predictor_paths.items()}
    normalized_probe_paths = {int(seed): path for seed, path in probe_paths.items()}
    if len(normalized_predictor_paths) != len(predictor_paths):
        raise SourceBindingError("runtime Predictor path keys collide after parsing")
    if len(normalized_probe_paths) != len(probe_paths):
        raise SourceBindingError("runtime probe path keys collide after parsing")
    if set(normalized_predictor_paths) != expected_predictors:
        raise SourceBindingError("runtime Predictor path keys differ")
    if set(normalized_probe_paths) != expected_probes:
        raise SourceBindingError("runtime probe path keys differ")
    predictors = {
        seed: bind_predictor(
            normalized_predictor_paths[seed],
            seed=seed,
            device=device,
        )
        for seed in sorted(expected_predictors)
    }
    probes = {
        seed: bind_probe(normalized_probe_paths[seed], seed=seed, device=device)
        for seed in sorted(expected_probes)
    }
    scales = {bound.residual_scale for bound in predictors.values()}
    if scales != {EXPECTED_RESIDUAL_SCALE}:
        raise SourceBindingError("bound Predictor residual scales differ")
    return BoundRuntimeSources(predictors=predictors, probes=probes)
