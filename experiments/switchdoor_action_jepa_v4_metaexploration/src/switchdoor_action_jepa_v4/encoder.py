from __future__ import annotations

import hashlib
import importlib
import json
import math
import subprocess
import tempfile
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import ContractError, experiment_root, scientific_config_sha256, write_json
from .data import data_paths
from .env import Layout, State, frame_id, layout_from_dict, state_from_dict
from .models import (
    ActionPredictor,
    DualTargetValue,
    FrozenSourceGuard,
    HistoryBeliefHead,
    T7BeliefReader,
    load_v33_source_states,
    validate_v33_checkpoint_payload,
)

LATENT_SHAPE = (49, 768)
POOLED_HIDDEN_DIM = 128
EVENT_FEATURE_DIM = 256
FEATURE_RECIPE_ID = "t7-pooled-after-and-real-delta-v1"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_mapping(value: Mapping[str, Any]) -> str:
    payload = json.dumps(
        dict(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_encoder_factory(spec: str) -> Callable[..., Any]:
    if ":" not in spec:
        raise ContractError("encoder factory must use module:attribute syntax")
    module_name, attribute = spec.split(":", 1)
    factory = getattr(importlib.import_module(module_name), attribute, None)
    if not callable(factory):
        raise ContractError(f"encoder factory is not callable: {spec}")
    return factory


def validate_latents(value: Any, *, batch: int) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.shape != (batch, *LATENT_SHAPE) or not np.issubdtype(array.dtype, np.floating):
        raise ContractError("V-JEPA encoder must return finite [B,49,768] floating tokens")
    if not np.isfinite(array).all():
        raise ContractError("V-JEPA encoder returned non-finite tokens")
    return array.astype(np.float32, copy=False)


def validate_v33_qualification_report(path: str | Path) -> dict[str, Any]:
    """Recompute V3.3 from its raw rows with the frozen V3.3 scorer."""

    source = Path(path)
    value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping) or not isinstance(value.get("summary"), Mapping):
        raise ContractError("V3.3 qualification input must be the complete saved report")
    summary = value["summary"]
    required_raw = ("raw_rows", "belief_delay_rows", "fresh_t7_win_classification_rows")
    if any(not isinstance(value.get(key), list) or not value[key] for key in required_raw):
        raise ContractError("V3.3 qualification report lacks complete raw evaluation rows")
    source_dir = experiment_root().parent / "switchdoor_action_jepa_v3_3_noisy_history"
    source_path = source_dir / "src"
    if not source_path.is_dir():
        raise ContractError("V3.3 reference scorer is unavailable for raw-gate recomputation")
    import sys

    inserted = str(source_path) not in sys.path
    if inserted:
        sys.path.insert(0, str(source_path))
    try:
        old_config_module = importlib.import_module("switchdoor_action_jepa_v3_3.config")
        old_evaluate = importlib.import_module("switchdoor_action_jepa_v3_3.evaluate")
        old_config = old_config_module.load_config(source_dir / "config" / "experiment.json")
        roots = {
            str(row["root_id"])
            for row in value["raw_rows"]
            if row.get("successor_mode") == "predicted"
        }
        recomputed = old_evaluate.score_rows(
            value["raw_rows"],
            belief_rows=value["belief_delay_rows"],
            classification_rows=value["fresh_t7_win_classification_rows"],
            config=old_config,
            expected_root_ids=tuple(sorted(roots)),
            source_qualified=True,
        )
    except Exception as error:
        raise ContractError("could not recompute V3.3 qualification from raw metrics") from error
    finally:
        if inserted:
            sys.path.remove(str(source_path))
    if recomputed != summary:
        raise ContractError("V3.3 saved summary differs from raw-row recomputation")
    qualification = summary.get("qualification")
    if not isinstance(qualification, Mapping):
        raise ContractError("V3.3 report lacks qualification metrics")
    positive_controls = {
        "fresh_reader": bool(qualification.get("fresh_reader_passed")),
        "oracle_headroom": bool(summary.get("oracle_minus_uniform_efficiency", {}).get("passed")),
        "oracle_flip": bool(summary.get("oracle_directional_flip_ceiling", {}).get("passed")),
    }
    history_gates = {
        "efficiency": bool(qualification.get("efficiency_passed")),
        "mechanism": bool(qualification.get("mechanism_passed")),
        "cross_layout": bool(qualification.get("cross_layout_passed")),
        "evidence_content": bool(qualification.get("evidence_content_passed")),
        "loso": bool(qualification.get("leave_one_seed_out_passed")),
    }
    source_gate = bool(qualification.get("source_v3_2_2_qualified"))
    qualified = source_gate and all(positive_controls.values()) and all(history_gates.values())
    status = (
        "source_not_qualified"
        if not source_gate
        else "fresh_reader_no_go"
        if not positive_controls["fresh_reader"]
        else "downstream_positive_control_no_go"
        if not (positive_controls["oracle_headroom"] and positive_controls["oracle_flip"])
        else "history_not_qualified"
        if not all(history_gates.values())
        else "history_qualified_for_v4"
    )
    if (
        qualification.get("status") != status
        or bool(qualification.get("qualified_for_v4")) != qualified
        or status != "history_qualified_for_v4"
        or not qualified
    ):
        raise ContractError("V3.3 qualification does not recompute to history_qualified_for_v4")
    parameter_hashes = value.get("parameter_hashes")
    provenance = value.get("in_process_provenance_receipts")
    if not isinstance(parameter_hashes, Mapping) or not isinstance(provenance, Mapping):
        raise ContractError("V3.3 report lacks per-seed provenance receipts")
    for seed, receipt in parameter_hashes.items():
        if (
            not isinstance(receipt, Mapping)
            or receipt.get("before") != receipt.get("after")
            or receipt.get("equal") is not True
            or receipt.get("test_time_parameter_updates") is not False
            or seed not in provenance
        ):
            raise ContractError("V3.3 per-seed frozen provenance does not recompute")
    return {
        "protocol_id": value.get("protocol_id"),
        "scientific_config_sha256": value.get("scientific_config_sha256"),
        "status": status,
        "qualified": qualified,
        "source_gate": source_gate,
        "positive_controls": positive_controls,
        "history_gates": history_gates,
        "all_gates_recomputed_from_raw_metrics": True,
        "report_file_sha256": file_sha256(source),
        "checkpoint_grid_sha256": value.get("checkpoint_grid_sha256"),
        "parameter_hashes": dict(parameter_hashes),
        "data_verification": value.get("data_verification"),
    }


@dataclass(frozen=True)
class FrozenSourceBundle:
    seed: int
    predictor: ActionPredictor
    t7_reader: T7BeliefReader
    dual_value: DualTargetValue
    history_belief_head: HistoryBeliefHead
    residual_scale: float
    guard: FrozenSourceGuard
    identity: Mapping[str, Any]
    encoder_identity: Mapping[str, Any]
    runtime_receipt: Mapping[str, Any] = field(default_factory=dict)

    @property
    def modules(self) -> dict[str, torch.nn.Module]:
        return {
            "predictor": self.predictor,
            "t7_reader": self.t7_reader,
            "dual_value": self.dual_value,
            "history_belief_head": self.history_belief_head,
        }

    def assert_runtime_frozen(self) -> None:
        if any(module.training for module in self.modules.values()) or any(
            parameter.requires_grad
            for module in self.modules.values()
            for parameter in module.parameters()
        ):
            raise ContractError("a frozen source left eval/no-grad mode on a hot path")


def shared_encoder_identity(
    source_grid: Mapping[int, FrozenSourceBundle],
) -> tuple[dict[str, Any], str]:
    """Return the one encoder identity shared by every frozen source seed."""

    if not source_grid:
        raise ContractError("frozen source grid is empty")
    encoded = {
        json.dumps(
            dict(source.encoder_identity),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        for source in source_grid.values()
    }
    if len(encoded) != 1:
        raise ContractError("frozen source seeds do not share one encoder identity")
    payload = next(iter(encoded)).encode("utf-8")
    return json.loads(payload), hashlib.sha256(payload).hexdigest()


def _source_model_config(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    external = payload.get("external_v32_identity")
    reader = payload.get("external_v321_reader_identity")
    candidates = (
        reader.get("source_model_config") if isinstance(reader, Mapping) else None,
        external.get("model_config") if isinstance(external, Mapping) else None,
        payload.get("source_model_config"),
        payload.get("model_config"),
    )
    for candidate in candidates:
        if isinstance(candidate, Mapping):
            return candidate
    raise ContractError("V3.3 checkpoint lacks the frozen source model config")


def load_source_checkpoint(
    checkpoint_path: str | Path,
    *,
    seed: int,
    qualification_identity: Mapping[str, Any],
    device: str | torch.device,
    expected_scientific_config_sha256: str,
) -> FrozenSourceBundle:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise ContractError(f"missing V3.3 source checkpoint: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ContractError("V3.3 source checkpoint must contain a mapping")
    identity = validate_v33_checkpoint_payload(
        payload,
        seed=seed,
        expected_scientific_config_sha256=expected_scientific_config_sha256,
    )
    checkpoint_hash = file_sha256(path)
    reported = qualification_identity.get("parameter_hashes", {}).get(str(seed), {})
    if not isinstance(reported, Mapping) or reported.get("before") != identity["state_sha256"]:
        raise ContractError("V3.3 checkpoint states do not match its qualification report")
    model_config = _source_model_config(payload)
    history_config = payload.get("history_model_config")
    if not isinstance(history_config, Mapping):
        raise ContractError("V3.3 checkpoint lacks history_model_config")
    torch_device = torch.device(device)
    predictor = ActionPredictor(model_config).to(torch_device)
    t7_reader = T7BeliefReader(model_config).to(torch_device)
    dual_value = DualTargetValue(model_config).to(torch_device)
    history = HistoryBeliefHead(history_config, successor_feature_dim=2).to(torch_device)
    modules = {
        "predictor": predictor,
        "t7_reader": t7_reader,
        "dual_value": dual_value,
        "history_belief_head": history,
    }
    guard = load_v33_source_states(payload, modules)
    scale = float(identity["residual_scale"])
    if not math.isfinite(scale) or scale <= 0:
        raise ContractError("V3.3 residual scale must be positive and finite")
    complete_identity = {
        **identity,
        "checkpoint_file_sha256": checkpoint_hash,
        "qualification_report": dict(qualification_identity),
        "feature_recipe": FEATURE_RECIPE_ID,
        "feature_shape": [EVENT_FEATURE_DIM],
    }
    return FrozenSourceBundle(
        seed=seed,
        predictor=predictor,
        t7_reader=t7_reader,
        dual_value=dual_value,
        history_belief_head=history,
        residual_scale=scale,
        guard=guard,
        identity=complete_identity,
        encoder_identity=dict(identity["encoder_identity"]),
    )


def load_source_grid(
    checkpoint_dir: str | Path,
    qualification_report: str | Path,
    *,
    config: Mapping[str, Any],
    device: str | torch.device,
) -> dict[int, FrozenSourceBundle]:
    binding = config["source_bindings"]["v3_3"]
    qualification = validate_v33_qualification_report(qualification_report)
    if (
        qualification.get("protocol_id") != binding["source_protocol_id"]
        or qualification.get("scientific_config_sha256")
        != binding["source_scientific_config_sha256"]
        or not isinstance(qualification.get("data_verification"), Mapping)
    ):
        raise ContractError("V3.3 report protocol/config/data binding differs")
    directory = Path(checkpoint_dir)
    registered_names = {f"seed_{seed}.pt" for seed in binding["source_seeds"]}
    missing = [
        directory / f"seed_{seed}.pt"
        for seed in binding["source_seeds"]
        if not (directory / f"seed_{seed}.pt").is_file()
    ]
    if missing:
        raise ContractError(f"V3.3 checkpoint directory lacks registered files: {missing}")
    observed_names = {path.name for path in directory.glob("seed_*.pt")}
    ignored_extra_names = sorted(observed_names - registered_names)
    source_grid = {
        int(seed): load_source_checkpoint(
            directory / f"seed_{seed}.pt",
            seed=int(seed),
            qualification_identity=qualification,
            device=device,
            expected_scientific_config_sha256=str(binding["source_scientific_config_sha256"]),
        )
        for seed in binding["source_seeds"]
    }
    # Match only the five registered files. Unrelated extra checkpoints are an
    # environment detail and are recorded above rather than made a science gate.
    grid_hash = {name: file_sha256(directory / name) for name in sorted(registered_names)}
    if grid_hash != qualification.get("checkpoint_grid_sha256"):
        raise ContractError("V3.3 checkpoint grid differs from the qualification report")
    runtime_receipt = {"ignored_extra_checkpoint_names": ignored_extra_names}
    source_grid = {
        seed: replace(source, runtime_receipt=runtime_receipt)
        for seed, source in source_grid.items()
    }
    mapping = binding["v4_seed_to_source_seed"]
    return {
        int(training_seed): source_grid[int(source_seed)]
        for training_seed, source_seed in mapping.items()
    }


@dataclass(frozen=True)
class FrameSpec:
    layout: Layout
    state: State
    visual_variant: str = "canonical"
    context_motif_override: str | None = None

    def render(self, *, resolution: int) -> tuple[str, bytes]:
        return frame_id(
            self.layout,
            self.state,
            resolution=resolution,
            visual_variant=self.visual_variant,
            context_motif_override=self.context_motif_override,
        )


def frame_specs_for_event(
    event: Mapping[str, Any], *, metaexplorer_view: bool
) -> tuple[FrameSpec, FrameSpec]:
    layout = layout_from_dict(event["layout"])
    override = event.get("metaexplorer_context_override") if metaexplorer_view else None
    before = FrameSpec(
        layout,
        state_from_dict(event["before_state"]),
        str(event.get("visual_variant", "canonical")),
        None if override is None else str(override),
    )
    after = FrameSpec(
        layout,
        state_from_dict(event["after_state"]),
        str(event.get("visual_variant", "canonical")),
        None if override is None else str(override),
    )
    return before, after


class LazyFeatureCache:
    """Content-addressed latent/T7 cache; only requested real states are materialized."""

    def __init__(
        self,
        *,
        base: str | Path,
        encoder: Callable[[Sequence[Path]], Any],
        source: FrozenSourceBundle,
        resolution: int,
        device: str | torch.device,
    ) -> None:
        self.base = Path(base)
        self.encoder = encoder
        self.source = source
        self.resolution = int(resolution)
        self.device = torch.device(device)
        self.paths = data_paths(self.base)
        self.paths["latents"].mkdir(parents=True, exist_ok=True)
        self.paths["features"].mkdir(parents=True, exist_ok=True)
        self.t7_hash = source.identity["state_sha256"]["t7_reader"]
        self.encoder_digest = _sha256_mapping(source.encoder_identity)
        self.latent_namespace = self.paths["latents"] / self.encoder_digest
        self.feature_namespace = (
            self.paths["features"]
            / hashlib.sha256(
                f"{self.encoder_digest}:{self.t7_hash}:{FEATURE_RECIPE_ID}".encode()
            ).hexdigest()
        )
        self.candidate_identity = {
            "encoder_identity_sha256": self.encoder_digest,
            "predictor_state_sha256": source.identity["state_sha256"]["predictor"],
            "dual_value_state_sha256": source.identity["state_sha256"]["dual_value"],
            "residual_scale": float(source.residual_scale),
            "recipe": "five-action-dual-target-values-v1",
        }
        self.candidate_digest = _sha256_mapping(self.candidate_identity)
        self.candidate_namespace = (
            self.paths["features"] / "candidate_target_values" / self.candidate_digest
        )
        self.latent_namespace.mkdir(parents=True, exist_ok=True)
        self.feature_namespace.mkdir(parents=True, exist_ok=True)
        self.candidate_namespace.mkdir(parents=True, exist_ok=True)
        self.stats = Counter(
            created_latents=0,
            reused_latents=0,
            created_features=0,
            reused_features=0,
            created_candidate_values=0,
            reused_candidate_values=0,
            array_lru_hits=0,
            array_lru_misses=0,
        )
        self.visited_frame_ids: set[str] = set()
        self.visited_candidate_keys: set[str] = set()
        self._verified_files: dict[Path, tuple[int, int, str]] = {}
        self._array_lru: OrderedDict[tuple[Path, tuple[int, ...]], np.ndarray] = OrderedDict()
        self._array_lru_limit = 512
        self._render_lru: OrderedDict[tuple[FrameSpec, int], tuple[str, bytes]] = OrderedDict()
        self._render_lru_limit = 512

    def _render_spec(self, spec: FrameSpec) -> tuple[str, bytes]:
        key = (spec, self.resolution)
        rendered = self._render_lru.get(key)
        if rendered is None:
            rendered = spec.render(resolution=self.resolution)
            self._render_lru[key] = rendered
            while len(self._render_lru) > self._render_lru_limit:
                self._render_lru.popitem(last=False)
        else:
            self._render_lru.move_to_end(key)
        return rendered

    def frame_identity(self, spec: FrameSpec) -> str:
        return self._render_spec(spec)[0]

    def _latent_path(self, frame_identity: str) -> Path:
        return self.latent_namespace / f"{frame_identity}.npy"

    def _feature_key(self, frame_identity: str) -> str:
        payload = f"{frame_identity}:{self.encoder_digest}:{self.t7_hash}:{FEATURE_RECIPE_ID}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _feature_path(self, frame_identity: str) -> Path:
        return self.feature_namespace / f"{self._feature_key(frame_identity)}.npy"

    def _candidate_path(self, frame_identity: str, successor_mode: str) -> Path:
        if successor_mode not in {"predicted", "real"}:
            raise ContractError("candidate value cache successor mode is invalid")
        key = hashlib.sha256(
            f"{frame_identity}:{successor_mode}:{self.candidate_digest}".encode()
        ).hexdigest()
        return self.candidate_namespace / f"{key}.npy"

    @staticmethod
    def _content_sidecar(path: Path) -> Path:
        return path.with_suffix(path.suffix + ".sha256")

    def _load_array(
        self, path: Path, *, shape: tuple[int, ...], force_verify: bool = False
    ) -> np.ndarray:
        sidecar = self._content_sidecar(path)
        if not path.is_file() or not sidecar.is_file():
            raise ContractError(f"content-addressed cache entry lacks its digest: {path.name}")
        expected = sidecar.read_text(encoding="utf-8").strip()
        stat = path.stat()
        cached = self._verified_files.get(path)
        cache_key = (path, shape)
        cached_array = self._array_lru.get(cache_key)
        if (
            not force_verify
            and cached_array is not None
            and cached == (stat.st_size, stat.st_mtime_ns, expected)
        ):
            self._array_lru.move_to_end(cache_key)
            self.stats["array_lru_hits"] += 1
            return cached_array
        if force_verify or cached != (stat.st_size, stat.st_mtime_ns, expected):
            if len(expected) != 64 or file_sha256(path) != expected:
                raise ContractError(f"content-addressed cache digest differs: {path.name}")
            self._verified_files[path] = (stat.st_size, stat.st_mtime_ns, expected)
        elif len(expected) != 64:
            raise ContractError(f"content-addressed cache digest differs: {path.name}")
        value = np.load(path, allow_pickle=False)
        if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ContractError(f"malformed content-addressed cache entry: {path.name}")
        self.stats["array_lru_misses"] += 1
        self._array_lru[cache_key] = value
        self._array_lru.move_to_end(cache_key)
        while len(self._array_lru) > self._array_lru_limit:
            self._array_lru.popitem(last=False)
        return value

    def _write_array(self, path: Path, value: np.ndarray) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False) as handle:
            temporary = Path(handle.name)
            np.save(handle, value.astype(np.float32), allow_pickle=False)
        digest = file_sha256(temporary)
        temporary.replace(path)
        sidecar = self._content_sidecar(path)
        with tempfile.NamedTemporaryFile(
            dir=sidecar.parent,
            suffix=".sha256",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as handle:
            temporary_sidecar = Path(handle.name)
            handle.write(digest)
        temporary_sidecar.replace(sidecar)
        stat = path.stat()
        self._verified_files[path] = (stat.st_size, stat.st_mtime_ns, digest)
        self._array_lru.pop((path, tuple(value.shape)), None)
        return digest

    def ensure(self, specs: Iterable[FrameSpec], *, chunk_size: int) -> dict[str, Any]:
        if chunk_size < 1:
            raise ContractError("feature cache chunk_size must be positive")
        unique: dict[str, tuple[FrameSpec, bytes]] = {}
        for spec in specs:
            identity, png = self._render_spec(spec)
            unique.setdefault(identity, (spec, png))
        self.visited_frame_ids.update(unique)
        missing_features = []
        for identity in unique:
            path = self._feature_path(identity)
            if path.is_file() or self._content_sidecar(path).is_file():
                # Feature hits do not need the much larger latent in the hot
                # path.  The final receipt force-verifies both artifacts.
                self._load_array(path, shape=(POOLED_HIDDEN_DIM,))
            else:
                missing_features.append(identity)
        self.stats["reused_features"] += len(unique) - len(missing_features)
        missing_latents = []
        for identity in missing_features:
            _spec, png = unique[identity]
            path = self._latent_path(identity)
            if path.is_file() or self._content_sidecar(path).is_file():
                # Defer the single latent read until the T7 batch below.
                pass
            else:
                missing_latents.append((identity, png))
        self.stats["reused_latents"] += len(missing_features) - len(missing_latents)
        for start in range(0, len(missing_latents), chunk_size):
            batch = missing_latents[start : start + chunk_size]
            with tempfile.TemporaryDirectory(prefix="switchdoor-v4-frames-") as temporary:
                temp = Path(temporary)
                frame_paths = []
                for identity, png in batch:
                    path = temp / f"{identity}.png"
                    path.write_bytes(png)
                    frame_paths.append(path)
                values = validate_latents(self.encoder(frame_paths), batch=len(batch))
            for (identity, _png), value in zip(batch, values, strict=True):
                self._write_array(self._latent_path(identity), value)
                self.stats["created_latents"] += 1
        self.source.t7_reader.eval()
        with torch.no_grad():
            for start in range(0, len(missing_features), chunk_size):
                batch_ids = missing_features[start : start + chunk_size]
                tokens = np.stack(
                    [
                        self._load_array(self._latent_path(identity), shape=LATENT_SHAPE)
                        for identity in batch_ids
                    ]
                ).astype(np.float32)
                pooled = (
                    self.source.t7_reader.encode_frame(torch.from_numpy(tokens).to(self.device))
                    .detach()
                    .cpu()
                    .numpy()
                )
                if (
                    pooled.shape != (len(batch_ids), POOLED_HIDDEN_DIM)
                    or not np.isfinite(pooled).all()
                ):
                    raise ContractError("frozen T7 pooled feature is not finite [B,128]")
                for identity, value in zip(batch_ids, pooled, strict=True):
                    self._write_array(self._feature_path(identity), value)
                    self.stats["created_features"] += 1
        self.source.assert_runtime_frozen()
        return {
            "requested_unique_frames": len(unique),
            "chunk_size": chunk_size,
            **dict(self.stats),
        }

    def latent(self, spec: FrameSpec) -> torch.Tensor:
        identity, _png = self._render_spec(spec)
        value = self._load_array(self._latent_path(identity), shape=LATENT_SHAPE)
        return torch.from_numpy(value.astype(np.float32)).to(self.device)

    def pooled(self, spec: FrameSpec) -> torch.Tensor:
        identity, _png = self._render_spec(spec)
        value = self._load_array(self._feature_path(identity), shape=(POOLED_HIDDEN_DIM,))
        return torch.from_numpy(value.astype(np.float32)).to(self.device)

    def candidate_target_values(
        self,
        frame_identity: str,
        successor_mode: str,
        compute: Callable[[], torch.Tensor],
    ) -> torch.Tensor:
        path = self._candidate_path(frame_identity, successor_mode)
        key = path.stem
        self.visited_candidate_keys.add(key)
        if path.is_file() or self._content_sidecar(path).is_file():
            value = self._load_array(path, shape=(5, 2))
            self.stats["reused_candidate_values"] += 1
        else:
            tensor = compute().detach().float().cpu()
            value = tensor.numpy()
            if value.shape != (5, 2) or not np.isfinite(value).all():
                raise ContractError("candidate target values must be finite [5,2]")
            self._write_array(path, value)
            self.stats["created_candidate_values"] += 1
        return torch.from_numpy(value.astype(np.float32)).to(self.device)

    def event_feature(
        self, event: Mapping[str, Any], *, metaexplorer_view: bool = True
    ) -> torch.Tensor:
        before, after = frame_specs_for_event(event, metaexplorer_view=metaexplorer_view)
        self.ensure((before, after), chunk_size=2)
        current, successor = self.pooled(before), self.pooled(after)
        if int(event["action"]) == 5:
            result = torch.cat((successor, torch.zeros_like(successor)))
        else:
            result = torch.cat((successor, successor - current))
        if tuple(result.shape) != (EVENT_FEATURE_DIM,) or result.requires_grad:
            raise ContractError("real event feature must be detached [256]")
        return result

    def receipt(self, *, visited_frame_ids: Sequence[str] = ()) -> dict[str, Any]:
        visited = self.visited_frame_ids | set(visited_frame_ids)
        frame_digest = hashlib.sha256("\n".join(sorted(visited)).encode()).hexdigest()
        content_entries = []
        for identity in sorted(visited):
            latent_path = self._latent_path(identity)
            feature_path = self._feature_path(identity)
            self._load_array(latent_path, shape=LATENT_SHAPE, force_verify=True)
            self._load_array(feature_path, shape=(POOLED_HIDDEN_DIM,), force_verify=True)
            content_entries.append(
                (
                    identity,
                    self._content_sidecar(latent_path).read_text(encoding="utf-8").strip(),
                    self._content_sidecar(feature_path).read_text(encoding="utf-8").strip(),
                )
            )
        content_digest = hashlib.sha256(
            json.dumps(content_entries, separators=(",", ":")).encode()
        ).hexdigest()
        candidate_entries = []
        for key in sorted(self.visited_candidate_keys):
            path = self.candidate_namespace / f"{key}.npy"
            self._load_array(path, shape=(5, 2), force_verify=True)
            candidate_entries.append(
                (key, self._content_sidecar(path).read_text(encoding="utf-8").strip())
            )
        candidate_content_digest = hashlib.sha256(
            json.dumps(candidate_entries, separators=(",", ":")).encode()
        ).hexdigest()
        return {
            "source_seed": self.source.seed,
            "t7_state_sha256": self.t7_hash,
            "encoder_identity": dict(self.source.encoder_identity),
            "encoder_identity_sha256": self.encoder_digest,
            "feature_recipe": FEATURE_RECIPE_ID,
            "feature_shape": [EVENT_FEATURE_DIM],
            "cache_dtype": "float32",
            "visited_unique_frames": len(visited),
            "visited_frame_set_sha256": frame_digest,
            "visited_content_set_sha256": content_digest,
            "candidate_value_identity": dict(self.candidate_identity),
            "visited_candidate_values": len(candidate_entries),
            "visited_candidate_content_set_sha256": candidate_content_digest,
            "cache_stats": dict(self.stats),
            "array_lru_limit": self._array_lru_limit,
            "render_lru_limit": self._render_lru_limit,
            "lazy_content_addressed": True,
            "eager_png_storage": False,
        }


def cache_events(
    events: Iterable[Mapping[str, Any]],
    *,
    cache: LazyFeatureCache,
    chunk_size: int,
) -> dict[str, Any]:
    specs: list[FrameSpec] = []
    event_count = 0
    for event in events:
        before, after = frame_specs_for_event(event, metaexplorer_view=True)
        specs.extend((before, after))
        event_count += 1
        if len(specs) >= chunk_size:
            cache.ensure(specs, chunk_size=chunk_size)
            specs.clear()
    if specs:
        cache.ensure(specs, chunk_size=chunk_size)
    # The full content receipt force-verifies every cumulative cache entry and
    # belongs at a stage/seed boundary, never in this per-trajectory hot path.
    return {"real_event_rows": event_count}


def create_vjepa_encoder(
    *,
    encoder_identity: Mapping[str, Any],
    source_root: str | Path,
    checkpoint_path: str | Path,
    device: str,
) -> Callable[[Sequence[Path]], np.ndarray]:
    """Reuse the qualified V3.3 reference backend; servers may adapt this loader only."""

    sibling = experiment_root().parent / "switchdoor_action_jepa_v3_3_noisy_history" / "src"
    if str(sibling) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(sibling))
    old = importlib.import_module("switchdoor_action_jepa_v3_3.encoder")
    feature_contract = encoder_identity.get("feature_contract", encoder_identity)
    if not isinstance(feature_contract, Mapping):
        raise ContractError("source encoder identity lacks its feature contract")
    required = {
        "source_commit",
        "checkpoint_key",
        "checkpoint_sha256",
        "model_input_size",
        "pool_grid",
        "output_shape",
        "frozen",
    }
    if not required.issubset(feature_contract):
        raise ContractError("source encoder feature contract is incomplete")
    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_file() or file_sha256(checkpoint) != feature_contract["checkpoint_sha256"]:
        raise ContractError("runtime V-JEPA checkpoint differs from frozen encoder identity")
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(source_root),
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise ContractError("V-JEPA source root is not a readable Git checkout") from error
    if commit != feature_contract["source_commit"]:
        raise ContractError("runtime V-JEPA source commit differs from frozen identity")
    if (
        feature_contract["pool_grid"] != [7, 7]
        or feature_contract["output_shape"] != [49, 768]
        or feature_contract["frozen"] is not True
    ):
        raise ContractError("runtime V-JEPA feature/pooling contract differs")
    backend = old.create_vjepa_encoder(
        config=dict(feature_contract),
        source_root=Path(source_root),
        checkpoint_path=checkpoint,
        device=device,
    )

    def encode(paths: Sequence[Path]) -> np.ndarray:
        return validate_latents(backend(list(paths)), batch=len(paths))

    return encode


def write_feature_receipt(
    path: str | Path,
    receipt: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
) -> None:
    value = {
        **dict(receipt),
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(config),
        "receipt_sha256": _sha256_mapping(receipt),
    }
    write_json(Path(path), value)
