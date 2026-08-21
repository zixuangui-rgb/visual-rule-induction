from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

LATENT_TOKENS = 49
LATENT_DIM = 768
ACTION_COUNT = 5
STATUS_COUNT = 2
TARGET_COUNT = 2
V33_CHECKPOINT_SCHEMA = "switchdoor-action-jepa-v3-3-v2"
V33_PROTOCOL_ID = "switchdoor-action-jepa-v3-3-noisy-cross-level-belief"
V33_SCIENTIFIC_CONFIG_SHA256 = (
    "c13c622ad2e0b18b7df19bba9bae1c5ebef9445775b61626729b39942a572cd5"
)
STAGE1B_CHECKPOINT_SCHEMA = "arc-agi3-stage01b-history-reader-replay-v1-reader"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ContractError(RuntimeError):
    """A scientific input or identity contract was violated."""


def canonical_json_sha256(value: Mapping[str, Any]) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_dict_sha256(state: Mapping[str, torch.Tensor]) -> str:
    """Content identity compatible with the V3.3 implementation."""

    digest = hashlib.sha256()
    if not state:
        raise ContractError("state_dict is empty")
    for name in sorted(state):
        raw = state[name]
        if not isinstance(raw, torch.Tensor):
            raise ContractError("state_dict contains a non-tensor value")
        value = raw.detach().cpu().contiguous()
        if (torch.is_floating_point(value) or torch.is_complex(value)) and not bool(
            torch.isfinite(value).all()
        ):
            raise ContractError("state_dict contains a non-finite tensor")
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def cpu_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu() for name, value in module.state_dict().items()}


def parameter_count(module: nn.Module, *, trainable_only: bool = False) -> int:
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if not trainable_only or parameter.requires_grad
    )


def _mapping(value: Any, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{name} must be a mapping")
    return value


def _state(value: Any, *, name: str) -> Mapping[str, torch.Tensor]:
    result = _mapping(value, name=name)
    if not result or any(not isinstance(item, torch.Tensor) for item in result.values()):
        raise ContractError(f"{name} must be a non-empty tensor state_dict")
    return result  # type: ignore[return-value]


def _check_latent(latent: torch.Tensor, *, name: str = "latent") -> None:
    if latent.ndim < 3 or tuple(latent.shape[-2:]) != (LATENT_TOKENS, LATENT_DIM):
        raise ContractError(f"{name} must end in [49,768]")
    if not torch.is_floating_point(latent) or not bool(torch.isfinite(latent).all()):
        raise ContractError(f"{name} must be finite floating point")


def _check_index(value: torch.Tensor, *, upper: int, name: str) -> None:
    if torch.is_floating_point(value) or value.dtype == torch.bool:
        raise ContractError(f"{name} must be an integer tensor")
    if bool(((value < 0) | (value >= upper)).any()):
        raise ContractError(f"{name} is outside [0,{upper})")


class StateAdapter(nn.Module):
    """Exact V3.2/V3.3 spatial adapter retained for T7 state compatibility."""

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(model_config["hidden_dim"])
        heads = int(model_config["attention_heads"])
        feedforward = int(model_config["feedforward_dim"])
        layers = int(model_config["transformer_layers"])
        dropout = float(model_config["dropout"])
        if hidden <= 0 or heads <= 0 or hidden % heads or feedforward <= 0 or layers <= 0:
            raise ContractError("invalid T7 spatial-adapter dimensions")
        if not math.isfinite(dropout) or not 0.0 <= dropout < 1.0:
            raise ContractError("invalid T7 dropout")
        self.hidden_dim = hidden
        self.input = nn.Sequential(nn.LayerNorm(LATENT_DIM), nn.Linear(LATENT_DIM, hidden))
        self.position = nn.Parameter(torch.zeros(1, LATENT_TOKENS, hidden))
        block = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.spatial = nn.TransformerEncoder(
            block,
            num_layers=layers,
            norm=nn.LayerNorm(hidden),
        )
        nn.init.normal_(self.position, std=0.02)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        _check_latent(latent)
        if latent.ndim != 3:
            raise ContractError("StateAdapter latent must have shape [B,49,768]")
        return self.spatial(self.input(latent.float()) + self.position)


class T7BeliefReader(nn.Module):
    """Self-contained state-compatible V3.3 T7 two-logit reader."""

    expected_token_count = LATENT_TOKENS

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(model_config["hidden_dim"])
        heads = int(model_config.get("belief_attention_heads", model_config["attention_heads"]))
        dropout = float(model_config["dropout"])
        if heads <= 0 or hidden % heads:
            raise ContractError("invalid T7 belief-attention dimensions")
        self.spatial = StateAdapter(model_config)
        self.query = nn.Parameter(torch.zeros(1, 1, hidden))
        self.pool = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.output = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, TARGET_COUNT),
        )
        nn.init.normal_(self.query, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        _check_latent(tokens, name="reader tokens")
        if tokens.ndim != 3:
            raise ContractError("T7 reader expects tokens [B,49,768]")
        hidden = self.spatial(tokens)
        query = self.query.expand(hidden.shape[0], -1, -1)
        pooled, _ = self.pool(query, hidden, hidden, need_weights=False)
        logits = self.output(pooled[:, 0])
        if tuple(logits.shape) != (tokens.shape[0], TARGET_COUNT):
            raise ContractError("T7 reader must return logits [B,2]")
        if not bool(torch.isfinite(logits).all()):
            raise ContractError("T7 reader produced non-finite logits")
        return logits


class HistoryBeliefHead(nn.Module):
    """Exact V3.3 action/status GRU over frozen T7 two-logit events."""

    def __init__(
        self,
        model_config: Mapping[str, Any],
        *,
        successor_feature_dim: int = TARGET_COUNT,
    ) -> None:
        super().__init__()
        action_dim = int(model_config["action_embedding_dim"])
        status_dim = int(model_config["status_embedding_dim"])
        event_dim = int(model_config["event_dim"])
        memory_dim = int(model_config["memory_dim"])
        dropout = float(model_config.get("dropout", 0.0))
        if int(model_config.get("gru_layers", 1)) != 1:
            raise ContractError("the registered history model uses one GRU layer")
        if successor_feature_dim != TARGET_COUNT:
            raise ContractError("history evidence is exactly two frozen T7 logits")
        if int(model_config.get("successor_feature_dim", successor_feature_dim)) != TARGET_COUNT:
            raise ContractError("registered history reader-logit dimension must be two")
        if min(action_dim, status_dim, event_dim, memory_dim) <= 0:
            raise ContractError("history-model dimensions must be positive")
        if not math.isfinite(dropout) or not 0.0 <= dropout < 1.0:
            raise ContractError("history dropout is invalid")
        self.successor_feature_dim = TARGET_COUNT
        self.event_dim = event_dim
        self.memory_dim = memory_dim
        self.action = nn.Embedding(ACTION_COUNT, action_dim)
        self.status = nn.Embedding(STATUS_COUNT, status_dim)
        self.event = nn.Sequential(
            nn.LayerNorm(TARGET_COUNT + action_dim + status_dim),
            nn.Linear(TARGET_COUNT + action_dim + status_dim, event_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(event_dim),
        )
        self.history = nn.GRU(event_dim, memory_dim, num_layers=1, batch_first=True)
        self.output = nn.Sequential(
            nn.LayerNorm(memory_dim),
            nn.Linear(memory_dim, memory_dim // 2),
            nn.GELU(),
            nn.Linear(memory_dim // 2, TARGET_COUNT),
        )

    def encode_events(
        self,
        reader_logits: torch.Tensor,
        action: torch.Tensor,
        status: torch.Tensor,
        *,
        evidence_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if reader_logits.ndim != 3 or reader_logits.shape[-1] != TARGET_COUNT:
            raise ContractError("reader_logits must have shape [B,T,2]")
        batch, steps, _ = reader_logits.shape
        if not torch.is_floating_point(reader_logits) or not bool(
            torch.isfinite(reader_logits).all()
        ):
            raise ContractError("reader_logits must be finite floating point")
        if tuple(action.shape) != (batch, steps) or tuple(status.shape) != (batch, steps):
            raise ContractError("history action/status must have shape [B,T]")
        _check_index(action, upper=ACTION_COUNT, name="history action")
        _check_index(status, upper=STATUS_COUNT, name="history status")
        masked = reader_logits.detach().float()
        if evidence_mask is not None:
            if tuple(evidence_mask.shape) != (batch, steps) or evidence_mask.dtype != torch.bool:
                raise ContractError("evidence_mask must be bool [B,T]")
            common = masked.mean(dim=-1, keepdim=True).expand_as(masked)
            masked = torch.where(evidence_mask.unsqueeze(-1), common, masked)
        return self.event(
            torch.cat((masked, self.action(action.long()), self.status(status.long())), dim=-1)
        )

    def forward(
        self,
        reader_logits: torch.Tensor,
        action: torch.Tensor,
        status: torch.Tensor,
        lengths: torch.Tensor,
        *,
        evidence_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        events = self.encode_events(
            reader_logits,
            action,
            status,
            evidence_mask=evidence_mask,
        )
        if tuple(lengths.shape) != (events.shape[0],):
            raise ContractError("history lengths must have shape [B]")
        if torch.is_floating_point(lengths) or lengths.dtype == torch.bool:
            raise ContractError("history lengths must be an integer tensor")
        if bool(((lengths < 1) | (lengths > events.shape[1])).any()):
            raise ContractError("history lengths must lie in [1,T]")
        packed = pack_padded_sequence(
            events,
            lengths.detach().to(device="cpu", dtype=torch.long),
            batch_first=True,
            enforce_sorted=False,
        )
        _, final = self.history(packed)
        logits = self.output(final[0])
        if tuple(logits.shape) != (events.shape[0], TARGET_COUNT):
            raise ContractError("HistoryBeliefHead must return logits [B,2]")
        if not bool(torch.isfinite(logits).all()):
            raise ContractError("HistoryBeliefHead produced non-finite logits")
        return logits


def calibrated_probabilities(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    value = float(temperature)
    if not math.isfinite(value) or value <= 0:
        raise ContractError("temperature must be finite and positive")
    if logits.ndim < 1 or logits.shape[-1] != TARGET_COUNT:
        raise ContractError("belief logits must end in dimension two")
    if not torch.is_floating_point(logits) or not bool(torch.isfinite(logits).all()):
        raise ContractError("belief logits must be finite floating point")
    probabilities = torch.softmax(logits.float() / value, dim=-1)
    if not bool(torch.isfinite(probabilities).all()):
        raise ContractError("calibration produced non-finite probabilities")
    return probabilities


def history_architecture_identity(
    history_config: Mapping[str, Any],
    *,
    history: HistoryBeliefHead,
    t7_reader: T7BeliefReader,
) -> dict[str, Any]:
    return {
        "contract": "stage1b-v3.3-compatible-t7-history-only-v1",
        "latent_shape": [LATENT_TOKENS, LATENT_DIM],
        "action_count": ACTION_COUNT,
        "status_order": ["CONTINUE", "WIN"],
        "target_order": ["green", "blue"],
        "history_model_config": dict(history_config),
        "loaded_components": ["t7_reader", "history_belief_head"],
        "excluded_components": ["predictor", "dual_value", "cycle-aware controller"],
        "parameter_counts": {
            "t7_reader": parameter_count(t7_reader),
            "history_belief_head": parameter_count(history),
        },
    }


def _registered_history_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    reader = _mapping(config.get("reader"), name="reader config")
    return _mapping(reader.get("history_architecture"), name="history architecture")


def _registered_t7_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    reader = _mapping(config.get("reader"), name="reader config")
    return _mapping(reader.get("t7_architecture"), name="T7 architecture")


def _compare_config_subset(
    observed: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    name: str,
) -> None:
    for key, wanted in expected.items():
        if observed.get(key) != wanted:
            raise ContractError(f"{name}.{key} differs from the Stage 1B registration")


def _validate_encoder_identity(
    identity: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> None:
    feature = identity.get("feature_contract")
    feature = _mapping(
        feature if feature is not None else identity,
        name="encoder feature identity",
    )
    # Bind every weight/input fact recorded by the registered V3.3 encoder
    # feature contract.  Split-specific frame/latent-set identities are retained
    # in ``encoder_identity`` and compared across all five seeds below.
    direct = (
        "model_id",
        "architecture",
        "source_commit",
        "checkpoint_key",
        "checkpoint_sha256",
        "model_input_size",
        "frozen",
    )
    for key in direct:
        if feature.get(key) != expected.get(key):
            raise ContractError(f"V3.3 encoder identity differs at {key}")
    native_shape = tuple(expected.get("native_output_shape", ()))
    pooled_shape = tuple(expected.get("pooled_output_shape", ()))
    if native_shape != (576, LATENT_DIM) or pooled_shape != (LATENT_TOKENS, LATENT_DIM):
        raise ContractError("registered Stage 1B encoder shapes changed")
    if tuple(feature.get("native_patch_grid", ())) != (24, 24):
        raise ContractError("V3.3 encoder native patch grid differs")
    if tuple(feature.get("pool_grid", ())) != (7, 7):
        raise ContractError("V3.3 encoder pool grid differs")
    if tuple(feature.get("output_shape", ())) != pooled_shape:
        raise ContractError("V3.3 encoder pooled output shape differs")
    if feature.get("cache_dtype") != "float16":
        raise ContractError("V3.3 encoder cache dtype differs")


@dataclass
class V33ReaderBundle:
    seed: int
    checkpoint_path: Path
    checkpoint_sha256: str
    source_protocol_id: str
    source_config_sha256: str
    encoder_identity: dict[str, Any]
    t7_model_config: dict[str, Any]
    history_model_config: dict[str, Any]
    t7_reader: T7BeliefReader
    history_belief_head: HistoryBeliefHead
    t7_state_sha256: str
    history_state_sha256: str

    @property
    def modules(self) -> tuple[nn.Module, nn.Module]:
        return (self.t7_reader, self.history_belief_head)


def load_v33_checkpoint(
    path: str | Path,
    *,
    expected_seed: int,
    config: Mapping[str, Any],
    device: str | torch.device = "cpu",
) -> V33ReaderBundle:
    """Strictly load only the V3.3 T7 and HistoryGRU components.

    Predictor, Value, and controller payloads may exist in the historical file for
    provenance, but this loader never instantiates or returns them.
    """

    source = Path(path)
    if not source.is_file():
        raise ContractError(f"missing V3.3 checkpoint: {source}")
    if source.name != f"seed_{int(expected_seed)}.pt":
        raise ContractError("V3.3 checkpoint filename/seed mapping differs")
    value = torch.load(source, map_location="cpu", weights_only=True)
    value = _mapping(value, name="V3.3 checkpoint")
    upstream = _mapping(config.get("upstream"), name="upstream config")
    registered = _mapping(upstream.get("v3_3_reader_bundle"), name="V3.3 registration")
    if value.get("checkpoint_schema") != registered.get("required_checkpoint_schema"):
        raise ContractError("V3.3 checkpoint schema differs")
    if value.get("checkpoint_schema") != V33_CHECKPOINT_SCHEMA:
        raise ContractError("unsupported V3.3 checkpoint schema")
    registered_alias = str(registered.get("source_protocol_id", ""))
    if value.get("protocol_id") not in {V33_PROTOCOL_ID, registered_alias}:
        raise ContractError("V3.3 protocol identity differs")
    if value.get("seed") != int(expected_seed):
        raise ContractError("V3.3 checkpoint seed differs")
    source_config_hash = value.get("scientific_config_sha256")
    if source_config_hash != V33_SCIENTIFIC_CONFIG_SHA256:
        raise ContractError("V3.3 scientific config identity differs")
    if value.get("checkpoint_selection") != "fixed_final_registered_epoch":
        raise ContractError("V3.3 checkpoint is not the fixed final epoch")

    history_config = _mapping(value.get("history_model_config"), name="history_model_config")
    expected_history = _registered_history_config(config)
    _compare_config_subset(history_config, expected_history, name="history_model_config")
    encoder_identity = _mapping(value.get("encoder_identity"), name="encoder_identity")
    expected_encoder = _mapping(upstream.get("encoder"), name="encoder registration")
    _validate_encoder_identity(encoder_identity, expected_encoder)

    reader_identity = _mapping(
        value.get("external_v321_reader_identity"),
        name="external_v321_reader_identity",
    )
    t7_model_config = _mapping(
        reader_identity.get("source_model_config"),
        name="T7 source_model_config",
    )
    _compare_config_subset(t7_model_config, _registered_t7_config(config), name="T7 config")
    t7_state = _state(value.get("t7_reader"), name="t7_reader")
    history_state = _state(value.get("history_belief_head"), name="history_belief_head")
    t7_hash = state_dict_sha256(t7_state)
    expected_t7_hash = reader_identity.get("state_sha256")
    if expected_t7_hash != t7_hash:
        raise ContractError("V3.3 embedded T7 state differs from its source identity")

    torch_device = torch.device(device)
    t7_reader = T7BeliefReader(t7_model_config).to(torch_device)
    history = HistoryBeliefHead(history_config, successor_feature_dim=TARGET_COUNT).to(torch_device)
    t7_reader.load_state_dict(t7_state, strict=True)
    history.load_state_dict(history_state, strict=True)
    t7_reader.eval().requires_grad_(False)
    history.eval().requires_grad_(False)
    if any(parameter.requires_grad for parameter in t7_reader.parameters()):
        raise ContractError("a T7 parameter remained trainable")

    model_identity = _mapping(value.get("model_identity"), name="V3.3 model_identity")
    if model_identity.get("contract") != "action-jepa-v3.3-noisy-history-models-v2":
        raise ContractError("V3.3 model architecture contract differs")
    if model_identity.get("history_model_config") != dict(history_config):
        raise ContractError("V3.3 model identity/history config differs")
    counts = _mapping(model_identity.get("parameter_counts"), name="V3.3 parameter counts")
    if counts.get("history_belief_head") != parameter_count(history):
        raise ContractError("V3.3 HistoryGRU parameter identity differs")
    if counts.get("external_v3_2_1_t7_reader") != parameter_count(t7_reader):
        raise ContractError("V3.3 T7 parameter identity differs")

    return V33ReaderBundle(
        seed=int(expected_seed),
        checkpoint_path=source.resolve(),
        checkpoint_sha256=file_sha256(source),
        source_protocol_id=str(value["protocol_id"]),
        source_config_sha256=source_config_hash,
        encoder_identity=dict(encoder_identity),
        t7_model_config=dict(t7_model_config),
        history_model_config=dict(history_config),
        t7_reader=t7_reader,
        history_belief_head=history,
        t7_state_sha256=t7_hash,
        history_state_sha256=state_dict_sha256(history_state),
    )


def load_v33_checkpoint_grid(
    checkpoint_dir: str | Path,
    *,
    config: Mapping[str, Any],
    device: str | torch.device = "cpu",
) -> dict[int, V33ReaderBundle]:
    registered = _mapping(
        _mapping(config.get("upstream"), name="upstream config").get("v3_3_reader_bundle"),
        name="V3.3 registration",
    )
    seeds = tuple(int(seed) for seed in registered.get("seeds", ()))
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise ContractError("Stage 1B requires exactly five distinct V3.3 seeds")
    directory = Path(checkpoint_dir)
    expected = {f"seed_{seed}.pt" for seed in seeds}
    observed = {path.name for path in directory.glob("seed_*.pt")}
    if observed != expected:
        raise ContractError("V3.3 checkpoint directory does not contain the exact seed grid")
    bundles = {
        seed: load_v33_checkpoint(
            directory / f"seed_{seed}.pt",
            expected_seed=seed,
            config=config,
            device=device,
        )
        for seed in seeds
    }
    config_hashes = {bundle.source_config_sha256 for bundle in bundles.values()}
    encoder_ids = {
        json.dumps(bundle.encoder_identity, sort_keys=True, separators=(",", ":"))
        for bundle in bundles.values()
    }
    t7_configs = {
        json.dumps(bundle.t7_model_config, sort_keys=True, separators=(",", ":"))
        for bundle in bundles.values()
    }
    history_configs = {
        json.dumps(bundle.history_model_config, sort_keys=True, separators=(",", ":"))
        for bundle in bundles.values()
    }
    identities = (config_hashes, encoder_ids, t7_configs, history_configs)
    if any(len(values) != 1 for values in identities):
        raise ContractError("the five V3.3 checkpoints are not one seed-matched model grid")
    return bundles
