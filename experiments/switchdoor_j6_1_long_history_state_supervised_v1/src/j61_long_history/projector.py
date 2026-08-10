from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

try:
    import torch
    from torch import nn
    from torch.nn import functional
except ImportError as exc:  # pragma: no cover - installed on the execution server
    raise RuntimeError("projector requires PyTorch") from exc


ACTION_NAMES = (
    "START",
    "MOVE_UP",
    "MOVE_DOWN",
    "MOVE_LEFT",
    "MOVE_RIGHT",
    "INTERACT",
)

STATE_FIELDS = (
    "agent_position",
    "red_switch_position",
    "blue_switch_position",
    "red_door_position",
    "red_door_state",
    "blue_door_position",
    "blue_door_state",
)


def fixed_sinusoidal_encoding(length: int, width: int) -> Any:
    """Return a deterministic absolute-time table shaped ``[length, width]``."""

    if length <= 0 or width <= 0:
        raise ValueError("sinusoidal encoding dimensions must be positive")
    positions = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    even_width = (width + 1) // 2
    exponent = torch.arange(even_width, dtype=torch.float32)
    exponent = exponent * (-math.log(10_000.0) / max(1, even_width - 1))
    angles = positions * torch.exp(exponent).unsqueeze(0)
    table = torch.zeros(length, width, dtype=torch.float32)
    table[:, 0::2] = torch.sin(angles[:, : table[:, 0::2].shape[1]])
    table[:, 1::2] = torch.cos(angles[:, : table[:, 1::2].shape[1]])
    return table


class LatentResamplerProjector(nn.Module):
    """Shared per-frame resampler and LLM-width lift, without temporal mixing.

    The returned ``base`` tokens are the actual 16-token LLM-width state basis.
    Direct state supervision attaches to that basis *before* time and incoming-
    action context is added.  Frames never attend to one another in this module.
    """

    def __init__(
        self,
        *,
        latent_dim: int,
        llm_hidden_size: int,
        soft_tokens_per_frame: int,
        attention_heads: int,
        mlp_width: int,
        dropout: float = 0.0,
        patch_count: int = 49,
        max_history_frames: int = 11,
        action_names: Sequence[str] = ACTION_NAMES,
        use_time_action_context: bool = True,
    ) -> None:
        super().__init__()
        if min(
            latent_dim,
            llm_hidden_size,
            soft_tokens_per_frame,
            attention_heads,
            mlp_width,
            patch_count,
            max_history_frames,
        ) <= 0:
            raise ValueError("projector dimensions must be positive")
        if latent_dim % attention_heads:
            raise ValueError("latent_dim must be divisible by attention_heads")
        normalized_actions = tuple(str(value) for value in action_names)
        if not normalized_actions or normalized_actions[0] != "START":
            raise ValueError("action_names must begin with START")
        if len(set(normalized_actions)) != len(normalized_actions):
            raise ValueError("action_names must be unique")

        self.latent_dim = latent_dim
        self.llm_hidden_size = llm_hidden_size
        self.soft_tokens_per_frame = soft_tokens_per_frame
        self.patch_count = patch_count
        self.max_history_frames = max_history_frames
        self.action_names = normalized_actions
        self.action_to_id = {
            action: index for index, action in enumerate(self.action_names)
        }
        self.use_time_action_context = bool(use_time_action_context)

        self.patch_position = nn.Parameter(torch.empty(1, patch_count, latent_dim))
        self.query_tokens = nn.Parameter(
            torch.empty(1, soft_tokens_per_frame, latent_dim)
        )
        self.patch_norm = nn.LayerNorm(latent_dim)
        self.attention = nn.MultiheadAttention(
            latent_dim,
            attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.query_norm = nn.LayerNorm(latent_dim)
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, mlp_width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_width, llm_hidden_size),
        )
        self.output_norm = nn.LayerNorm(llm_hidden_size)
        self.register_buffer(
            "time_encoding",
            fixed_sinusoidal_encoding(max_history_frames, llm_hidden_size),
            persistent=True,
        )
        self.reset_parameters()
        # Create the optional context pathway only after initializing the shared
        # resampler. This keeps the no-context four-token reference's active
        # parameter initialization matched to the original J6 bridge.
        self.action_embedding = nn.Embedding(len(self.action_names), llm_hidden_size)
        nn.init.normal_(self.action_embedding.weight, mean=0.0, std=0.02)

    def reset_parameters(self) -> None:
        nn.init.normal_(self.patch_position, mean=0.0, std=0.02)
        nn.init.normal_(self.query_tokens, mean=0.0, std=0.02)
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def base_tokens(self, frames: Any) -> Any:
        """Map independent ``[N,49,768]`` frames to ``[N,K,D_llm]``."""

        if not isinstance(frames, torch.Tensor) or frames.ndim != 3:
            raise ValueError("frames must be one tensor shaped [N,49,768]")
        if tuple(frames.shape[1:]) != (self.patch_count, self.latent_dim):
            raise ValueError(
                "frames must have trailing shape "
                f"{(self.patch_count, self.latent_dim)}"
            )
        if not torch.isfinite(frames).all():
            raise ValueError("frames contain non-finite values")
        dtype = self.patch_norm.weight.dtype
        patches = self.patch_norm(frames.to(dtype=dtype) + self.patch_position)
        queries = self.query_tokens.expand(frames.shape[0], -1, -1)
        pooled, _ = self.attention(
            queries,
            patches,
            patches,
            need_weights=False,
        )
        lifted = self.mlp(self.query_norm(pooled + queries))
        result = self.output_norm(lifted)
        if not torch.isfinite(result).all():
            raise ValueError("projector produced non-finite base soft tokens")
        return result

    def encode_action_ids(self, values: Sequence[str] | Any, *, device: Any) -> Any:
        if isinstance(values, torch.Tensor):
            result = values.to(device=device, dtype=torch.long)
        else:
            try:
                result = torch.tensor(
                    [self.action_to_id[str(value)] for value in values],
                    dtype=torch.long,
                    device=device,
                )
            except KeyError as exc:
                raise ValueError(f"unsupported incoming action: {exc.args[0]}") from exc
        if result.ndim != 1:
            raise ValueError("incoming actions must be a one-dimensional sequence")
        if result.numel() and (
            int(result.min().item()) < 0
            or int(result.max().item()) >= len(self.action_names)
        ):
            raise ValueError("incoming action ID lies outside the registered vocabulary")
        return result

    def add_time_action_context(
        self,
        base: Any,
        *,
        frame_indices: Sequence[int] | Any | None,
        incoming_actions: Sequence[str] | Any | None,
    ) -> Any:
        """Add explicit frame time and the action that produced each frame."""

        if not isinstance(base, torch.Tensor) or base.ndim != 3:
            raise ValueError("base tokens must have shape [N,K,D_llm]")
        expected = (self.soft_tokens_per_frame, self.llm_hidden_size)
        if tuple(base.shape[1:]) != expected:
            raise ValueError(f"base tokens must have trailing shape {expected}")
        if not self.use_time_action_context:
            return base
        count = int(base.shape[0])
        device = base.device
        if frame_indices is None:
            frame_ids = torch.zeros(count, dtype=torch.long, device=device)
        elif isinstance(frame_indices, torch.Tensor):
            frame_ids = frame_indices.to(device=device, dtype=torch.long)
        else:
            frame_ids = torch.tensor(frame_indices, dtype=torch.long, device=device)
        if frame_ids.ndim != 1 or frame_ids.numel() != count:
            raise ValueError("one frame index is required per projected frame")
        if frame_ids.numel() and (
            int(frame_ids.min().item()) < 0
            or int(frame_ids.max().item()) >= self.max_history_frames
        ):
            raise ValueError("frame index exceeds the registered history range")
        if incoming_actions is None:
            actions: Sequence[str] | Any = ("START",) * count
        else:
            actions = incoming_actions
        action_ids = self.encode_action_ids(actions, device=device)
        if action_ids.numel() != count:
            raise ValueError("one incoming action is required per projected frame")
        context = self.time_encoding.index_select(0, frame_ids).to(
            device=device, dtype=base.dtype
        )
        context = context + self.action_embedding(action_ids).to(dtype=base.dtype)
        result = base + context.unsqueeze(1)
        if not torch.isfinite(result).all():
            raise ValueError("time/action-conditioned soft tokens are non-finite")
        return result

    def forward(
        self,
        frames: Any,
        *,
        frame_indices: Sequence[int] | Any | None = None,
        incoming_actions: Sequence[str] | Any | None = None,
        return_base: bool = False,
    ) -> Any:
        base = self.base_tokens(frames)
        conditioned = self.add_time_action_context(
            base,
            frame_indices=frame_indices,
            incoming_actions=incoming_actions,
        )
        return (conditioned, base) if return_base else conditioned


def _position_index(value: Any, *, grid_size: int, label: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{label} is not a valid position")
    if isinstance(value, int):
        index = value
    elif isinstance(value, Mapping):
        if set(value) == {"row", "col"}:
            row, col = value["row"], value["col"]
        elif set(value) == {"r", "c"}:
            row, col = value["r"], value["c"]
        else:
            raise ValueError(f"{label} position mapping keys are unsupported")
        if any(isinstance(item, bool) or not isinstance(item, int) for item in (row, col)):
            raise ValueError(f"{label} row/col must be integers")
        index = row * grid_size + col
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        row, col = value
        if any(isinstance(item, bool) or not isinstance(item, int) for item in (row, col)):
            raise ValueError(f"{label} row/col must be integers")
        index = row * grid_size + col
    else:
        raise ValueError(f"{label} is not a supported position value")
    if not 0 <= index < grid_size * grid_size:
        raise ValueError(f"{label} lies outside the {grid_size}x{grid_size} grid")
    return index


def _door_state(value: Any, *, label: str) -> int:
    if value in (0, False, "closed"):
        return 0
    if value in (1, True, "open"):
        return 1
    raise ValueError(f"{label} must be open/closed or 1/0")


def state_targets_to_tensors(
    targets: Sequence[Mapping[str, Any]], *, grid_size: int, device: Any
) -> dict[str, Any]:
    """Validate seven-field gold states and build the five classifier targets."""

    if not targets:
        raise ValueError("state targets are empty")
    encoded = {
        "agent_position": [],
        "red_switch_position": [],
        "blue_switch_position": [],
        "red_door_joint": [],
        "blue_door_joint": [],
    }
    for target in targets:
        if set(target) != set(STATE_FIELDS):
            raise ValueError(
                "state target must contain exactly the registered seven fields"
            )
        agent = _position_index(
            target["agent_position"], grid_size=grid_size, label="agent_position"
        )
        red_switch = _position_index(
            target["red_switch_position"],
            grid_size=grid_size,
            label="red_switch_position",
        )
        blue_switch = _position_index(
            target["blue_switch_position"],
            grid_size=grid_size,
            label="blue_switch_position",
        )
        red_door = _position_index(
            target["red_door_position"],
            grid_size=grid_size,
            label="red_door_position",
        )
        blue_door = _position_index(
            target["blue_door_position"],
            grid_size=grid_size,
            label="blue_door_position",
        )
        red_state = _door_state(target["red_door_state"], label="red_door_state")
        blue_state = _door_state(
            target["blue_door_state"], label="blue_door_state"
        )
        encoded["agent_position"].append(agent)
        encoded["red_switch_position"].append(red_switch)
        encoded["blue_switch_position"].append(blue_switch)
        encoded["red_door_joint"].append(red_door * 2 + red_state)
        encoded["blue_door_joint"].append(blue_door * 2 + blue_state)
    return {
        key: torch.tensor(value, dtype=torch.long, device=device)
        for key, value in encoded.items()
    }


class ObservableStateHead(nn.Module):
    """A shallow mean-pool readout from the exact pre-context soft-token basis."""

    def __init__(
        self,
        *,
        soft_tokens_per_frame: int,
        llm_hidden_size: int,
        grid_size: int = 7,
    ) -> None:
        super().__init__()
        if min(soft_tokens_per_frame, llm_hidden_size, grid_size) <= 0:
            raise ValueError("state-head dimensions must be positive")
        self.soft_tokens_per_frame = soft_tokens_per_frame
        self.llm_hidden_size = llm_hidden_size
        self.grid_size = grid_size
        position_classes = grid_size * grid_size
        self.norm = nn.LayerNorm(llm_hidden_size)
        self.heads = nn.ModuleDict(
            {
                "agent_position": nn.Linear(llm_hidden_size, position_classes),
                "red_switch_position": nn.Linear(llm_hidden_size, position_classes),
                "blue_switch_position": nn.Linear(llm_hidden_size, position_classes),
                "red_door_joint": nn.Linear(llm_hidden_size, position_classes * 2),
                "blue_door_joint": nn.Linear(llm_hidden_size, position_classes * 2),
            }
        )

    def forward(self, base_tokens: Any) -> dict[str, Any]:
        if not isinstance(base_tokens, torch.Tensor) or base_tokens.ndim != 3:
            raise ValueError("state head expects [N,K,D_llm] base tokens")
        expected = (self.soft_tokens_per_frame, self.llm_hidden_size)
        if tuple(base_tokens.shape[1:]) != expected:
            raise ValueError(f"state-head input must have trailing shape {expected}")
        pooled = self.norm(base_tokens).mean(dim=1)
        logits = {name: head(pooled) for name, head in self.heads.items()}
        if any(not torch.isfinite(value).all() for value in logits.values()):
            raise ValueError("state head produced non-finite logits")
        return logits

    def loss(
        self,
        logits: Mapping[str, Any],
        targets: Sequence[Mapping[str, Any]],
    ) -> tuple[Any, dict[str, Any]]:
        if set(logits) != set(self.heads):
            raise ValueError("state logits differ from the five registered heads")
        device = next(iter(logits.values())).device
        encoded = state_targets_to_tensors(
            targets, grid_size=self.grid_size, device=device
        )
        components = {
            name: functional.cross_entropy(logits[name], encoded[name])
            for name in self.heads
        }
        loss = torch.stack(tuple(components.values())).mean()
        if not torch.isfinite(loss):
            raise ValueError("direct state loss is non-finite")
        return loss, components

    def decode(self, logits: Mapping[str, Any]) -> list[dict[str, int]]:
        """Decode classifier logits to the registered seven integer fields."""

        predictions = {
            name: value.argmax(dim=-1).detach().cpu().tolist()
            for name, value in logits.items()
        }
        count = len(predictions["agent_position"])
        rows: list[dict[str, int]] = []
        for index in range(count):
            red_joint = int(predictions["red_door_joint"][index])
            blue_joint = int(predictions["blue_door_joint"][index])
            rows.append(
                {
                    "agent_position": int(predictions["agent_position"][index]),
                    "red_switch_position": int(
                        predictions["red_switch_position"][index]
                    ),
                    "blue_switch_position": int(
                        predictions["blue_switch_position"][index]
                    ),
                    "red_door_position": red_joint // 2,
                    "red_door_state": red_joint % 2,
                    "blue_door_position": blue_joint // 2,
                    "blue_door_state": blue_joint % 2,
                }
            )
        return rows
