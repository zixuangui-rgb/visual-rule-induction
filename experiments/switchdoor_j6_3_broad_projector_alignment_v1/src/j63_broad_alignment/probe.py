from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import torch
    from torch import nn
    from torch.nn import functional
except ImportError as exc:  # pragma: no cover - server dependency
    raise RuntimeError("recoverability diagnostic requires PyTorch") from exc

from .common import ContractError, read_json, read_jsonl, write_json, write_jsonl
from .config import PROTOCOL_ID, RULE_IDS, load_config
from .latent import LatentStore
from .projector import (
    build_projector,
    load_projector_checkpoint,
    projector_artifact_path,
)

try:
    from visual_rule_baseline.core import (
        RULE_BY_ID,
        Action,
        Color,
        execute,
        spec_from_mapping,
    )
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("visual_rule_baseline must be installed") from exc


@dataclass(frozen=True)
class ProbeExample:
    example_id: str
    root_id: str
    split: str
    frame: Any
    targets: tuple[int, int, int, int]


class TokenReadoutProbe(nn.Module):
    """Same hidden-width readout family for raw and projected token sets."""

    def __init__(
        self,
        input_width: int,
        hidden_width: int,
        *,
        readout_queries: int = 4,
        attention_heads: int = 4,
    ) -> None:
        super().__init__()
        if readout_queries <= 0 or attention_heads <= 0:
            raise ContractError(
                "probe query and attention-head counts must be positive"
            )
        if hidden_width % attention_heads != 0:
            raise ContractError("probe hidden width must divide by attention heads")
        self.input_norm = nn.LayerNorm(input_width)
        self.input_projection = nn.Linear(input_width, hidden_width)
        self.queries = nn.Parameter(torch.empty(1, readout_queries, hidden_width))
        self.attention = nn.MultiheadAttention(
            hidden_width, attention_heads, batch_first=True, dropout=0.0
        )
        output_width = hidden_width * readout_queries
        self.heads = nn.ModuleList(
            [
                nn.Linear(output_width, 49),
                nn.Linear(output_width, 3),
                nn.Linear(output_width, 2),
                nn.Linear(output_width, 2),
            ]
        )
        nn.init.normal_(self.queries, mean=0.0, std=0.02)

    def forward(self, tokens: Any) -> tuple[Any, Any, Any, Any]:
        if not isinstance(tokens, torch.Tensor) or tokens.ndim != 3:
            raise ContractError("probe input must have shape [B,T,D]")
        values = self.input_projection(self.input_norm(tokens))
        queries = self.queries.expand(tokens.shape[0], -1, -1)
        pooled, _ = self.attention(queries, values, values, need_weights=False)
        flat = pooled.flatten(1)
        return tuple(head(flat) for head in self.heads)  # type: ignore[return-value]


def _selected_root_ids(data_dir: Path, split: str) -> set[str]:
    return {
        str(row["root_id"])
        for row in read_jsonl(data_dir / "private" / f"rule_targets_{split}.jsonl")
    }


def _probe_examples(
    upstream_data: Path,
    data_dir: Path,
    store: LatentStore,
    split: str,
) -> list[ProbeExample]:
    selected_roots = _selected_root_ids(data_dir, split)
    roots = [
        row
        for row in read_jsonl(upstream_data / "private" / "roots.jsonl")
        if row.get("root_id") in selected_roots
    ]
    if {str(row["root_id"]) for row in roots} != selected_roots:
        raise ContractError("probe roots do not join to upstream roots")
    result: list[ProbeExample] = []
    for root in roots:
        root_id = str(root["root_id"])
        spec = spec_from_mapping(root["world_spec"])
        actions = tuple(str(value) for value in root["actions"])
        action_values = tuple(Action(value) for value in actions)
        sequences = root["frame_sequences"]
        for rule_id in RULE_IDS:
            states = execute(spec, action_values, RULE_BY_ID[rule_id])
            frame_ids = sequences[rule_id]
            if len(states) != len(frame_ids):
                raise ContractError("probe replay and frame sequence differ")
            indices = sorted(
                {0, len(states) // 3, (2 * len(states)) // 3, len(states) - 1}
            )
            for frame_index in indices:
                state = states[frame_index]
                switch = spec.switch_at(state.agent)
                switch_id = 0 if switch is None else 1 if switch is Color.RED else 2
                result.append(
                    ProbeExample(
                        example_id=f"{root_id}:{rule_id}:{frame_index}",
                        root_id=root_id,
                        split=split,
                        frame=store.load(str(frame_ids[frame_index])),
                        targets=(
                            state.agent.row * 7 + state.agent.col,
                            switch_id,
                            int(state.red_door_open),
                            int(state.blue_door_open),
                        ),
                    )
                )
    return result


def _representations(
    examples: Sequence[ProbeExample],
    *,
    representation: str,
    projector: Any | None,
    device: Any,
) -> Any:
    frames = torch.stack([torch.as_tensor(item.frame) for item in examples]).to(device)
    if representation == "raw_jepa_latent":
        return frames.float()
    if representation != "projected_soft_tokens" or projector is None:
        raise ContractError("projected representation requires a projector")
    projector.eval()
    with torch.no_grad():
        return projector.base_tokens(frames).float()


def run_recoverability_probe(
    *,
    config_path: str | Path,
    upstream_data: str | Path,
    data_dir: str | Path,
    latent_dir: str | Path,
    representation: str,
    projector_path: str | Path | None,
    output_dir: str | Path,
    device: str,
    batch_size: int,
) -> dict[str, Any]:
    config = load_config(config_path)
    diagnostic = config["recoverability_diagnostic"]
    if representation not in diagnostic["representations"]:
        raise ContractError("unknown probe representation")
    if batch_size <= 0:
        raise ContractError("probe batch size must be positive")
    store = LatentStore(upstream_data, data_dir, latent_dir, config)
    target_device = torch.device(device)
    projector = None
    projector_identity = None
    input_width = 768
    if representation == "projected_soft_tokens":
        if projector_path is None:
            raise ContractError("projected probe requires --projector")
        artifact = projector_artifact_path(projector_path)
        raw = torch.load(artifact, map_location="cpu", weights_only=False)
        metadata = raw.get("metadata") if isinstance(raw, Mapping) else None
        if isinstance(metadata, Mapping):
            input_width = int(metadata["llm_hidden_size"])
        else:
            sibling = read_json(artifact.parent / "training_meta.json")
            model_meta = sibling.get("model")
            if not isinstance(model_meta, Mapping) or not isinstance(
                model_meta.get("hidden_size"), int
            ):
                raise ContractError("plain projector checkpoint lacks hidden size")
            input_width = int(model_meta["hidden_size"])
        projector = build_projector(config, input_width).to(target_device)
        projector_identity = load_projector_checkpoint(projector, projector_path)
        for parameter in projector.parameters():
            parameter.requires_grad_(False)
    train = _probe_examples(Path(upstream_data), Path(data_dir), store, "train")
    dev = _probe_examples(Path(upstream_data), Path(data_dir), store, "dev")
    confirmation = _probe_examples(
        Path(upstream_data), Path(data_dir), store, "confirmation"
    )
    seed = int(diagnostic["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    probe = TokenReadoutProbe(
        input_width,
        int(diagnostic["hidden_width"]),
        readout_queries=int(diagnostic["readout_queries"]),
        attention_heads=int(diagnostic["attention_heads"]),
    ).to(target_device)
    optimizer = torch.optim.AdamW(
        probe.parameters(), lr=float(diagnostic["learning_rate"]), weight_decay=0.01
    )
    for epoch in range(int(diagnostic["epochs"])):
        order = list(range(len(train)))
        random.Random(seed + epoch * 1009).shuffle(order)
        probe.train()
        for start in range(0, len(order), batch_size):
            batch = [train[index] for index in order[start : start + batch_size]]
            values = _representations(
                batch,
                representation=representation,
                projector=projector,
                device=target_device,
            )
            targets = torch.tensor(
                [item.targets for item in batch], dtype=torch.long, device=target_device
            )
            logits = probe(values)
            loss = sum(
                functional.cross_entropy(value, targets[:, index])
                for index, value in enumerate(logits)
            ) / len(logits)
            if not torch.isfinite(loss):
                raise ContractError("probe training loss is non-finite")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    reports: dict[str, Any] = {}
    for split, examples in (("dev", dev), ("confirmation", confirmation)):
        probe.eval()
        rows: list[dict[str, Any]] = []
        with torch.no_grad():
            for start in range(0, len(examples), batch_size):
                batch = examples[start : start + batch_size]
                values = _representations(
                    batch,
                    representation=representation,
                    projector=projector,
                    device=target_device,
                )
                predicted = [
                    value.argmax(dim=-1).cpu().tolist() for value in probe(values)
                ]
                for index, item in enumerate(batch):
                    exact = [
                        predicted[field][index] == item.targets[field]
                        for field in range(4)
                    ]
                    rows.append(
                        {
                            "example_id": item.example_id,
                            "root_id": item.root_id,
                            "split": split,
                            "field_exact": exact,
                            "all_fields_exact": all(exact),
                        }
                    )
        rows_path = output / f"{split}_records.jsonl"
        write_jsonl(rows_path, rows)
        by_root: dict[str, list[bool]] = defaultdict(list)
        for row in rows:
            by_root[str(row["root_id"])].append(bool(row["all_fields_exact"]))
        reports[split] = {
            "examples": len(rows),
            "roots": len(by_root),
            "root_macro_all_fields_exact": sum(
                sum(values) / len(values) for values in by_root.values()
            )
            / len(by_root),
            "field_exact": [
                sum(bool(row["field_exact"][field]) for row in rows) / len(rows)
                for field in range(4)
            ],
        }
    report = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "diagnostic": "supervised_recoverability_not_mutual_information",
        "representation": representation,
        "projector_identity": projector_identity,
        "latent_identity": store.identity,
        "seed": seed,
        "results": reports,
        "performance_gate": None,
    }
    write_json(output / "report.json", report)
    return report
