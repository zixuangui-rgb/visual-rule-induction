"""Decision-record and frozen-latent adapters for J8."""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from . import (
    CANONICAL_ACTIONS,
    ContractError,
    require_arm,
    require_canonical_actions,
)

if TYPE_CHECKING:
    from .soft_prefix import PolicyPrefixSample


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ContractError(f"blank JSONL row at {source}:{line_number}")
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ContractError(f"JSONL row is not an object at {source}:{line_number}")
            rows.append(value)
    return rows


@dataclass(frozen=True)
class DecisionRecord:
    """One teacher action at one point in an observed short trajectory."""

    sample_id: str
    root_id: str
    scenario_id: str
    split: str
    decision_index: int
    support_frame_ids: tuple[str, str, str]
    support_actions: tuple[str, str]
    query_frame_ids: tuple[str, ...]
    query_actions: tuple[str, ...]
    task_instruction: str
    target_action: str

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> DecisionRecord:
        try:
            support_frame_ids = tuple(str(item) for item in row["support_frame_ids"])
            query_frame_ids = tuple(str(item) for item in row["query_frame_ids"])
            support_actions = require_canonical_actions(
                row["support_actions"], label="support_actions"
            )
            query_actions = require_canonical_actions(
                row["query_actions"], label="query_actions"
            )
            record = cls(
                sample_id=str(row["sample_id"]),
                root_id=str(row["root_id"]),
                scenario_id=str(row["scenario_id"]),
                split=str(row["split"]),
                decision_index=int(row["decision_index"]),
                support_frame_ids=support_frame_ids,  # type: ignore[arg-type]
                support_actions=support_actions,  # type: ignore[arg-type]
                query_frame_ids=query_frame_ids,
                query_actions=query_actions,
                task_instruction=str(row["task_instruction"]),
                target_action=str(row["target_action"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError(f"invalid decision record: {exc}") from exc
        record.validate()
        return record

    def validate(self) -> None:
        if not all((self.sample_id, self.root_id, self.scenario_id, self.split)):
            raise ContractError("decision identity fields must be non-empty")
        if self.decision_index < 0:
            raise ContractError("decision_index must be non-negative")
        if len(self.support_frame_ids) != 3 or len(self.support_actions) != 2:
            raise ContractError("support must be H0,a0,H1,a1,H2")
        if self.support_actions != ("INTERACT", "INTERACT"):
            raise ContractError("registered support actions must be INTERACT, INTERACT")
        # Repeated states are semantically necessary: under ``open_only`` the
        # second INTERACT can leave H2 exactly equal to H1.  Ordering and
        # length, not artificial frame uniqueness, define the support history.
        if not self.query_frame_ids or len(self.query_actions) + 1 != len(self.query_frame_ids):
            raise ContractError("query must be the complete Q0,a0,...,Qt history")
        if self.decision_index != len(self.query_actions):
            raise ContractError("decision_index must equal the number of prior query actions")
        if any(not frame_id for frame_id in (*self.support_frame_ids, *self.query_frame_ids)):
            raise ContractError("frame IDs must be non-empty")
        if not self.task_instruction.strip():
            raise ContractError("public task instruction is empty")
        if self.target_action not in CANONICAL_ACTIONS:
            raise ContractError("target_action is not canonical")


class NpyLatentStore:
    """Resolve a full J8 latent registry, never an unattested minimal manifest."""

    def __init__(
        self,
        source: str | Path,
        *,
        expected_encoder_identity_sha256: str | None = None,
    ):
        from .latents import latent_cache_identity, load_latent_registry

        self.source = Path(source)
        self._paths: dict[str, Path] = {}
        self._sha256: dict[str, str] = {}
        self._artifacts: dict[str, Any] = {}
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        if self.source.is_file():
            registry = load_latent_registry(self.source)
            identity = latent_cache_identity(self.source)
            if (
                expected_encoder_identity_sha256 is not None
                and identity["encoder_identity_sha256"] != expected_encoder_identity_sha256
            ):
                raise ContractError("latent manifest uses a different encoder identity")
            for frame_id, artifact in registry.items():
                self._paths[frame_id] = artifact.path
                self._sha256[frame_id] = artifact.latent_sha256
                self._artifacts[frame_id] = artifact
            self._identity = {"mode": "manifest", **identity}
        elif not self.source.is_dir():
            raise ContractError(f"latent source does not exist: {self.source}")
        else:
            self._identity = {
                "mode": "directory",
                "path_recorded_at_runtime": str(self.source),
            }

    def path_for(self, frame_id: str) -> Path:
        if self._paths:
            try:
                return self._paths[frame_id]
            except KeyError as exc:
                raise ContractError(f"latent manifest lacks frame {frame_id}") from exc
        path = self.source / f"{frame_id}.npy"
        if not path.is_file():
            raise ContractError(f"latent file does not exist: {path}")
        return path

    def artifact_for(self, frame_id: str) -> Any:
        """Return registered source provenance for one formal cached latent."""

        if not self._artifacts:
            raise ContractError("source provenance requires a formal latent manifest")
        try:
            return self._artifacts[frame_id]
        except KeyError as exc:
            raise ContractError(f"latent manifest lacks frame {frame_id}") from exc

    def load(self, frame_id: str) -> np.ndarray:
        if frame_id in self._cache:
            value = self._cache.pop(frame_id)
            self._cache[frame_id] = value
            return value
        path = self.path_for(frame_id)
        expected = self._sha256.get(frame_id)
        if expected is not None:
            from .common import sha256_file

            if sha256_file(path) != expected:
                raise ContractError(f"latent {frame_id} differs from its manifest")
        value = np.load(path, allow_pickle=False)
        if value.shape != (49, 768) or not np.issubdtype(value.dtype, np.floating):
            raise ContractError(f"latent {frame_id} must be floating [49,768]")
        result = np.asarray(value, dtype=np.float32)
        if not np.isfinite(result).all():
            raise ContractError(f"latent {frame_id} contains non-finite values")
        result.setflags(write=False)
        self._cache[frame_id] = result
        if len(self._cache) > 1024:
            self._cache.popitem(last=False)
        return result

    @property
    def identity(self) -> dict[str, Any]:
        return dict(self._identity)


def load_registered_decision_records(
    path: str | Path,
    *,
    split: str,
    expected_roots: int,
    decisions_per_root: int,
) -> list[DecisionRecord]:
    """Load one registered split and verify its fixed training/evaluation grid."""

    all_records = load_decision_records(path)
    audit_root_disjoint(all_records)
    records = [record for record in all_records if record.split == split]
    if not records:
        raise ContractError(f"decision records do not contain split {split!r}")
    by_root: dict[str, list[DecisionRecord]] = {}
    for record in records:
        by_root.setdefault(record.root_id, []).append(record)
    if len(by_root) != expected_roots or len(records) != expected_roots * decisions_per_root:
        raise ContractError("registered decision split denominator differs")
    for root_records in by_root.values():
        if len(root_records) != decisions_per_root:
            raise ContractError("one root has the wrong decision denominator")
        by_scenario: dict[str, list[DecisionRecord]] = {}
        for record in root_records:
            by_scenario.setdefault(record.scenario_id, []).append(record)
        if len(by_scenario) != decisions_per_root // 2:
            raise ContractError("one root has the wrong scenario denominator")
        for scenario_records in by_scenario.values():
            if len(scenario_records) != 2:
                raise ContractError("one scenario must contribute exactly two decisions")
            targets = [record.target_action for record in scenario_records]
            if (
                targets.count("INTERACT") != 1
                or sum(target.startswith("MOVE_") for target in targets) != 1
            ):
                raise ContractError(
                    "one scenario must contain one MOVE and one INTERACT target"
                )
            if len({record.decision_index for record in scenario_records}) != 2:
                raise ContractError("scenario decision indices must be distinct")
    return records


def load_decision_records(
    path: str | Path,
    *,
    splits: Sequence[str] | None = None,
) -> list[DecisionRecord]:
    requested = {str(split) for split in splits} if splits is not None else None
    records = [DecisionRecord.from_mapping(row) for row in _read_jsonl(path)]
    if requested is not None:
        records = [record for record in records if record.split in requested]
    if not records:
        raise ContractError("no decision records matched the requested split")
    sample_ids = [record.sample_id for record in records]
    if len(set(sample_ids)) != len(sample_ids):
        raise ContractError("decision sample IDs are duplicated")
    return records


def audit_root_disjoint(records: Sequence[DecisionRecord]) -> dict[str, Any]:
    """Fail if any root is split across train/dev/confirmation/preflight."""

    root_splits: dict[str, set[str]] = {}
    for record in records:
        root_splits.setdefault(record.root_id, set()).add(record.split)
    leaked = {root: sorted(splits) for root, splits in root_splits.items() if len(splits) > 1}
    if leaked:
        raise ContractError(f"root leakage across splits: {leaked}")
    by_split: dict[str, set[str]] = {}
    for root, splits in root_splits.items():
        split = next(iter(splits))
        by_split.setdefault(split, set()).add(root)
    return {
        "records": len(records),
        "roots": len(root_splits),
        "roots_by_split": {split: len(roots) for split, roots in sorted(by_split.items())},
    }


class PolicyExampleFactory:
    """Build either arm while keeping observed support/query history identical."""

    def __init__(
        self,
        *,
        arm: str,
        latent_store: NpyLatentStore,
        system_prompt: str,
        predictor: Any | None = None,
        predictor_residual_scale: float | None = None,
        device: Any = "cpu",
    ) -> None:
        self.arm = require_arm(arm)
        self.latent_store = latent_store
        self.system_prompt = str(system_prompt)
        self.predictor = predictor
        self.predictor_residual_scale = predictor_residual_scale
        self.device = device
        if not self.system_prompt.strip():
            raise ContractError("system prompt is empty")
        if self.arm == "predicted_branches":
            if predictor is None or predictor_residual_scale is None:
                raise ContractError("predicted arm requires one frozen J2f predictor")
        elif predictor is not None:
            raise ContractError("current_repeat arm must not call J2f")

    def _build(
        self,
        record: DecisionRecord,
        *,
        support_frame_ids: Sequence[str],
        branch_mode: str,
        branch_action_source_map: Mapping[str, str],
    ) -> PolicyPrefixSample:
        from .soft_prefix import PolicyPrefixSample

        support = tuple(self.latent_store.load(str(frame_id)) for frame_id in support_frame_ids)
        if len(support) != 3:
            raise ContractError("controlled support must contain exactly three frames")
        query = tuple(self.latent_store.load(frame_id) for frame_id in record.query_frame_ids)
        current = query[-1]
        if branch_mode == "current_repeat":
            raw_branches = {action: current.copy() for action in CANONICAL_ACTIONS}
        elif branch_mode == "predicted":
            if self.predictor is None or self.predictor_residual_scale is None:
                raise ContractError("predicted branch mode requires frozen J2f")
            try:
                import torch
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError("predicted branch construction requires PyTorch") from exc
            from .predictor_model import encode_support_context, predict_five_action_branches

            support_tensor = torch.as_tensor(
                np.stack(support), dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            current_tensor = torch.as_tensor(
                current, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            with torch.inference_mode():
                context = encode_support_context(
                    self.predictor, support_tensor, record.support_actions
                )
                predicted = predict_five_action_branches(
                    self.predictor,
                    context,
                    current_tensor,
                    residual_scale=float(self.predictor_residual_scale),
                )
            raw_branches = {
                action: predicted[action][0].detach().float().cpu().numpy()
                for action in CANONICAL_ACTIONS
            }
        else:
            raise ContractError("unknown branch construction mode")
        if set(branch_action_source_map) != set(CANONICAL_ACTIONS) or set(
            branch_action_source_map.values()
        ) != set(CANONICAL_ACTIONS):
            raise ContractError("branch action source map must be a permutation")
        branches = {
            action: raw_branches[str(branch_action_source_map[action])]
            for action in CANONICAL_ACTIONS
        }
        sample = PolicyPrefixSample(
            sample_id=record.sample_id,
            system_prompt=self.system_prompt,
            task_instruction=record.task_instruction,
            support_frames=support,  # type: ignore[arg-type]
            support_actions=record.support_actions,
            query_frames=query,
            query_actions=record.query_actions,
            branch_frames=branches,
            target_action=record.target_action,
        )
        sample.validate()
        return sample

    def build(self, record: DecisionRecord) -> PolicyPrefixSample:
        mode = "current_repeat" if self.arm == "current_repeat" else "predicted"
        return self._build(
            record,
            support_frame_ids=record.support_frame_ids,
            branch_mode=mode,
            branch_action_source_map={action: action for action in CANONICAL_ACTIONS},
        )

    def build_controlled(
        self,
        record: DecisionRecord,
        plan: Mapping[str, Any],
    ) -> PolicyPrefixSample:
        """Apply a frozen mechanism-control plan to a predicted-arm checkpoint."""

        if self.arm != "predicted_branches":
            raise ContractError("mechanism controls require the predicted-branches factory")
        if str(plan.get("sample_id")) != record.sample_id:
            raise ContractError("control plan is bound to another decision")
        control = str(plan.get("control"))
        if control == "current_repeat":
            branch_mode = "current_repeat"
        elif control in {"action_shuffled", "cross_rule_history"}:
            branch_mode = "predicted"
        else:
            raise ContractError("unknown mechanism control")
        support_ids = plan.get("support_frame_ids")
        source_map = plan.get("branch_action_source_map")
        if not isinstance(support_ids, Sequence) or isinstance(support_ids, (str, bytes)):
            raise ContractError("control plan support frame IDs differ")
        if not isinstance(source_map, Mapping):
            raise ContractError("control plan branch map differs")
        return self._build(
            record,
            support_frame_ids=[str(value) for value in support_ids],
            branch_mode=branch_mode,
            branch_action_source_map={
                str(key): str(value) for key, value in source_map.items()
            },
        )


__all__ = [
    "DecisionRecord",
    "NpyLatentStore",
    "PolicyExampleFactory",
    "audit_root_disjoint",
    "load_decision_records",
    "load_registered_decision_records",
]
