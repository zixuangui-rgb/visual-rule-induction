from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .domain import RULE_FIELDS, RULE_ORDER, canonical_rule_target
from .errors import ContractError
from .history import HistoryInput, assemble_history
from .io import is_sha256, read_json, read_jsonl, sha256_file, sha256_json


@dataclass(frozen=True, slots=True)
class RuleExample:
    sample_id: str
    root_id: str
    split: str
    stratum: str
    gold_rule_id: str
    frame_ids: tuple[str, ...]
    actions: tuple[str, ...]
    target_text: str
    latent_dir: Path
    feature_hashes: Mapping[str, str]

    def load_history(self) -> HistoryInput:
        frames: list[np.ndarray] = []
        for frame_id in self.frame_ids:
            path = self.latent_dir / f"{frame_id}.npy"
            expected = self.feature_hashes.get(frame_id)
            if not isinstance(expected, str) or sha256_file(path) != expected:
                raise ContractError(f"latent identity differs for frame {frame_id}")
            try:
                value = np.load(path, allow_pickle=False)
            except Exception as exc:
                raise ContractError(
                    f"could not load latent for frame {frame_id}"
                ) from exc
            frames.append(value)
        return assemble_history(np.stack(frames), self.actions)

    def model_payload(self) -> dict[str, Any]:
        """Return only model-visible history; private IDs and labels stay outside."""

        history = self.load_history()
        return {
            "frames": history.frames,
            "actions": history.actions,
            "frame_indices": history.frame_indices,
            "incoming_actions": history.incoming_actions,
        }


@dataclass(frozen=True, slots=True)
class PublicRuleInput:
    """A backend-safe view with no root, split, label, or target text."""

    record_key: str
    frame_ids: tuple[str, ...]
    actions: tuple[str, ...]
    latent_dir: Path
    feature_hashes: Mapping[str, str]

    def model_input_payload(self) -> dict[str, Any]:
        frames: list[np.ndarray] = []
        for frame_id in self.frame_ids:
            path = self.latent_dir / f"{frame_id}.npy"
            expected = self.feature_hashes.get(frame_id)
            if not isinstance(expected, str) or sha256_file(path) != expected:
                raise ContractError(f"latent identity differs for frame {frame_id}")
            frames.append(np.load(path, allow_pickle=False))
        history = assemble_history(np.stack(frames), self.actions)
        return {
            "frames": history.frames,
            "actions": history.actions,
            "frame_indices": history.frame_indices,
            "incoming_actions": history.incoming_actions,
        }


@dataclass(frozen=True, slots=True)
class RuleTrainingInput:
    """Public history plus teacher-forcing label, without private identities."""

    public: PublicRuleInput
    supervision_target: str


def sanitize_rule_examples(
    examples: Sequence[RuleExample], *, include_supervision: bool
) -> tuple[list[PublicRuleInput] | list[RuleTrainingInput], dict[str, RuleExample]]:
    public: list[PublicRuleInput] = []
    private: dict[str, RuleExample] = {}
    for index, example in enumerate(examples):
        record_key = f"item_{index:08d}"
        item = PublicRuleInput(
            record_key=record_key,
            frame_ids=example.frame_ids,
            actions=example.actions,
            latent_dir=example.latent_dir,
            feature_hashes=example.feature_hashes,
        )
        public.append(item)
        private[record_key] = example
    if include_supervision:
        return [
            RuleTrainingInput(
                public=item,
                supervision_target=private[item.record_key].target_text,
            )
            for item in public
        ], private
    return public, private


def _verify_source_receipt(
    data_dir: Path, config: Mapping[str, Any], formal: bool
) -> None:
    receipt = read_json(data_dir / "data_receipt.json")
    allowed_protocols = config["data"]["source_protocol_ids"]
    if (
        receipt.get("schema_version") != 1
        or receipt.get("protocol_id") not in allowed_protocols
        or receipt.get("data_contract_sha256")
        != config["data"]["source_data_contract_sha256"]
        or receipt.get("formal") is not formal
        or receipt.get("performance_gate") is not None
    ):
        raise ContractError("source data receipt identity or formal status differs")
    files = receipt.get("files")
    audit = receipt.get("audit")
    if not isinstance(files, Mapping) or not isinstance(audit, Mapping):
        raise ContractError("source data receipt lacks files or audit")
    required_audits = (
        "public_private_join_pass",
        "root_orbit_png_isolation_pass",
        "symbolic_replay_and_task_state_pass",
    )
    if any(audit.get(name) is not True for name in required_audits):
        raise ContractError("source data receipt lacks required validity evidence")
    actual_jsonl = {
        path.relative_to(data_dir).as_posix()
        for path in data_dir.rglob("*.jsonl")
        if path.is_file()
    }
    if set(files) != actual_jsonl:
        raise ContractError("source receipt does not bind every and only JSONL file")
    for name, metadata in files.items():
        relative = Path(str(name))
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not isinstance(metadata, Mapping)
        ):
            raise ContractError("source receipt contains an unsafe file entry")
        path = data_dir / relative
        rows = read_jsonl(path)
        if metadata.get("rows") != len(rows) or metadata.get("sha256") != sha256_file(
            path
        ):
            raise ContractError("source JSONL differs from its receipt")


def _load_feature_hashes(
    data_dir: Path, latent_dir: Path, config: Mapping[str, Any]
) -> dict[str, str]:
    contract = read_json(latent_dir / "FEATURE_CONTRACT.json")
    if contract != config["encoder"]["feature_contract"]:
        raise ContractError("latent feature contract differs")
    if (
        sha256_json(config["encoder"]["feature_contract"])
        != config["encoder"]["feature_contract_semantic_sha256"]
    ):
        raise ContractError("registered feature-contract semantic identity differs")
    index = read_json(latent_dir / "FEATURE_INDEX.json")
    if (
        index.get("schema_version") != 1
        or index.get("feature_shape") != [49, 768]
        or index.get("dtype") != "float16"
        or not isinstance(index.get("frame_feature_sha256"), Mapping)
    ):
        raise ContractError("latent feature index schema differs")
    result = {
        str(frame_id): str(digest)
        for frame_id, digest in index["frame_feature_sha256"].items()
    }
    if not result or any(not is_sha256(digest) for digest in result.values()):
        raise ContractError("latent feature index contains invalid digests")
    frame_rows = read_jsonl(data_dir / "encoder_only" / "frames.jsonl")
    declared: set[str] = set()
    for row in frame_rows:
        frame_id = row.get("frame_id")
        if not isinstance(frame_id, str) or not frame_id or frame_id in declared:
            raise ContractError("encoder frame manifest has an invalid identity")
        declared.add(frame_id)
    if set(result) != declared:
        raise ContractError(
            "feature index does not cover every and only declared frame"
        )
    expected_paths = {latent_dir / f"{frame_id}.npy" for frame_id in declared}
    actual_paths = {path for path in latent_dir.rglob("*.npy") if path.is_file()}
    if actual_paths != expected_paths:
        raise ContractError("latent cache contains a missing or unindexed .npy file")
    for frame_id, digest in result.items():
        path = latent_dir / f"{frame_id}.npy"
        if sha256_file(path) != digest:
            raise ContractError("latent file hash differs from the feature index")
        try:
            value = np.load(path, allow_pickle=False, mmap_mode="r")
        except Exception as exc:
            raise ContractError("could not inspect one indexed latent") from exc
        if value.shape != (49, 768) or value.dtype != np.dtype(np.float16):
            raise ContractError("indexed latent shape or dtype differs")
    return result


def _confirmation_access(
    authorization: Mapping[str, Any] | str | Path | None,
    config: Mapping[str, Any],
) -> None:
    if authorization is None:
        raise ContractError("confirmation labels require a frozen-suite authorization")
    if not isinstance(authorization, Mapping):
        authorization = read_json(authorization)
    from .registry import validate_confirmation_authorization

    validate_confirmation_authorization(authorization, config)


def load_rule_examples(
    data_dir: str | Path,
    latent_dir: str | Path,
    split: str,
    config: Mapping[str, Any],
    *,
    confirmation_authorization: Mapping[str, Any] | str | Path | None = None,
    formal: bool = True,
) -> list[RuleExample]:
    """Read J6.2-compatible public histories and private labels without imports.

    Labels are joined only in this private adapter.  ``model_payload`` never returns
    sample/root/split/rule identifiers.  Confirmation cannot be joined until the
    complete 21-checkpoint registry has been frozen.
    """

    if split not in {"train", "dev", "confirmation"}:
        raise ContractError(f"unsupported split: {split}")
    if split == "confirmation":
        _confirmation_access(confirmation_authorization, config)
    root = Path(data_dir)
    latent_root = Path(latent_dir)
    _verify_source_receipt(root, config, formal)
    feature_hashes = _load_feature_hashes(root, latent_root, config)
    schemas = config["data"]["artifact_schemas"]

    public_rows = read_jsonl(root / "public" / f"{split}.jsonl")
    private_rows = read_jsonl(root / "private" / f"labels_{split}.jsonl")
    public_by_id: dict[str, dict[str, Any]] = {}
    private_by_id: dict[str, dict[str, Any]] = {}
    for row in public_rows:
        sample_id = row.get("sample_id")
        if (
            set(row) != {"schema_version", "sample_id", "history"}
            or row.get("schema_version") != schemas["public"]
            or not isinstance(sample_id, str)
            or not sample_id
            or sample_id in public_by_id
        ):
            raise ContractError("public history row schema or identity differs")
        serialized = str(row)
        forbidden = (
            "switch_mapping",
            "door_response",
            "gold_rule",
            "root_id",
            "stratum",
            "world_spec",
            "target_text",
        )
        if any(token in serialized for token in forbidden):
            raise ContractError("private semantics leaked into a public history")
        public_by_id[sample_id] = row
    for row in private_rows:
        sample_id = row.get("sample_id")
        if (
            row.get("schema_version") != schemas["private_label"]
            or not isinstance(sample_id, str)
            or not sample_id
            or sample_id in private_by_id
        ):
            raise ContractError("private label row schema or identity differs")
        private_by_id[sample_id] = row
    if not public_by_id or set(public_by_id) != set(private_by_id):
        raise ContractError(
            "public histories and private labels do not join one-to-one"
        )

    examples: list[RuleExample] = []
    roots: dict[str, set[str]] = defaultdict(set)
    strata: dict[str, str] = {}
    for sample_id in sorted(public_by_id):
        public = public_by_id[sample_id]
        private = private_by_id[sample_id]
        history = public.get("history")
        if not isinstance(history, Mapping) or set(history) != {"frame_ids", "actions"}:
            raise ContractError("public history fields differ")
        frame_ids = history.get("frame_ids")
        actions = history.get("actions")
        if (
            not isinstance(frame_ids, list)
            or not isinstance(actions, list)
            or len(frame_ids) != len(actions) + 1
            or not 8 <= len(frame_ids) <= 11
            or any(not isinstance(value, str) or not value for value in frame_ids)
            or any(frame_id not in feature_hashes for frame_id in frame_ids)
        ):
            raise ContractError("public frame/action history differs")
        rule_id = private.get("gold_rule_id")
        root_id = private.get("root_id")
        stratum = private.get("stratum", "iid")
        if (
            rule_id not in RULE_ORDER
            or not isinstance(root_id, str)
            or not root_id
            or not isinstance(stratum, str)
            or not stratum
            or private.get("frame_ids") != frame_ids
            or private.get("target") != RULE_FIELDS[rule_id]
            or private.get("target_text") != canonical_rule_target(rule_id)
        ):
            raise ContractError("private rule label differs from the public history")
        if rule_id in roots[root_id]:
            raise ContractError("a root contains a duplicated rule")
        roots[root_id].add(str(rule_id))
        previous = strata.setdefault(root_id, stratum)
        if previous != stratum:
            raise ContractError("one root spans multiple strata")
        examples.append(
            RuleExample(
                sample_id=sample_id,
                root_id=root_id,
                split=split,
                stratum=stratum,
                gold_rule_id=str(rule_id),
                frame_ids=tuple(frame_ids),
                actions=tuple(str(action) for action in actions),
                target_text=canonical_rule_target(str(rule_id)),
                latent_dir=latent_root,
                feature_hashes=feature_hashes,
            )
        )
    if any(values != set(RULE_ORDER) for values in roots.values()):
        raise ContractError("every independent root must contain C0-C3 exactly once")
    if formal:
        expected_roots = int(config["data"]["root_counts"][split])
        if len(roots) != expected_roots or len(examples) != expected_roots * 4:
            raise ContractError("formal split denominator differs from suite config")
    return sorted(
        examples, key=lambda item: (item.root_id, RULE_ORDER.index(item.gold_rule_id))
    )


def input_artifact_identity(data_dir: str | Path, latent_dir: str | Path) -> str:
    data_root = Path(data_dir)
    latent_root = Path(latent_dir)
    return sha256_json(
        {
            "data_receipt": sha256_file(data_root / "data_receipt.json"),
            "feature_contract": sha256_file(latent_root / "FEATURE_CONTRACT.json"),
            "feature_index": sha256_file(latent_root / "FEATURE_INDEX.json"),
        }
    )


def derive_confirmation_panel_registry_inputs(
    data_dir: str | Path,
    latent_dir: str | Path,
    config: Mapping[str, Any],
    *,
    formal: bool = True,
) -> dict[str, Any]:
    """Derive the sealed confirmation membership from audited source artifacts.

    This setup-only adapter reads root/stratum membership but never returns rule
    labels or targets.  It exists so the server cannot self-report a convenient
    512-root panel when constructing the pre-evaluation registry.
    """

    root = Path(data_dir)
    latent_root = Path(latent_dir)
    _verify_source_receipt(root, config, formal)
    feature_hashes = _load_feature_hashes(root, latent_root, config)
    schemas = config["data"]["artifact_schemas"]
    public_rows = read_jsonl(root / "public" / "confirmation.jsonl")
    private_rows = read_jsonl(root / "private" / "labels_confirmation.jsonl")
    public: dict[str, tuple[str, ...]] = {}
    private: dict[str, tuple[str, str, str]] = {}
    for row in public_rows:
        sample_id = row.get("sample_id")
        history = row.get("history")
        frame_ids = history.get("frame_ids") if isinstance(history, Mapping) else None
        actions = history.get("actions") if isinstance(history, Mapping) else None
        if (
            set(row) != {"schema_version", "sample_id", "history"}
            or row.get("schema_version") != schemas["public"]
            or not isinstance(sample_id, str)
            or not sample_id
            or sample_id in public
            or not isinstance(history, Mapping)
            or set(history) != {"frame_ids", "actions"}
            or not isinstance(frame_ids, list)
            or not isinstance(actions, list)
            or len(frame_ids) != len(actions) + 1
            or not 8 <= len(frame_ids) <= 11
            or any(frame_id not in feature_hashes for frame_id in frame_ids)
        ):
            raise ContractError("confirmation public membership row differs")
        public[sample_id] = tuple(str(value) for value in frame_ids)
    for row in private_rows:
        sample_id = row.get("sample_id")
        root_id = row.get("root_id")
        stratum = row.get("stratum")
        rule_id = row.get("gold_rule_id")
        if (
            row.get("schema_version") != schemas["private_label"]
            or not isinstance(sample_id, str)
            or not sample_id
            or sample_id in private
            or not isinstance(root_id, str)
            or not root_id
            or stratum not in config["data"]["confirmation_strata"]
            or rule_id not in RULE_ORDER
            or row.get("target") != RULE_FIELDS[rule_id]
            or row.get("target_text") != canonical_rule_target(str(rule_id))
            or tuple(row.get("frame_ids", ())) != public.get(sample_id)
        ):
            raise ContractError("confirmation private membership row differs")
        private[sample_id] = (root_id, str(stratum), str(rule_id))
    if not public or set(public) != set(private):
        raise ContractError("confirmation public/private membership does not join")
    root_strata: dict[str, str] = {}
    root_counts: dict[str, int] = defaultdict(int)
    root_rules: dict[str, set[str]] = defaultdict(set)
    for root_id, stratum, rule_id in private.values():
        previous = root_strata.setdefault(root_id, stratum)
        if previous != stratum:
            raise ContractError("one confirmation root spans multiple strata")
        root_counts[root_id] += 1
        root_rules[root_id].add(rule_id)
    if any(count != len(RULE_ORDER) for count in root_counts.values()) or any(
        values != set(RULE_ORDER) for values in root_rules.values()
    ):
        raise ContractError("confirmation roots do not contain four rule episodes")
    by_stratum = {
        stratum: sorted(
            root_id for root_id, value in root_strata.items() if value == stratum
        )
        for stratum in config["data"]["confirmation_strata"]
    }
    if formal and any(
        len(by_stratum[stratum]) != expected
        for stratum, expected in config["data"]["confirmation_strata"].items()
    ):
        raise ContractError("formal confirmation stratum denominator differs")
    data_identity = input_artifact_identity(root, latent_root)
    return {
        "panel_id": sha256_json(
            {
                "protocol_id": config["protocol_id"],
                "split": "confirmation",
                "data_identity": data_identity,
                "root_ids_by_stratum": by_stratum,
            }
        ),
        "data_identity": data_identity,
        "root_ids_by_stratum": by_stratum,
    }
