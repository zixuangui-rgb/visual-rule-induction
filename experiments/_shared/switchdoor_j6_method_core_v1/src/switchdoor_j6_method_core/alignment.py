from __future__ import annotations

import hashlib
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .domain import RULE_ORDER
from .errors import ContractError
from .io import read_jsonl, sha256_file, write_jsonl

FAMILY_QUOTAS = {
    "scene": 1,
    "atomic": 3,
    "spatial": 2,
    "transition": 2,
    "history": 1,
}
RECORDS_PER_ROOT_RULE = sum(FAMILY_QUOTAS.values())
RECORDS_PER_ROOT = RECORDS_PER_ROOT_RULE * len(RULE_ORDER)

PRIVATE_RULE_TOKENS = (
    "switch_mapping",
    "door_response",
    "same_color",
    "cross_color",
    "open_only",
    "toggle",
)

OBSERVABLE_ATOM_VALUE_SCHEMA: dict[str, tuple[str, ...] | str] = {
    "agent_on_switch": ("red switch", "blue switch", "neither switch"),
    "red_door": ("closed", "open"),
    "blue_door": ("closed", "open"),
    "red_switch_position": "root_local_position_candidates",
    "blue_switch_position": "root_local_position_candidates",
    "interacted_switch": ("red switch", "blue switch"),
    "affected_door": ("red door", "blue door"),
    "before_state": ("closed", "open"),
    "after_state": ("closed", "open"),
    "mapping_interacted_switch": ("red switch", "blue switch"),
    "mapping_affected_door": ("red door", "blue door"),
    "mapping_before_state": ("closed", "open"),
    "mapping_after_state": ("closed", "open"),
    "response_interacted_switch": ("red switch", "blue switch"),
    "response_affected_door": ("red door", "blue door"),
    "response_before_state": ("closed", "open"),
    "response_after_state": ("closed", "open"),
}
OBSERVABLE_ATOM_FIELDS = tuple(OBSERVABLE_ATOM_VALUE_SCHEMA)


@dataclass(frozen=True, slots=True)
class SemanticAtom:
    fact_path: str
    field: str
    value: str
    allowed_values: tuple[str, ...]
    evidence_frame_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class EligibleMutation:
    fact_path: str
    field: str
    original_value: str
    alternative_value: str


@dataclass(frozen=True, slots=True)
class ObservableCandidateAnnotation:
    text: str
    value_spans_by_fact_path: Mapping[str, tuple[int, int]]
    values_by_fact_path: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class AlignmentTarget:
    text: str
    query_text: str
    template_id: str
    frame_indices: tuple[int, ...]
    semantic_atoms: tuple[SemanticAtom, ...]
    action_index: int | None = None
    witness_kind: str | None = None


@dataclass(frozen=True, slots=True)
class BroadAlignmentSource:
    sample_id: str
    root_id: str
    rule_id: str
    split: str
    frame_ids: tuple[str, ...]
    actions: tuple[str, ...]
    scene: AlignmentTarget
    atomic: tuple[AlignmentTarget, AlignmentTarget, AlignmentTarget]
    spatial: tuple[AlignmentTarget, AlignmentTarget]
    mapping_transition: AlignmentTarget
    response_transition: AlignmentTarget
    history: AlignmentTarget


@dataclass(frozen=True, slots=True)
class BroadAlignmentRecord:
    record_id: str
    family: str
    root_id: str
    rule_id: str
    split: str
    frame_ids: tuple[str, ...]
    actions: tuple[str, ...]
    question: str
    target_text: str
    candidate_texts: tuple[str, ...]
    verbalization_template: str
    semantic_atoms: tuple[SemanticAtom, ...]
    witnessed_fact_paths: tuple[str, ...]
    eligible_mutations: tuple[EligibleMutation, ...]
    evidence_frame_indices: tuple[int, ...]
    source_history_indices: tuple[int, ...]
    witness_kind: str | None = None

    @property
    def query_text(self) -> str:
        """Compatibility alias; new code should use ``question``."""

        return self.question

    def model_input_payload(self) -> dict[str, Any]:
        """Text-visible payload; latent lookup identities stay host-side."""

        return {
            "frame_indices": tuple(range(len(self.frame_ids))),
            "incoming_actions": ("START", *self.actions),
            "question": self.question,
        }

    def latent_lookup_payload(self) -> dict[str, tuple[str, ...]]:
        return {"frame_ids": self.frame_ids}

    def supervision_payload(self) -> dict[str, Any]:
        """Teacher-forcing labels/annotations, kept outside model-visible input."""

        return {
            "target_text": self.target_text,
            "candidate_texts": list(self.candidate_texts),
            "task_schema": {
                "answer_type": "one_registered_observable_description",
                "candidate_count": len(self.candidate_texts),
                "gold_candidate_index": 0,
            },
            "template_id": self.verbalization_template,
            "semantic_atoms": [
                {
                    "fact_path": atom.fact_path,
                    "field": atom.field,
                    "value": atom.value,
                    "allowed_values": list(atom.allowed_values),
                    "evidence_frame_indices": list(atom.evidence_frame_indices),
                }
                for atom in self.semantic_atoms
            ],
            "witnessed_fact_paths": list(self.witnessed_fact_paths),
            "source_history_indices": list(self.source_history_indices),
            "eligible_mutations": [
                {
                    "fact_path": mutation.fact_path,
                    "field": mutation.field,
                    "original_value": mutation.original_value,
                    "alternative_value": mutation.alternative_value,
                }
                for mutation in self.eligible_mutations
            ],
        }


@dataclass(frozen=True, slots=True)
class AlignmentTrainingInput:
    """Backend-safe teacher-forcing example with no root/rule/split metadata."""

    record_key: str
    balance_root_key: str
    family: str
    frame_ids: tuple[str, ...]
    actions: tuple[str, ...]
    question: str
    target_text: str
    candidate_texts: tuple[str, ...]
    semantic_atoms: tuple[SemanticAtom, ...]
    eligible_mutations: tuple[EligibleMutation, ...]
    verbalization_template: str
    witness_kind: str | None

    def model_input_payload(self) -> dict[str, Any]:
        return {
            "frame_indices": tuple(range(len(self.frame_ids))),
            "incoming_actions": ("START", *self.actions),
            "question": self.question,
        }

    def latent_lookup_payload(self) -> dict[str, tuple[str, ...]]:
        return {"frame_ids": self.frame_ids}


def sanitize_alignment_records(
    records: Sequence[BroadAlignmentRecord],
) -> tuple[list[AlignmentTrainingInput], dict[str, BroadAlignmentRecord]]:
    public: list[AlignmentTrainingInput] = []
    private: dict[str, BroadAlignmentRecord] = {}
    root_ordinals = {
        root_id: index
        for index, root_id in enumerate(sorted({item.root_id for item in records}))
    }
    for index, record in enumerate(records):
        key = f"alignment_{index:09d}"
        public.append(
            AlignmentTrainingInput(
                record_key=key,
                balance_root_key=f"root_block_{root_ordinals[record.root_id]:06d}",
                family=record.family,
                frame_ids=record.frame_ids,
                actions=record.actions,
                question=record.question,
                target_text=record.target_text,
                candidate_texts=record.candidate_texts,
                semantic_atoms=record.semantic_atoms,
                eligible_mutations=record.eligible_mutations,
                verbalization_template=record.verbalization_template,
                witness_kind=record.witness_kind,
            )
        )
        private[key] = record
    return public, private


def _atom(value: Any, *, label: str) -> SemanticAtom:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} semantic atom must be a mapping")
    expected = {
        "fact_path",
        "field",
        "value",
        "allowed_values",
        "evidence_frame_indices",
    }
    if set(value) != expected:
        raise ContractError(f"{label} semantic atom fields differ")
    fact_path = value.get("fact_path")
    field = value.get("field")
    item = value.get("value")
    allowed = value.get("allowed_values")
    indices = value.get("evidence_frame_indices")
    if (
        not isinstance(fact_path, str)
        or not fact_path
        or not isinstance(field, str)
        or not field
        or field not in OBSERVABLE_ATOM_VALUE_SCHEMA
        or not isinstance(item, str)
        or not item
        or not isinstance(allowed, list)
        or len(allowed) < 2
        or len(set(allowed)) != len(allowed)
        or item not in allowed
        or any(not isinstance(candidate, str) or not candidate for candidate in allowed)
        or not isinstance(indices, list)
        or not indices
        or any(
            isinstance(index, bool) or not isinstance(index, int) for index in indices
        )
        or indices != sorted(set(indices))
    ):
        raise ContractError(f"{label} semantic atom is invalid")
    registered = OBSERVABLE_ATOM_VALUE_SCHEMA[field]
    if registered != "root_local_position_candidates" and tuple(allowed) != registered:
        raise ContractError(f"{label} allowed values differ for {field}")
    return SemanticAtom(
        fact_path=fact_path,
        field=field,
        value=item,
        allowed_values=tuple(allowed),
        evidence_frame_indices=tuple(indices),
    )


def _render_target(template_id: str, atoms: Sequence[SemanticAtom]) -> str:
    values = {atom.field: atom.value for atom in atoms}
    if len(values) != len(atoms):
        raise ContractError("one target contains duplicate semantic fields")
    if template_id == "scene.three_state.v1":
        return (
            f"The agent is on {values['agent_on_switch']}. "
            f"The red door is {values['red_door']}. "
            f"The blue door is {values['blue_door']}."
        )
    if template_id == "atomic.agent_on_switch.v1":
        return f"The agent is on {values['agent_on_switch']}."
    if template_id == "atomic.red_door.v1":
        return f"The red door is {values['red_door']}."
    if template_id == "atomic.blue_door.v1":
        return f"The blue door is {values['blue_door']}."
    if template_id == "spatial.red_switch.v1":
        return f"The red switch is at {values['red_switch_position']}."
    if template_id == "spatial.blue_switch.v1":
        return f"The blue switch is at {values['blue_switch_position']}."
    if template_id in {
        "transition.mapping_witness.v1",
        "transition.response_witness.v1",
    }:
        return (
            f"After INTERACT on {values['interacted_switch']}, "
            f"the {values['affected_door']} was {values['before_state']} before "
            f"and {values['after_state']} after."
        )
    if template_id == "history.two_witness_summary.v1":
        return (
            f"One observed interaction on {values['mapping_interacted_switch']} "
            f"left the {values['mapping_affected_door']} "
            f"{values['mapping_before_state']} before and "
            f"{values['mapping_after_state']} after. "
            f"A later observed interaction on {values['response_interacted_switch']} "
            f"left the {values['response_affected_door']} "
            f"{values['response_before_state']} before and "
            f"{values['response_after_state']} after."
        )
    raise ContractError(f"unknown broad-alignment template: {template_id}")


def render_mutated_target(
    record: BroadAlignmentRecord, mutation: EligibleMutation
) -> str:
    """Deterministically verbalize one single-fact hard negative for J6.4."""

    matched = False
    atoms: list[SemanticAtom] = []
    for atom in record.semantic_atoms:
        if atom.fact_path == mutation.fact_path and atom.field == mutation.field:
            if atom.value != mutation.original_value:
                raise ContractError("mutation original value differs from its record")
            atom = SemanticAtom(
                fact_path=atom.fact_path,
                field=atom.field,
                value=mutation.alternative_value,
                allowed_values=atom.allowed_values,
                evidence_frame_indices=atom.evidence_frame_indices,
            )
            matched = True
        atoms.append(atom)
    if not matched:
        raise ContractError("mutation does not address one semantic atom")
    value = _render_target(record.verbalization_template, atoms)
    if value == record.target_text:
        raise ContractError("hard-negative mutation did not change the target")
    return value


def _candidate_atoms(
    record: BroadAlignmentRecord, mutation: EligibleMutation | None
) -> tuple[SemanticAtom, ...]:
    atoms: list[SemanticAtom] = []
    matched = mutation is None
    for atom in record.semantic_atoms:
        if mutation is not None and atom.fact_path == mutation.fact_path:
            if (
                atom.field != mutation.field
                or atom.value != mutation.original_value
                or mutation.alternative_value not in atom.allowed_values
            ):
                raise ContractError(
                    "candidate mutation does not match its semantic atom"
                )
            atoms.append(replace(atom, value=mutation.alternative_value))
            matched = True
        else:
            atoms.append(atom)
    if not matched:
        raise ContractError("candidate mutation fact path was not found")
    return tuple(atoms)


def _observable_value_spans(
    template_id: str, atoms: Sequence[SemanticAtom]
) -> dict[str, tuple[int, int]]:
    target = _render_target(template_id, atoms)
    spans: dict[str, tuple[int, int]] = {}
    marker_character = "\ue000"
    if marker_character in target:
        raise ContractError("reserved span marker appears in an observable target")
    for index, atom in enumerate(atoms):
        marker = marker_character * len(atom.value)
        marked_atoms = list(atoms)
        marked_atoms[index] = replace(atom, value=marker)
        marked = _render_target(template_id, marked_atoms)
        begin = marked.find(marker)
        if begin < 0 or marked.find(marker, begin + 1) >= 0:
            raise ContractError("observable value span is ambiguous")
        end = begin + len(atom.value)
        if target[begin:end] != atom.value:
            raise ContractError("observable value span does not recover its value")
        spans[atom.fact_path] = (begin, end)
    if len(spans) != len(atoms):
        raise ContractError("observable fact paths must be unique within one target")
    return spans


def observable_candidate_annotations(
    record: BroadAlignmentRecord,
) -> tuple[ObservableCandidateAnnotation, ...]:
    """Return each registered observable candidate with exact fact-value spans."""

    variants: tuple[EligibleMutation | None, ...] = (
        None,
        *record.eligible_mutations,
    )
    if len(variants) != len(record.candidate_texts):
        raise ContractError("candidate texts and registered mutations differ")
    result: list[ObservableCandidateAnnotation] = []
    for expected_text, mutation in zip(record.candidate_texts, variants, strict=True):
        atoms = _candidate_atoms(record, mutation)
        text = _render_target(record.verbalization_template, atoms)
        if text != expected_text:
            raise ContractError("registered observable candidate text differs")
        result.append(
            ObservableCandidateAnnotation(
                text=text,
                value_spans_by_fact_path=_observable_value_spans(
                    record.verbalization_template, atoms
                ),
                values_by_fact_path={atom.fact_path: atom.value for atom in atoms},
            )
        )
    return tuple(result)


def _plain_target(value: Any, *, label: str) -> AlignmentTarget:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} target must be a mapping")
    expected = {
        "text",
        "query_text",
        "template_id",
        "frame_indices",
        "semantic_atoms",
        "action_index",
        "witness_kind",
    }
    if set(value) != expected:
        raise ContractError(f"{label} target fields differ")
    text = value.get("text")
    query = value.get("query_text")
    template = value.get("template_id")
    indices = value.get("frame_indices")
    action_index = value.get("action_index")
    witness_kind = value.get("witness_kind")
    atoms = value.get("semantic_atoms")
    if (
        not isinstance(text, str)
        or not text.strip()
        or not isinstance(query, str)
        or not query.strip()
        or not isinstance(template, str)
        or not template
        or not isinstance(indices, list)
        or not indices
        or any(
            isinstance(index, bool) or not isinstance(index, int) for index in indices
        )
        or indices != sorted(set(indices))
        or not isinstance(atoms, list)
        or not atoms
    ):
        raise ContractError(f"{label} target text/template/indices are invalid")
    if action_index is not None and (
        isinstance(action_index, bool) or not isinstance(action_index, int)
    ):
        raise ContractError(f"{label} action index is invalid")
    if witness_kind is not None and witness_kind not in {
        "mapping_witness",
        "response_witness",
    }:
        raise ContractError(f"{label} witness kind is invalid")
    parsed_atoms = tuple(_atom(item, label=label) for item in atoms)
    target = AlignmentTarget(
        text=text.strip(),
        query_text=query.strip(),
        template_id=template,
        frame_indices=tuple(indices),
        semantic_atoms=parsed_atoms,
        action_index=action_index,
        witness_kind=witness_kind,
    )
    if _render_target(target.template_id, target.semantic_atoms) != target.text:
        raise ContractError(f"{label} text does not match its semantic annotations")
    return target


def _validate_target(
    target: AlignmentTarget,
    *,
    family: str,
    frames: int,
    actions: int,
    private_tokens: Sequence[str],
) -> None:
    if any(index < 0 or index >= frames for index in target.frame_indices):
        raise ContractError(f"{family} target references a frame outside its history")
    serialized = " ".join(
        (
            target.text,
            target.query_text,
            target.template_id,
            *(atom.fact_path for atom in target.semantic_atoms),
            *(atom.field for atom in target.semantic_atoms),
            *(atom.value for atom in target.semantic_atoms),
        )
    ).lower()
    if any(token.lower() in serialized for token in private_tokens):
        raise ContractError(f"{family} target leaks private rule metadata")
    if any(
        index not in target.frame_indices
        for atom in target.semantic_atoms
        for index in atom.evidence_frame_indices
    ):
        raise ContractError("semantic atom cites evidence outside the record input")
    if family in {"scene", "atomic", "spatial"}:
        if len(target.frame_indices) != 1 or target.action_index is not None:
            raise ContractError(f"{family} target must describe exactly one frame")
    elif family == "transition":
        if (
            len(target.frame_indices) != 2
            or target.frame_indices[1] != target.frame_indices[0] + 1
            or target.action_index != target.frame_indices[0]
            or target.action_index < 0
            or target.action_index >= actions
            or target.witness_kind not in {"mapping_witness", "response_witness"}
        ):
            raise ContractError(
                "transition must bind two adjacent frames and their action"
            )
    elif family == "history" and (
        target.frame_indices != tuple(range(frames)) or target.action_index is not None
    ):
        raise ContractError("history target must consume every frame in order")


def _parse_source(row: Mapping[str, Any]) -> BroadAlignmentSource:
    expected = {
        "schema_version",
        "sample_id",
        "root_id",
        "rule_id",
        "split",
        "history",
        "targets",
    }
    if set(row) != expected or row.get("schema_version") != 1:
        raise ContractError("broad-alignment source schema differs")
    sample_id = row.get("sample_id")
    root_id = row.get("root_id")
    rule_id = row.get("rule_id")
    split = row.get("split")
    if (
        not isinstance(sample_id, str)
        or not sample_id
        or not isinstance(root_id, str)
        or not root_id
        or rule_id not in RULE_ORDER
        or split not in {"train", "dev"}
    ):
        raise ContractError("broad-alignment source identity is invalid")
    history = row.get("history")
    targets = row.get("targets")
    if (
        not isinstance(history, Mapping)
        or set(history) != {"frame_ids", "actions"}
        or not isinstance(targets, Mapping)
        or set(targets) != {"scene", "atomic", "spatial", "transition", "history"}
    ):
        raise ContractError("broad-alignment history or target families differ")
    frame_ids = history.get("frame_ids")
    actions = history.get("actions")
    if (
        not isinstance(frame_ids, list)
        or not isinstance(actions, list)
        or not 8 <= len(frame_ids) <= 11
        or len(actions) != len(frame_ids) - 1
        or any(not isinstance(value, str) or not value for value in frame_ids)
        or any(not isinstance(value, str) or not value for value in actions)
    ):
        raise ContractError("broad-alignment history length differs")
    atomic = targets["atomic"]
    spatial = targets["spatial"]
    transition = targets["transition"]
    if (
        not isinstance(atomic, list)
        or len(atomic) != 3
        or not isinstance(spatial, list)
        or len(spatial) != 2
        or not isinstance(transition, Mapping)
        or set(transition) != {"mapping_witness", "response_witness"}
    ):
        raise ContractError("broad-alignment family quotas differ from 1/3/2/2/1")
    parsed_atomic = tuple(_plain_target(value, label="atomic") for value in atomic)
    parsed_spatial = tuple(_plain_target(value, label="spatial") for value in spatial)
    if len(parsed_atomic) != 3 or len(parsed_spatial) != 2:
        raise AssertionError("fixed alignment quotas drifted")
    source = BroadAlignmentSource(
        sample_id=sample_id,
        root_id=root_id,
        rule_id=str(rule_id),
        split=str(split),
        frame_ids=tuple(frame_ids),
        actions=tuple(actions),
        scene=_plain_target(targets["scene"], label="scene"),
        atomic=(parsed_atomic[0], parsed_atomic[1], parsed_atomic[2]),
        spatial=(parsed_spatial[0], parsed_spatial[1]),
        mapping_transition=_plain_target(
            transition["mapping_witness"], label="mapping transition"
        ),
        response_transition=_plain_target(
            transition["response_witness"], label="response transition"
        ),
        history=_plain_target(targets["history"], label="history"),
    )
    private_tokens = (source.root_id, source.rule_id, *PRIVATE_RULE_TOKENS)
    for family, values in (
        ("scene", (source.scene,)),
        ("atomic", source.atomic),
        ("spatial", source.spatial),
        ("transition", (source.mapping_transition, source.response_transition)),
        ("history", (source.history,)),
    ):
        for target in values:
            _validate_target(
                target,
                family=family,
                frames=len(source.frame_ids),
                actions=len(source.actions),
                private_tokens=private_tokens,
            )
    if source.mapping_transition.witness_kind != "mapping_witness":
        raise ContractError("mapping transition lacks an explicit mapping witness")
    if source.response_transition.witness_kind != "response_witness":
        raise ContractError("response transition lacks an explicit response witness")
    return source


def load_alignment_sources(path: str | Path) -> list[BroadAlignmentSource]:
    sources = [_parse_source(row) for row in read_jsonl(path)]
    if not sources:
        raise ContractError("broad-alignment sources are empty")
    identities = [(item.root_id, item.rule_id) for item in sources]
    if len(identities) != len(set(identities)):
        raise ContractError("broad-alignment root/rule source is duplicated")
    by_root: dict[str, set[str]] = defaultdict(set)
    for source in sources:
        by_root[source.root_id].add(source.rule_id)
    if any(rules != set(RULE_ORDER) for rules in by_root.values()):
        raise ContractError("alignment sources must keep every root quartet complete")
    return sorted(
        sources, key=lambda item: (item.root_id, RULE_ORDER.index(item.rule_id))
    )


def _mutations(atoms: Sequence[SemanticAtom]) -> tuple[EligibleMutation, ...]:
    return tuple(
        EligibleMutation(
            fact_path=atom.fact_path,
            field=atom.field,
            original_value=atom.value,
            alternative_value=alternative,
        )
        for atom in atoms
        for alternative in atom.allowed_values
        if alternative != atom.value
    )


def generate_broad_alignment_records(
    sources: Sequence[BroadAlignmentSource],
) -> list[BroadAlignmentRecord]:
    records: list[BroadAlignmentRecord] = []
    seen_ids: set[str] = set()
    for source in sources:
        families: tuple[tuple[str, tuple[AlignmentTarget, ...]], ...] = (
            ("scene", (source.scene,)),
            ("atomic", source.atomic),
            ("spatial", source.spatial),
            ("transition", (source.mapping_transition, source.response_transition)),
            ("history", (source.history,)),
        )
        for family, targets in families:
            if len(targets) != FAMILY_QUOTAS[family]:
                raise ContractError(f"{family} record quota differs")
            for index, target in enumerate(targets):
                record_id = f"{source.sample_id}:{family}:{index}"
                if record_id in seen_ids:
                    raise ContractError("broad-alignment record ID is duplicated")
                seen_ids.add(record_id)
                frames = tuple(
                    source.frame_ids[value] for value in target.frame_indices
                )
                if family == "transition":
                    actions = (source.actions[int(target.action_index)],)
                elif family == "history":
                    actions = source.actions
                else:
                    actions = ()
                local_index = {
                    source_index: local
                    for local, source_index in enumerate(target.frame_indices)
                }
                atoms = tuple(
                    SemanticAtom(
                        fact_path=atom.fact_path,
                        field=atom.field,
                        value=atom.value,
                        allowed_values=atom.allowed_values,
                        evidence_frame_indices=tuple(
                            local_index[index] for index in atom.evidence_frame_indices
                        ),
                    )
                    for atom in target.semantic_atoms
                )
                mutations = _mutations(atoms)
                record = BroadAlignmentRecord(
                    record_id=record_id,
                    family=family,
                    root_id=source.root_id,
                    rule_id=source.rule_id,
                    split=source.split,
                    frame_ids=frames,
                    actions=actions,
                    question=target.query_text,
                    target_text=target.text,
                    candidate_texts=(),
                    verbalization_template=target.template_id,
                    semantic_atoms=atoms,
                    witnessed_fact_paths=tuple(atom.fact_path for atom in atoms),
                    eligible_mutations=mutations,
                    evidence_frame_indices=tuple(range(len(frames))),
                    source_history_indices=target.frame_indices,
                    witness_kind=target.witness_kind,
                )
                candidates = (
                    record.target_text,
                    *(
                        render_mutated_target(record, mutation)
                        for mutation in mutations
                    ),
                )
                if len(candidates) < 2 or len(set(candidates)) != len(candidates):
                    raise ContractError(
                        "observable candidate set must be distinct and contain gold"
                    )
                records.append(replace(record, candidate_texts=tuple(candidates)))
    by_root_rule: dict[tuple[str, str], list[BroadAlignmentRecord]] = defaultdict(list)
    for record in records:
        by_root_rule[(record.root_id, record.rule_id)].append(record)
    for values in by_root_rule.values():
        counts = {family: 0 for family in FAMILY_QUOTAS}
        for record in values:
            counts[record.family] += 1
        if counts != FAMILY_QUOTAS or len(values) != RECORDS_PER_ROOT_RULE:
            raise ContractError("generated alignment records are not family-balanced")
    return records


def _position_value(position: Mapping[str, Any]) -> str:
    row = position.get("row")
    col = position.get("col")
    if (
        isinstance(row, bool)
        or not isinstance(row, int)
        or isinstance(col, bool)
        or not isinstance(col, int)
        or not 0 <= row < 7
        or not 0 <= col < 7
    ):
        raise ContractError("world object position is invalid")
    return f"row {row}, column {col}"


def _semantic_atom_row(
    *,
    fact_path: str,
    field: str,
    value: str,
    allowed_values: Sequence[str],
    evidence: Sequence[int],
) -> dict[str, Any]:
    return {
        "fact_path": fact_path,
        "field": field,
        "value": value,
        "allowed_values": list(dict.fromkeys(allowed_values)),
        "evidence_frame_indices": list(evidence),
    }


def _target_row(
    *,
    template_id: str,
    query_text: str,
    frame_indices: Sequence[int],
    atoms: Sequence[Mapping[str, Any]],
    action_index: int | None = None,
    witness_kind: str | None = None,
) -> dict[str, Any]:
    parsed = tuple(_atom(atom, label=template_id) for atom in atoms)
    return {
        "text": _render_target(template_id, parsed),
        "query_text": query_text,
        "template_id": template_id,
        "frame_indices": list(frame_indices),
        "semantic_atoms": [dict(atom) for atom in atoms],
        "action_index": action_index,
        "witness_kind": witness_kind,
    }


def _pick_state_index(states: Sequence[Mapping[str, str]], field: str, key: str) -> int:
    values = sorted({state[field] for state in states})
    digest = hashlib.sha256(key.encode("utf-8")).digest()[0]
    preferred = values[digest % len(values)]
    return next(
        index for index, state in enumerate(states) if state[field] == preferred
    )


def _derive_witnesses(
    states: Sequence[Mapping[str, str]], actions: Sequence[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    mapping: dict[str, Any] | None = None
    mapping_same: bool | None = None
    for index, action in enumerate(actions):
        if action != "INTERACT" or states[index]["agent_on_switch"] not in {
            "red",
            "blue",
        }:
            continue
        changed = [
            color
            for color in ("red", "blue")
            if states[index][f"{color}_door"] != states[index + 1][f"{color}_door"]
        ]
        if len(changed) == 1:
            door = changed[0]
            before = states[index][f"{door}_door"]
            after = states[index + 1][f"{door}_door"]
            if before == "closed" and after == "open":
                switch = states[index]["agent_on_switch"]
                mapping = {
                    "index": index,
                    "switch": switch,
                    "door": door,
                    "before": before,
                    "after": after,
                }
                mapping_same = switch == door
                break
    if mapping is None or mapping_same is None:
        raise ContractError(
            "history lacks an observable closed-to-open mapping witness"
        )
    response: dict[str, Any] | None = None
    for index, action in enumerate(actions):
        switch = states[index]["agent_on_switch"]
        if (
            action != "INTERACT"
            or switch not in {"red", "blue"}
            or index == mapping["index"]
        ):
            continue
        door = switch if mapping_same else ("blue" if switch == "red" else "red")
        other = "blue" if door == "red" else "red"
        before = states[index][f"{door}_door"]
        after = states[index + 1][f"{door}_door"]
        other_before = states[index][f"{other}_door"]
        other_after = states[index + 1][f"{other}_door"]
        if (
            before == "open"
            and after in {"open", "closed"}
            and other_before == other_after
        ):
            response = {
                "index": index,
                "switch": switch,
                "door": door,
                "before": before,
                "after": after,
            }
            break
    if response is None:
        raise ContractError("history lacks an observable open-door response witness")
    return mapping, response


def derive_alignment_sources_from_j62(
    data_dir: str | Path,
    output_path: str | Path,
    config: Mapping[str, Any],
    *,
    latent_dir: str | Path | None = None,
    splits: Sequence[str] = ("train", "dev"),
    formal: bool = True,
) -> dict[str, Any]:
    """Derive the audited sidecar from J6.2 observable states and histories.

    No target is hand-authored and no rule factor/name enters model-visible text.
    Rule IDs remain private only to verify complete C0-C3 root quartets.
    """

    from .adapters import _load_feature_hashes, _verify_source_receipt

    root = Path(data_dir)
    _verify_source_receipt(root, config, formal)
    feature_hashes = (
        _load_feature_hashes(root, Path(latent_dir), config)
        if latent_dir is not None
        else None
    )
    selected = tuple(str(split) for split in splits)
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(split not in {"train", "dev"} for split in selected)
    ):
        raise ContractError("alignment sources may be derived only from train/dev")
    state_rows = read_jsonl(root / "private" / "state_targets.jsonl")
    states: dict[str, Mapping[str, str]] = {}
    for row in state_rows:
        frame_id = row.get("frame_id")
        target = row.get("target")
        if (
            not isinstance(frame_id, str)
            or not frame_id
            or frame_id in states
            or not isinstance(target, Mapping)
            or set(target) != {"agent_on_switch", "red_door", "blue_door"}
        ):
            raise ContractError("task-state sidecar row is invalid")
        states[frame_id] = {str(key): str(value) for key, value in target.items()}

    labels: dict[tuple[str, str], Mapping[str, Any]] = {}
    for split in selected:
        for row in read_jsonl(root / "private" / f"labels_{split}.jsonl"):
            key = (str(row.get("root_id")), str(row.get("gold_rule_id")))
            if key in labels:
                raise ContractError("private root/rule label is duplicated")
            labels[key] = row

    source_rows: list[dict[str, Any]] = []
    root_rows = read_jsonl(root / "private" / "roots.jsonl")
    for root_row in root_rows:
        split = root_row.get("split")
        if split not in selected:
            continue
        root_id = root_row.get("root_id")
        actions = root_row.get("actions")
        sequences = root_row.get("frame_sequences")
        world = root_row.get("world_spec")
        if (
            not isinstance(root_id, str)
            or not root_id
            or not isinstance(actions, list)
            or not isinstance(sequences, Mapping)
            or set(sequences) != set(RULE_ORDER)
            or not isinstance(world, Mapping)
        ):
            raise ContractError("private root source is invalid")
        switches = world.get("switches")
        if not isinstance(switches, Mapping) or set(switches) != {"red", "blue"}:
            raise ContractError("world switch positions are invalid")
        position_values = [
            _position_value(switches[color]) for color in ("red", "blue")
        ]
        if len(set(position_values)) != 2:
            raise ContractError("red/blue switches cannot share a position")
        for rule_id in RULE_ORDER:
            frame_ids = sequences[rule_id]
            label = labels.get((root_id, rule_id))
            if (
                not isinstance(frame_ids, list)
                or len(frame_ids) != len(actions) + 1
                or label is None
                or label.get("frame_ids") != frame_ids
                or any(frame_id not in states for frame_id in frame_ids)
                or (
                    feature_hashes is not None
                    and any(frame_id not in feature_hashes for frame_id in frame_ids)
                )
            ):
                raise ContractError(
                    "alignment root/rule history differs from labels/states"
                )
            trace_states = [states[frame_id] for frame_id in frame_ids]
            mapping, response = _derive_witnesses(trace_states, actions)
            scene_index = 0
            scene_state = trace_states[scene_index]
            scene_atoms = [
                _semantic_atom_row(
                    fact_path=f"frame[{scene_index}].agent_on_switch",
                    field="agent_on_switch",
                    value=(
                        f"{scene_state['agent_on_switch']} switch"
                        if scene_state["agent_on_switch"] in {"red", "blue"}
                        else "neither switch"
                    ),
                    allowed_values=("red switch", "blue switch", "neither switch"),
                    evidence=(scene_index,),
                ),
                _semantic_atom_row(
                    fact_path=f"frame[{scene_index}].red_door",
                    field="red_door",
                    value=scene_state["red_door"],
                    allowed_values=("closed", "open"),
                    evidence=(scene_index,),
                ),
                _semantic_atom_row(
                    fact_path=f"frame[{scene_index}].blue_door",
                    field="blue_door",
                    value=scene_state["blue_door"],
                    allowed_values=("closed", "open"),
                    evidence=(scene_index,),
                ),
            ]
            atomic_targets: list[dict[str, Any]] = []
            atomic_specs = (
                (
                    "agent_on_switch",
                    "atomic.agent_on_switch.v1",
                    "Report which switch the agent occupies.",
                    ("red switch", "blue switch", "neither switch"),
                ),
                (
                    "red_door",
                    "atomic.red_door.v1",
                    "Report the red door state.",
                    ("closed", "open"),
                ),
                (
                    "blue_door",
                    "atomic.blue_door.v1",
                    "Report the blue door state.",
                    ("closed", "open"),
                ),
            )
            for field, template, query, allowed in atomic_specs:
                index = _pick_state_index(
                    trace_states, field, f"{root_id}|{rule_id}|{field}"
                )
                raw_value = trace_states[index][field]
                value = (
                    f"{raw_value} switch"
                    if field == "agent_on_switch" and raw_value in {"red", "blue"}
                    else ("neither switch" if field == "agent_on_switch" else raw_value)
                )
                atomic_targets.append(
                    _target_row(
                        template_id=template,
                        query_text=query,
                        frame_indices=(index,),
                        atoms=(
                            _semantic_atom_row(
                                fact_path=f"frame[{index}].{field}",
                                field=field,
                                value=value,
                                allowed_values=allowed,
                                evidence=(index,),
                            ),
                        ),
                    )
                )

            def transition_target(
                witness: Mapping[str, Any], kind: str
            ) -> dict[str, Any]:
                index = int(witness["index"])
                prefix = "mapping" if kind == "mapping_witness" else "response"
                atoms = (
                    _semantic_atom_row(
                        fact_path=f"{prefix}_witness.interacted_switch",
                        field="interacted_switch",
                        value=f"{witness['switch']} switch",
                        allowed_values=("red switch", "blue switch"),
                        evidence=(index, index + 1),
                    ),
                    _semantic_atom_row(
                        fact_path=f"{prefix}_witness.affected_door",
                        field="affected_door",
                        value=f"{witness['door']} door",
                        allowed_values=("red door", "blue door"),
                        evidence=(index, index + 1),
                    ),
                    _semantic_atom_row(
                        fact_path=f"{prefix}_witness.before_state",
                        field="before_state",
                        value=str(witness["before"]),
                        allowed_values=("closed", "open"),
                        evidence=(index,),
                    ),
                    _semantic_atom_row(
                        fact_path=f"{prefix}_witness.after_state",
                        field="after_state",
                        value=str(witness["after"]),
                        allowed_values=("closed", "open"),
                        evidence=(index + 1,),
                    ),
                )
                return _target_row(
                    template_id=f"transition.{kind}.v1",
                    query_text="Describe the visible result of this INTERACT transition.",
                    frame_indices=(index, index + 1),
                    action_index=index,
                    witness_kind=kind,
                    atoms=atoms,
                )

            mapping_target = transition_target(mapping, "mapping_witness")
            response_target = transition_target(response, "response_witness")
            history_atoms: list[dict[str, Any]] = []
            for prefix, witness in (("mapping", mapping), ("response", response)):
                index = int(witness["index"])
                history_atoms.extend(
                    (
                        _semantic_atom_row(
                            fact_path=f"{prefix}_witness.interacted_switch",
                            field=f"{prefix}_interacted_switch",
                            value=f"{witness['switch']} switch",
                            allowed_values=("red switch", "blue switch"),
                            evidence=(index, index + 1),
                        ),
                        _semantic_atom_row(
                            fact_path=f"{prefix}_witness.affected_door",
                            field=f"{prefix}_affected_door",
                            value=f"{witness['door']} door",
                            allowed_values=("red door", "blue door"),
                            evidence=(index, index + 1),
                        ),
                        _semantic_atom_row(
                            fact_path=f"{prefix}_witness.before_state",
                            field=f"{prefix}_before_state",
                            value=str(witness["before"]),
                            allowed_values=("closed", "open"),
                            evidence=(index,),
                        ),
                        _semantic_atom_row(
                            fact_path=f"{prefix}_witness.after_state",
                            field=f"{prefix}_after_state",
                            value=str(witness["after"]),
                            allowed_values=("closed", "open"),
                            evidence=(index + 1,),
                        ),
                    )
                )
            source_rows.append(
                {
                    "schema_version": 1,
                    "sample_id": str(label["sample_id"]),
                    "root_id": root_id,
                    "rule_id": rule_id,
                    "split": split,
                    "history": {"frame_ids": frame_ids, "actions": actions},
                    "targets": {
                        "scene": _target_row(
                            template_id="scene.three_state.v1",
                            query_text="Describe the three current observable states.",
                            frame_indices=(scene_index,),
                            atoms=scene_atoms,
                        ),
                        "atomic": atomic_targets,
                        "spatial": [
                            _target_row(
                                template_id=f"spatial.{color}_switch.v1",
                                query_text=f"Report the {color} switch location.",
                                frame_indices=(0,),
                                atoms=(
                                    _semantic_atom_row(
                                        fact_path=f"world.{color}_switch_position",
                                        field=f"{color}_switch_position",
                                        value=position_values[index],
                                        allowed_values=position_values,
                                        evidence=(0,),
                                    ),
                                ),
                            )
                            for index, color in enumerate(("red", "blue"))
                        ],
                        "transition": {
                            "mapping_witness": mapping_target,
                            "response_witness": response_target,
                        },
                        "history": _target_row(
                            template_id="history.two_witness_summary.v1",
                            query_text="Summarize the two observed interaction outcomes.",
                            frame_indices=tuple(range(len(frame_ids))),
                            atoms=history_atoms,
                        ),
                    },
                }
            )
    write_jsonl(output_path, source_rows)
    sources = load_alignment_sources(output_path)
    records = generate_broad_alignment_records(sources)
    expected_roots = sum(config["data"]["root_counts"][split] for split in selected)
    if formal and (
        len(sources) != expected_roots * 4
        or len(records) != expected_roots * RECORDS_PER_ROOT
    ):
        raise ContractError("formal derived alignment denominator differs")
    value_counts: dict[str, int] = defaultdict(int)
    for record in records:
        for atom in record.semantic_atoms:
            value_counts[f"{record.family}:{atom.field}:{atom.value}"] += 1
    return {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "source_file_sha256": sha256_file(output_path),
        "latent_cache_verified": feature_hashes is not None,
        "roots": len(sources) // 4,
        "root_rule_sources": len(sources),
        "records": len(records),
        "records_per_root_rule": RECORDS_PER_ROOT_RULE,
        "family_quotas": FAMILY_QUOTAS,
        "semantic_value_counts": dict(sorted(value_counts.items())),
        "explicit_mapping_and_response_witnesses": True,
        "private_rule_tokens_absent_from_targets": True,
        "performance_gate": None,
    }


def audit_alignment_sources_against_data(
    alignment_sources_path: str | Path,
    data_dir: str | Path,
    config: Mapping[str, Any],
    *,
    latent_dir: str | Path | None = None,
    splits: Sequence[str] = ("train",),
    formal: bool = True,
) -> dict[str, Any]:
    """Re-derive and compare observable supervision against the live J6.2 data.

    A self-consistent sidecar is not sufficient evidence: its history may match
    J6.2 while one or more observable state targets were edited or came from a
    stale derivation.  Formal training therefore reconstructs the selected
    split(s) from the currently verified private state/history artifacts and
    requires exact structured equality before any model step.
    """

    selected = tuple(str(split) for split in splits)
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(split not in {"train", "dev"} for split in selected)
    ):
        raise ContractError("alignment audit may cover only train/dev splits")
    submitted = [
        source
        for source in load_alignment_sources(alignment_sources_path)
        if source.split in selected
    ]
    with tempfile.TemporaryDirectory(prefix="switchdoor-j6-alignment-audit-") as temp:
        canonical_path = Path(temp) / "canonical_alignment_sources.jsonl"
        derive_alignment_sources_from_j62(
            data_dir,
            canonical_path,
            config,
            latent_dir=latent_dir,
            splits=selected,
            formal=formal,
        )
        canonical = load_alignment_sources(canonical_path)
    if submitted != canonical:
        raise ContractError(
            "alignment sources differ from the deterministic current J6.2 "
            "observable-state derivation"
        )
    return {
        "schema_version": 1,
        "selected_splits": list(selected),
        "root_rule_sources": len(canonical),
        "canonical_match": True,
        "performance_gate": None,
    }
