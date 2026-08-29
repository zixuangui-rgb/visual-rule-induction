"""Dependency-injected Stage 5 execution core.

The server owns model loading and batching.  This module owns the scientific
sequence, input firewalls, fixed row schema and cost calculation.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

import torch
from switchdoor_ab.contracts import ContractError as ReaderContractError
from switchdoor_ab.contracts import Event, TypedRule
from switchdoor_ab.reader import Reader

from .belief import (
    UNKNOWN_TOKEN,
    ReaderCallReceipt,
    VerifiedRuleToken,
    call_reader_once,
    exact_online_token,
    oracle_token,
)
from .bridge import FrozenJepaDecisionBridge, route_for_token
from .config import PROTOCOL_ID, load_config, scientific_config_sha256
from .contracts import ContractError, canonical_sha256
from .decision_execution import DecisionJournal, decision_claim
from .reader_execution import registered_reader_query_id


@dataclass(frozen=True, slots=True)
class AcquisitionRecord:
    schema: str
    protocol_id: str
    scientific_config_sha256: str
    acquisition_id: str
    root_id: str
    mapping: str
    reader_seed: int
    template_id: str
    pre_events: tuple[dict[str, Any], ...]
    post_events: tuple[dict[str, Any], ...]
    pre_semantic_signature: str
    post_semantic_signature: str
    pre_reader_call: dict[str, Any]
    post_reader_call: dict[str, Any]
    qwen_final_rule: str
    qwen_final_provenance: str
    qwen_supporting_event_ids: tuple[str, ...]
    blocked_final_rule: str
    reader_call_count: int
    qwen_blocked_shared_receipts: bool
    private_fields_seen_by_reader: tuple[str, ...]
    prediction_entered_ledger: bool

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        for key in ("pre_events", "post_events"):
            value[key] = list(value[key])
        value["qwen_supporting_event_ids"] = list(self.qwen_supporting_event_ids)
        value["private_fields_seen_by_reader"] = list(self.private_fields_seen_by_reader)
        return value

    @property
    def qwen_token(self) -> VerifiedRuleToken:
        try:
            mapping = TypedRule(self.qwen_final_rule)
        except ValueError as exc:
            raise ContractError("acquisition has an invalid qwen rule") from exc
        if mapping is TypedRule.UNKNOWN:
            return UNKNOWN_TOKEN
        return VerifiedRuleToken(
            mapping,
            self.qwen_final_provenance,
            self.qwen_supporting_event_ids,
            canonical_sha256(self.post_reader_call),
        )


class DecisionAcquisition(Protocol):
    """Narrow input contract shared by formal and interface-census decisions."""

    acquisition_id: str
    root_id: str
    mapping: str
    reader_seed: int
    template_id: str

    @property
    def qwen_token(self) -> VerifiedRuleToken: ...


@dataclass(frozen=True, slots=True)
class BridgeAcquisitionRecord:
    """One post-evidence Reader call for the non-promotional interface census."""

    schema: str
    protocol_id: str
    scientific_config_sha256: str
    acquisition_id: str
    root_id: str
    mapping: str
    reader_seed: int
    stack_id: str
    template_id: str
    transform: str
    context_id: str
    post_events: tuple[dict[str, Any], ...]
    post_semantic_signature: str
    reader_call: dict[str, Any]
    qwen_final_rule: str
    qwen_final_provenance: str
    qwen_supporting_event_ids: tuple[str, ...]
    blocked_final_rule: str
    reader_call_count: int
    qwen_blocked_shared_receipt: bool
    private_fields_seen_by_reader: tuple[str, ...]
    prediction_entered_ledger: bool

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["post_events"] = list(value["post_events"])
        value["qwen_supporting_event_ids"] = list(self.qwen_supporting_event_ids)
        value["private_fields_seen_by_reader"] = list(self.private_fields_seen_by_reader)
        return value

    @property
    def qwen_token(self) -> VerifiedRuleToken:
        try:
            mapping = TypedRule(self.qwen_final_rule)
        except ValueError as exc:
            raise ContractError("bridge acquisition has an invalid qwen rule") from exc
        if mapping is TypedRule.UNKNOWN:
            return UNKNOWN_TOKEN
        return VerifiedRuleToken(
            mapping,
            self.qwen_final_provenance,
            self.qwen_supporting_event_ids,
            canonical_sha256(self.reader_call),
        )


@dataclass(frozen=True, slots=True)
class DecisionRow:
    schema: str
    protocol_id: str
    scientific_config_sha256: str
    decision_id: str
    acquisition_id: str
    root_id: str
    mapping: str
    reader_seed: int
    stack_id: str
    template_id: str
    transform: str
    context_id: str
    arm_id: str
    execution_index: int
    typed_rule: str
    rule_input_source: str
    predictor_route: str
    chosen_action_index: int | None
    gold_action_index: int
    oracle_completion_length: int
    selected_real_remaining_length: int | None
    post_feedback_penalized_primitive_action_cost: float
    failure_penalty: int
    model_output_status: str
    jepa_decision: dict[str, Any]
    checkpoint_binding_sha256: str
    current_frame_sha256: str
    real_successor_frame_sha256: str | None
    real_transition_replayed: bool
    private_fields_seen_by_model: tuple[str, ...]
    prediction_entered_ledger_or_belief: bool
    optimizer_updates: int

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["private_fields_seen_by_model"] = list(self.private_fields_seen_by_model)
        return value


def acquire_verified_rule(
    *,
    root_id: str,
    mapping: str,
    reader_seed: int,
    template_id: str,
    pre_events: Sequence[Event],
    post_events: Sequence[Event],
    pre_semantic_signature: str,
    post_semantic_signature: str,
    reader: Reader,
    input_token_counts: tuple[int | None, int | None] = (None, None),
) -> AcquisitionRecord:
    """Issue exactly two delayed-panel calls and share their bytes with blocked."""

    if mapping not in {"same_color", "cross_color"} or reader_seed not in {0, 1, 2}:
        raise ContractError("acquisition identity is outside the registered design")
    if any(event.informative for event in pre_events):
        raise ContractError("pre-evidence history contains an informative event")
    if tuple(post_events[: len(pre_events)]) != tuple(pre_events):
        raise ContractError("post-evidence ledger is not an append-only extension")
    informative = [event for event in post_events if event.informative]
    if len(informative) != 1 or post_events[-1] is not informative[0]:
        raise ContractError("post-evidence history must end in exactly one informative event")
    belief, pre_receipt = call_reader_once(
        reader,
        pre_events,
        query_point="pre_evidence",
        belief=UNKNOWN_TOKEN,
        input_token_count=input_token_counts[0],
        query_id=registered_reader_query_id(
            panel="formal",
            root_id=root_id,
            mapping=mapping,
            reader_seed=reader_seed,
            query_point="pre_evidence",
        ),
    )
    belief, post_receipt = call_reader_once(
        reader,
        post_events,
        query_point="post_informative_interact",
        belief=belief,
        input_token_count=input_token_counts[1],
        query_id=registered_reader_query_id(
            panel="formal",
            root_id=root_id,
            mapping=mapping,
            reader_seed=reader_seed,
            query_point="post_informative_interact",
        ),
    )
    identity = {
        "root_id": root_id,
        "mapping": mapping,
        "reader_seed": reader_seed,
        "template_id": template_id,
    }
    acquisition_id = f"s5a_{canonical_sha256(identity)[:24]}"
    return AcquisitionRecord(
        schema="switchdoor-stage5-acquisition-v1",
        protocol_id=PROTOCOL_ID,
        scientific_config_sha256=scientific_config_sha256(),
        acquisition_id=acquisition_id,
        root_id=root_id,
        mapping=mapping,
        reader_seed=reader_seed,
        template_id=template_id,
        pre_events=tuple(event.to_model_dict() for event in pre_events),
        post_events=tuple(event.to_model_dict() for event in post_events),
        pre_semantic_signature=pre_semantic_signature,
        post_semantic_signature=post_semantic_signature,
        pre_reader_call=pre_receipt.to_dict(),
        post_reader_call=post_receipt.to_dict(),
        qwen_final_rule=belief.mapping.value,
        qwen_final_provenance=belief.provenance,
        qwen_supporting_event_ids=belief.supporting_event_ids,
        blocked_final_rule=TypedRule.UNKNOWN.value,
        reader_call_count=2,
        qwen_blocked_shared_receipts=True,
        private_fields_seen_by_reader=(),
        prediction_entered_ledger=False,
    )


def acquire_bridge_verified_rule(
    *,
    root_id: str,
    mapping: str,
    reader_seed: int,
    stack_id: str,
    template_id: str,
    transform: str,
    context_id: str,
    post_events: Sequence[Event],
    post_semantic_signature: str,
    reader: Reader,
    input_token_count: int | None = None,
) -> BridgeAcquisitionRecord:
    """Issue the census's single decisive post-evidence Reader call."""

    if mapping not in {"same_color", "cross_color"} or reader_seed not in {0, 1, 2}:
        raise ContractError("bridge acquisition identity is outside the registered design")
    informative = [event for event in post_events if event.informative]
    if len(informative) != 1 or post_events[-1] is not informative[0]:
        raise ContractError("bridge history must end in exactly one informative event")
    belief, receipt = call_reader_once(
        reader,
        post_events,
        query_point="bridge_post",
        belief=UNKNOWN_TOKEN,
        input_token_count=input_token_count,
        query_id=registered_reader_query_id(
            panel="bridge",
            root_id=root_id,
            mapping=mapping,
            reader_seed=reader_seed,
            query_point="bridge_post",
        ),
    )
    identity = {
        "root_id": root_id,
        "mapping": mapping,
        "reader_seed": reader_seed,
        "stack_id": stack_id,
        "template_id": template_id,
    }
    return BridgeAcquisitionRecord(
        schema="switchdoor-stage5-bridge-acquisition-v1",
        protocol_id=PROTOCOL_ID,
        scientific_config_sha256=scientific_config_sha256(),
        acquisition_id=f"s5ba_{canonical_sha256(identity)[:24]}",
        root_id=root_id,
        mapping=mapping,
        reader_seed=reader_seed,
        stack_id=stack_id,
        template_id=template_id,
        transform=transform,
        context_id=context_id,
        post_events=tuple(event.to_model_dict() for event in post_events),
        post_semantic_signature=post_semantic_signature,
        reader_call=receipt.to_dict(),
        qwen_final_rule=belief.mapping.value,
        qwen_final_provenance=belief.provenance,
        qwen_supporting_event_ids=belief.supporting_event_ids,
        blocked_final_rule=TypedRule.UNKNOWN.value,
        reader_call_count=1,
        qwen_blocked_shared_receipt=True,
        private_fields_seen_by_reader=(),
        prediction_entered_ledger=False,
    )


def token_for_arm(
    arm_id: str,
    *,
    mapping: str,
    post_events: Sequence[Event],
    acquisition: DecisionAcquisition,
) -> VerifiedRuleToken:
    if arm_id == "oracle_rule_from_start_jepa":
        return oracle_token(mapping)
    if arm_id == "exact_online_event_jepa":
        return exact_online_token(post_events, arm_id=arm_id)
    if arm_id == "qwen_online_verified_jepa":
        return acquisition.qwen_token
    if arm_id == "reader_output_blocked_blind_jepa":
        return UNKNOWN_TOKEN
    raise ContractError("unregistered Stage 5 arm")


def _records(cell: Sequence[Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for item in cell:
        value = item.record if hasattr(item, "record") else item
        if not isinstance(value, Mapping):
            raise ContractError("decision cell contains a malformed transition")
        result.append(dict(value))
    return sorted(result, key=lambda row: int(row.get("action_index", -1)))


def score_real_first_decision(
    *,
    cell: Sequence[Any],
    bridge: FrozenJepaDecisionBridge,
    current_latent: torch.Tensor,
    token: VerifiedRuleToken,
    acquisition: DecisionAcquisition,
    arm_id: str,
    execution_index: int,
    stack_id: str,
    transform: str,
    context_id: str,
    checkpoint_binding_sha256: str,
    before_model_call: Callable[[], None] | None = None,
) -> DecisionRow:
    """Score one learned first action against its real registered successor."""

    rows = _records(cell)
    if len(rows) != 5 or [int(row["action_index"]) for row in rows] != list(range(5)):
        raise ContractError("decision cell must contain the five registered actions")
    if any(
        row.get("root_id") != acquisition.root_id
        or row.get("mapping") != acquisition.mapping
        or row.get("context_id") != context_id
        for row in rows
    ):
        raise ContractError("decision cell identity differs from its run block")
    current_ids = {str(row.get("current_frame_id")) for row in rows}
    gold_actions = {str(row.get("gold_action")) for row in rows}
    if len(current_ids) != 1 or len(gold_actions) != 1:
        raise ContractError("decision cell current frame or gold action is inconsistent")
    action_order = tuple(load_config()["jepa"]["action_order"])
    if tuple(row.get("action") for row in rows) != action_order:
        raise ContractError("decision cell action labels differ from their registered indices")
    gold_action = next(iter(gold_actions))
    if gold_action not in action_order:
        raise ContractError("decision cell gold action is unregistered")
    gold_index = action_order.index(gold_action)
    distances = [int(row["remaining_distance"]) for row in rows]
    if any(distance < 0 for distance in distances):
        raise ContractError("real successor distance must be non-negative")
    oracle_length = 1 + min(distances)
    if 1 + distances[gold_index] != oracle_length or distances.count(min(distances)) != 1:
        raise ContractError("registered decision does not have one exact gold action")
    failure_penalty = int(load_config()["analysis"]["failure_penalty_multiplier"]) * oracle_length
    if before_model_call is not None:
        before_model_call()
    receipt = bridge.decide(current_latent, token)
    if receipt.stack_id != stack_id:
        raise ContractError("JEPA bridge stack differs from its run block")
    chosen = receipt.chosen_action_index
    if chosen is None:
        cost = float(failure_penalty)
        successor = None
    else:
        if not 0 <= chosen < 5:
            raise ContractError("JEPA selected an out-of-range action")
        cost = float(1 + distances[chosen])
        successor = str(rows[chosen]["next_frame_id"])
    identity = {
        "acquisition_id": acquisition.acquisition_id,
        "stack_id": stack_id,
        "arm_id": arm_id,
    }
    return DecisionRow(
        schema="switchdoor-stage5-decision-row-v1",
        protocol_id=PROTOCOL_ID,
        scientific_config_sha256=scientific_config_sha256(),
        decision_id=f"s5d_{canonical_sha256(identity)[:24]}",
        acquisition_id=acquisition.acquisition_id,
        root_id=acquisition.root_id,
        mapping=acquisition.mapping,
        reader_seed=acquisition.reader_seed,
        stack_id=stack_id,
        template_id=acquisition.template_id,
        transform=transform,
        context_id=context_id,
        arm_id=arm_id,
        execution_index=execution_index,
        typed_rule=token.mapping.value,
        rule_input_source=token.provenance,
        predictor_route=receipt.predictor_route,
        chosen_action_index=chosen,
        gold_action_index=gold_index,
        oracle_completion_length=oracle_length,
        selected_real_remaining_length=None if chosen is None else distances[chosen],
        post_feedback_penalized_primitive_action_cost=cost,
        failure_penalty=failure_penalty,
        model_output_status=receipt.model_output_status,
        jepa_decision=receipt.to_dict(),
        checkpoint_binding_sha256=checkpoint_binding_sha256,
        current_frame_sha256=next(iter(current_ids)),
        real_successor_frame_sha256=successor,
        real_transition_replayed=True,
        private_fields_seen_by_model=(),
        prediction_entered_ledger_or_belief=False,
        optimizer_updates=0,
    )


def _execute_registered_decision(
    *,
    panel: str,
    journal: DecisionJournal | None,
    cell: Sequence[Any],
    bridge: FrozenJepaDecisionBridge,
    current_latent: torch.Tensor,
    token: VerifiedRuleToken,
    acquisition: DecisionAcquisition,
    arm_id: str,
    execution_index: int,
    stack_id: str,
    transform: str,
    context_id: str,
    checkpoint_binding_sha256: str,
) -> dict[str, Any]:
    identity = {
        "acquisition_id": acquisition.acquisition_id,
        "stack_id": stack_id,
        "arm_id": arm_id,
    }
    decision_id = f"s5d_{canonical_sha256(identity)[:24]}"
    records = _records(cell)
    current_ids = {str(row.get("current_frame_id")) for row in records}
    if len(current_ids) != 1:
        raise ContractError("decision journal cannot identify one real current frame")
    predictor_route, _rule_id = route_for_token(token)
    claim = decision_claim(
        panel=panel,
        decision_id=decision_id,
        acquisition_id=acquisition.acquisition_id,
        root_id=acquisition.root_id,
        mapping=acquisition.mapping,
        reader_seed=acquisition.reader_seed,
        stack_id=stack_id,
        arm_id=arm_id,
        execution_index=execution_index,
        typed_rule=token.mapping.value,
        rule_input_source=token.provenance,
        predictor_route=predictor_route,
        checkpoint_binding_sha256=checkpoint_binding_sha256,
        current_frame_sha256=next(iter(current_ids)),
    )

    def compute(before_model_call: Callable[[], None] | None = None) -> dict[str, Any]:
        return score_real_first_decision(
            cell=cell,
            bridge=bridge,
            current_latent=current_latent,
            token=token,
            acquisition=acquisition,
            arm_id=arm_id,
            execution_index=execution_index,
            stack_id=stack_id,
            transform=transform,
            context_id=context_id,
            checkpoint_binding_sha256=checkpoint_binding_sha256,
            before_model_call=before_model_call,
        ).to_dict()

    return compute() if journal is None else journal.run(claim, compute)


def shared_receipt_identity(receipt: ReaderCallReceipt) -> str:
    """Stable receipt identity used by the qwen and blocked conditions."""

    return canonical_sha256(receipt.to_dict())


Encoder = Callable[[bytes], torch.Tensor]


def run_formal_panel(
    *,
    assignments: Sequence[Any],
    readers: Mapping[int, Reader],
    bridges: Mapping[str, FrozenJepaDecisionBridge],
    encode_png: Encoder,
    token_counter: Callable[[Sequence[Event]], int],
    checkpoint_binding_sha256: Mapping[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run the complete formal Cartesian product without training or adaptive calls."""

    acquisition_rows = run_formal_acquisitions(
        assignments=assignments,
        readers=readers,
        token_counter=token_counter,
    )
    decision_rows = run_formal_decisions(
        assignments=assignments,
        acquisitions=acquisition_rows,
        bridges=bridges,
        encode_png=encode_png,
        checkpoint_binding_sha256=checkpoint_binding_sha256,
    )
    return acquisition_rows, decision_rows


def run_formal_acquisitions(
    *,
    assignments: Sequence[Any],
    readers: Mapping[int, Reader],
    token_counter: Callable[[Sequence[Event]], int],
) -> list[dict[str, Any]]:
    """Run Reader seeds sequentially so three 9B models never need to coexist."""

    from .history import build_diagnostic_history, semantic_signature

    if set(readers) != {0, 1, 2}:
        raise ContractError("formal run requires the three registered Reader seeds")
    acquisitions: dict[tuple[str, str, int], AcquisitionRecord] = {}
    for reader_seed in range(3):
        reader = readers[reader_seed]
        try:
            for assignment in assignments:
                root_id = str(assignment.root_id)
                template_id = str(assignment.template_id)
                for mapping in ("same_color", "cross_color"):
                    history = build_diagnostic_history(template_id, mapping)
                    record = acquire_verified_rule(
                        root_id=root_id,
                        mapping=mapping,
                        reader_seed=reader_seed,
                        template_id=template_id,
                        pre_events=history.pre_events,
                        post_events=history.post_events,
                        pre_semantic_signature=semantic_signature(history.pre_events),
                        post_semantic_signature=semantic_signature(history.post_events),
                        reader=reader,
                        input_token_counts=(
                            token_counter(history.pre_events),
                            token_counter(history.post_events),
                        ),
                    )
                    key = (root_id, mapping, reader_seed)
                    if key in acquisitions:
                        raise ContractError("formal acquisition was sampled twice")
                    acquisitions[key] = record
        finally:
            close = getattr(reader, "close", None)
            if callable(close):
                close()
    if len(acquisitions) != int(load_config()["fixed_denominator"]["formal_acquisition_rows"]):
        raise ContractError("formal acquisition denominator changed")
    return [record.to_dict() for record in acquisitions.values()]


def _bridge_stack_ids() -> dict[int, str]:
    from .design import registered_stacks

    order_seed = int(load_config()["population"]["bridge"]["jepa_order_seed"])
    result = {
        stack.reader_seed: stack.stack_id
        for stack in registered_stacks()
        if stack.order_seed == order_seed
    }
    if set(result) != {0, 1, 2}:
        raise ContractError("bridge census does not resolve one registered stack per Reader seed")
    return result


def run_bridge_acquisitions(
    *,
    readers: Mapping[int, Reader],
    token_counter: Callable[[Sequence[Event]], int],
) -> list[dict[str, Any]]:
    """Run exactly six one-call Reader cells on the disjoint bridge root."""

    from .history import BRIDGE_TEMPLATE, build_diagnostic_history, semantic_signature
    from .population import bridge_assignment

    if set(readers) != {0, 1, 2}:
        raise ContractError("bridge census requires the three registered Reader seeds")
    assignment = bridge_assignment()
    stack_ids = _bridge_stack_ids()
    acquisitions: dict[tuple[str, int], BridgeAcquisitionRecord] = {}
    for reader_seed in range(3):
        reader = readers[reader_seed]
        try:
            for mapping in ("same_color", "cross_color"):
                history = build_diagnostic_history(BRIDGE_TEMPLATE, mapping)
                record = acquire_bridge_verified_rule(
                    root_id=assignment.root_id,
                    mapping=mapping,
                    reader_seed=reader_seed,
                    stack_id=stack_ids[reader_seed],
                    template_id=BRIDGE_TEMPLATE.template_id,
                    transform=assignment.transform,
                    context_id=assignment.context_id,
                    post_events=history.post_events,
                    post_semantic_signature=semantic_signature(history.post_events),
                    reader=reader,
                    input_token_count=token_counter(history.post_events),
                )
                key = (mapping, reader_seed)
                if key in acquisitions:
                    raise ContractError("bridge acquisition was sampled twice")
                acquisitions[key] = record
        finally:
            close = getattr(reader, "close", None)
            if callable(close):
                close()
    if len(acquisitions) != int(load_config()["population"]["bridge"]["census_cells"]):
        raise ContractError("bridge acquisition denominator changed")
    return [record.to_dict() for record in acquisitions.values()]


def acquisition_from_dict(value: Mapping[str, Any]) -> AcquisitionRecord:
    from .scoring import ACQUISITION_FIELDS

    if set(value) != ACQUISITION_FIELDS:
        raise ContractError("acquisition row fields changed")
    converted = dict(value)
    for field in (
        "pre_events",
        "post_events",
        "qwen_supporting_event_ids",
        "private_fields_seen_by_reader",
    ):
        if not isinstance(converted[field], list):
            raise ContractError(f"acquisition {field} must be an array")
        converted[field] = tuple(converted[field])
    try:
        return AcquisitionRecord(**converted)
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError("acquisition row cannot be rehydrated") from exc


def bridge_acquisition_from_dict(value: Mapping[str, Any]) -> BridgeAcquisitionRecord:
    from .scoring import BRIDGE_ACQUISITION_FIELDS

    if set(value) != BRIDGE_ACQUISITION_FIELDS:
        raise ContractError("bridge acquisition row fields changed")
    converted = dict(value)
    for field in ("post_events", "qwen_supporting_event_ids", "private_fields_seen_by_reader"):
        if not isinstance(converted[field], list):
            raise ContractError(f"bridge acquisition {field} must be an array")
        converted[field] = tuple(converted[field])
    try:
        return BridgeAcquisitionRecord(**converted)
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError("bridge acquisition row cannot be rehydrated") from exc


def run_bridge_decisions(
    *,
    acquisitions: Sequence[Mapping[str, Any] | BridgeAcquisitionRecord],
    bridges: Mapping[str, FrozenJepaDecisionBridge],
    encode_png: Encoder,
    checkpoint_binding_sha256: Mapping[str, str],
    decision_journal: DecisionJournal | None = None,
) -> list[dict[str, Any]]:
    """Run the four arms on six interface cells; these rows are never formal n."""

    from .config import ARMS
    from .population import bridge_assignment, bridge_cell_transitions

    assignment = bridge_assignment()
    stack_ids = _bridge_stack_ids()
    selected_stack_ids = set(stack_ids.values())
    if not selected_stack_ids <= set(bridges) or not selected_stack_ids <= set(
        checkpoint_binding_sha256
    ):
        raise ContractError("bridge census lacks one bound JEPA stack per Reader seed")
    typed = [
        value if isinstance(value, BridgeAcquisitionRecord) else bridge_acquisition_from_dict(value)
        for value in acquisitions
    ]
    by_key = {(value.mapping, value.reader_seed): value for value in typed}
    expected_keys = {
        (mapping, reader_seed)
        for mapping in ("same_color", "cross_color")
        for reader_seed in range(3)
    }
    if set(by_key) != expected_keys or len(typed) != len(expected_keys):
        raise ContractError("bridge decision phase requires all six unique acquisitions")
    all_transitions = bridge_cell_transitions(assignment)
    latent_cache: dict[str, torch.Tensor] = {}
    decisions: list[dict[str, Any]] = []
    for reader_seed in range(3):
        stack_id = stack_ids[reader_seed]
        for mapping_index, mapping in enumerate(("same_color", "cross_color")):
            acquisition = by_key[(mapping, reader_seed)]
            if acquisition.stack_id != stack_id:
                raise ContractError("bridge acquisition uses the wrong registered JEPA stack")
            cell = tuple(
                transition
                for transition in all_transitions
                if transition.record["mapping"] == mapping
            )
            if len(cell) != 5 or len({transition.current_png for transition in cell}) != 1:
                raise ContractError("bridge mapping cell lacks one shared real current frame")
            frame_id = str(cell[0].record["current_frame_id"])
            if frame_id not in latent_cache:
                latent = encode_png(cell[0].current_png)
                if not isinstance(latent, torch.Tensor):
                    latent = torch.as_tensor(latent)
                if tuple(latent.shape) == (49, 768):
                    latent = latent.unsqueeze(0)
                if tuple(latent.shape) != (1, 49, 768) or not torch.isfinite(latent).all():
                    raise ContractError("frozen encoder returned an invalid bridge latent")
                latent_cache[frame_id] = latent.detach()
            rotation = (reader_seed * 2 + mapping_index) % len(ARMS)
            arm_order = ARMS[rotation:] + ARMS[:rotation]
            for execution_index, arm_id in enumerate(arm_order):
                token = token_for_arm(
                    arm_id,
                    mapping=mapping,
                    post_events=history_for_bridge_record(acquisition),
                    acquisition=acquisition,
                )
                decisions.append(
                    _execute_registered_decision(
                        panel="bridge",
                        journal=decision_journal,
                        cell=cell,
                        bridge=bridges[stack_id],
                        current_latent=latent_cache[frame_id],
                        token=token,
                        acquisition=acquisition,
                        arm_id=arm_id,
                        execution_index=execution_index,
                        stack_id=stack_id,
                        transform=assignment.transform,
                        context_id=assignment.context_id,
                        checkpoint_binding_sha256=checkpoint_binding_sha256[stack_id],
                    )
                )
    expected_rows = int(load_config()["fixed_denominator"]["bridge_decision_rows"])
    if len(decisions) != expected_rows:
        raise ContractError("bridge decision denominator changed")
    return decisions


def run_formal_decisions(
    *,
    assignments: Sequence[Any],
    acquisitions: Sequence[Mapping[str, Any] | AcquisitionRecord],
    bridges: Mapping[str, FrozenJepaDecisionBridge],
    encode_png: Encoder,
    checkpoint_binding_sha256: Mapping[str, str],
    decision_journal: DecisionJournal | None = None,
) -> list[dict[str, Any]]:
    """Run all frozen JEPA rows after Reader workers have been released."""

    from .design import build_formal_schedule, registered_stacks
    from .population import evaluation_cell_transitions

    stack_ids = {stack.stack_id for stack in registered_stacks()}
    if set(bridges) != stack_ids or set(checkpoint_binding_sha256) != stack_ids:
        raise ContractError("formal run requires all six bound JEPA stacks")
    typed_acquisitions = [
        value if isinstance(value, AcquisitionRecord) else acquisition_from_dict(value)
        for value in acquisitions
    ]
    acquisition_by_key = {
        (value.root_id, value.mapping, value.reader_seed): value for value in typed_acquisitions
    }
    assignment_roots = {str(item.root_id) for item in assignments}
    expected_acquisition_keys = {
        (root, mapping, seed)
        for root in assignment_roots
        for mapping in ("same_color", "cross_color")
        for seed in range(3)
    }
    if (
        len(assignment_roots) != 64
        or set(acquisition_by_key) != expected_acquisition_keys
        or len(typed_acquisitions) != len(expected_acquisition_keys)
    ):
        raise ContractError("formal decision phase requires all shared acquisitions")

    assignment_by_root = {str(item.root_id): item for item in assignments}
    latent_cache: dict[str, torch.Tensor] = {}
    decisions: list[dict[str, Any]] = []
    for block in build_formal_schedule(assignments):
        acquisition = acquisition_by_key[(block.root_id, block.mapping, block.reader_seed)]
        all_transitions = evaluation_cell_transitions(assignment_by_root[block.root_id])
        cell = tuple(
            transition
            for transition in all_transitions
            if transition.record["mapping"] == block.mapping
        )
        if len(cell) != 5 or len({transition.current_png for transition in cell}) != 1:
            raise ContractError("formal mapping cell lacks one shared real current frame")
        frame_id = str(cell[0].record["current_frame_id"])
        if frame_id not in latent_cache:
            latent = encode_png(cell[0].current_png)
            if not isinstance(latent, torch.Tensor):
                latent = torch.as_tensor(latent)
            if tuple(latent.shape) == (49, 768):
                latent = latent.unsqueeze(0)
            if tuple(latent.shape) != (1, 49, 768) or not torch.isfinite(latent).all():
                raise ContractError("frozen encoder returned an invalid current latent")
            latent_cache[frame_id] = latent.detach()
        for execution_index, arm_id in enumerate(block.arm_order):
            token = token_for_arm(
                arm_id,
                mapping=block.mapping,
                post_events=history_for_record(acquisition),
                acquisition=acquisition,
            )
            decisions.append(
                _execute_registered_decision(
                    panel="formal",
                    journal=decision_journal,
                    cell=cell,
                    bridge=bridges[block.stack_id],
                    current_latent=latent_cache[frame_id],
                    token=token,
                    acquisition=acquisition,
                    arm_id=arm_id,
                    execution_index=execution_index,
                    stack_id=block.stack_id,
                    transform=block.transform,
                    context_id=block.context_id,
                    checkpoint_binding_sha256=checkpoint_binding_sha256[block.stack_id],
                )
            )
    if len(decisions) != int(load_config()["fixed_denominator"]["formal_decision_rows"]):
        raise ContractError("formal decision denominator changed")
    return decisions


def history_for_record(acquisition: AcquisitionRecord) -> tuple[Event, ...]:
    """Rehydrate only the factual ledger; no prediction fields are accepted."""

    return _events_from_model_dicts(acquisition.post_events)


def history_for_bridge_record(acquisition: BridgeAcquisitionRecord) -> tuple[Event, ...]:
    """Rehydrate the bridge factual ledger with the same narrow event schema."""

    return _events_from_model_dicts(acquisition.post_events)


def _events_from_model_dicts(values: Sequence[Mapping[str, Any]]) -> tuple[Event, ...]:
    """Construct only Reader-visible factual events from their strict fields."""

    from switchdoor_ab.contracts import DoorEffect

    expected = {
        "event_id",
        "action",
        "agent_on_switch",
        "observed_door_change",
        "status",
        "movement_changed",
    }
    result: list[Event] = []
    for value in values:
        if not isinstance(value, Mapping) or set(value) != expected:
            raise ContractError("factual event fields changed")
        try:
            result.append(
                Event(
                    event_id=str(value["event_id"]),
                    action=str(value["action"]),
                    agent_on_switch=value["agent_on_switch"],
                    observed_door_change=DoorEffect(value["observed_door_change"]),
                    status=str(value["status"]),
                    movement_changed=value["movement_changed"],
                )
            )
        except (ReaderContractError, KeyError, TypeError, ValueError) as exc:
            raise ContractError("factual event cannot be rehydrated") from exc
    return tuple(result)


__all__ = [
    "AcquisitionRecord",
    "BridgeAcquisitionRecord",
    "DecisionAcquisition",
    "DecisionRow",
    "Encoder",
    "acquire_bridge_verified_rule",
    "acquire_verified_rule",
    "acquisition_from_dict",
    "bridge_acquisition_from_dict",
    "history_for_bridge_record",
    "history_for_record",
    "run_bridge_acquisitions",
    "run_bridge_decisions",
    "run_formal_acquisitions",
    "run_formal_decisions",
    "run_formal_panel",
    "score_real_first_decision",
    "shared_receipt_identity",
    "token_for_arm",
]
