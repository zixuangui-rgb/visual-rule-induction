"""Generate Reader examples through real public RGB transitions."""

from __future__ import annotations

from collections.abc import Sequence

from switchdoor_three_level.model import Action, Color, SwitchMapping, WorldSpec

from .contracts import ContractError, Event, ReaderProposal, TypedRule
from .environment import SpecEpisodeEnv
from .experiment_a import factual_event
from .parser import PublicRGBParser
from .planning import choose_action, movement_plan
from .reader import ReaderExample
from .topology import CanonicalTopologyRoot, MaterializedTopologyRoot, materialize_root

REGISTERED_READER_VIEWS = {
    "pre_evidence_unknown",
    "noop_unknown",
    "same_color_informative",
    "cross_color_informative",
}


def _l1_probe_history(
    specs: tuple[WorldSpec, ...],
    mapping: SwitchMapping,
    *,
    parser: PublicRGBParser,
) -> tuple[Event, ...]:
    environment = SpecEpisodeEnv(specs)
    observation = environment.reset(mapping)
    current = parser.parse_initial(observation.rgb_frame)
    if current.layout.spec != specs[0]:
        raise ContractError("Reader data parser did not recover the materialized L1 spec")

    # Use the exact registered closed-loop policy, not a separately scripted
    # shortcut, so the finite prompt census and formal runner share one source.
    route = movement_plan(specs[0], current.state, specs[0].red_switch)
    if route is None:
        raise ContractError("Reader data root cannot reach the registered L1 red probe")
    events: list[Event] = []
    for index in range(1, len(route) + 2):
        action = choose_action(
            specs[0],
            current.state,
            TypedRule.UNKNOWN,
            events,
            required_first_switch=Color.RED,
        )
        result = environment.step(action)
        after = parser.parse(result.observation.rgb_frame, current.layout)
        events.append(
            factual_event(
                f"e{index:03d}",
                action,
                current,
                after,
                result.observation.status,
            )
        )
        current = after
        if events[-1].informative:
            break
    if len(events) != len(route) + 1:
        raise ContractError("Reader data probe diverged from the registered L1 policy")
    if any(event.informative for event in events[:-1]) or not events[-1].informative:
        raise ContractError("Reader data probe is not uniquely informative at the final event")
    return tuple(events)


def _l1_noop_history(
    specs: tuple[WorldSpec, ...],
    mapping: SwitchMapping,
    *,
    parser: PublicRGBParser,
) -> tuple[Event, ...]:
    environment = SpecEpisodeEnv(specs)
    observation = environment.reset(mapping)
    current = parser.parse_initial(observation.rgb_frame)
    result = environment.step(Action.INTERACT)
    after = parser.parse(result.observation.rgb_frame, current.layout)
    event = factual_event(
        "e001",
        Action.INTERACT,
        current,
        after,
        result.observation.status,
    )
    if event.informative or event.agent_on_switch is not None or event.movement_changed:
        raise ContractError("Reader no-op view is not a distinct-start factual no-op")
    return (event,)


def build_public_reader_examples(
    roots: Sequence[CanonicalTopologyRoot],
    split: str,
    *,
    d4_seed: int,
    parser: PublicRGBParser | None = None,
) -> list[ReaderExample]:
    """Build four registered views per root from live public pixels."""

    if not roots or any(root.split != split for root in roots):
        raise ContractError("Reader data roots must be non-empty and belong to one split")
    if len({root.root_id for root in roots}) != len(roots):
        raise ContractError("Reader data roots contain duplicates")
    public_parser = parser or PublicRGBParser.registered()
    examples: list[ReaderExample] = []
    for root in roots:
        materialized = materialize_root(root, d4_seed=d4_seed)
        examples.extend(
            build_public_reader_examples_for_materialized(
                materialized,
                parser=public_parser,
            )
        )
    return examples


def build_public_reader_examples_for_materialized(
    root: MaterializedTopologyRoot,
    *,
    parser: PublicRGBParser | None = None,
) -> list[ReaderExample]:
    """Build the four views for one already frozen D4 materialization."""

    if not isinstance(root, MaterializedTopologyRoot):
        raise ContractError("Reader data requires a materialized topology root")
    public_parser = parser or PublicRGBParser.registered()
    specs = tuple(level.spec for level in root.levels)
    same = _l1_probe_history(
        specs,
        SwitchMapping.SAME_COLOR,
        parser=public_parser,
    )
    cross = _l1_probe_history(
        specs,
        SwitchMapping.CROSS_COLOR,
        parser=public_parser,
    )
    same_noop = _l1_noop_history(
        specs,
        SwitchMapping.SAME_COLOR,
        parser=public_parser,
    )
    cross_noop = _l1_noop_history(
        specs,
        SwitchMapping.CROSS_COLOR,
        parser=public_parser,
    )
    if same_noop != cross_noop:
        raise ContractError("same/cross no-op Reader histories differ")
    if same[:-1] != cross[:-1]:
        raise ContractError("same/cross Reader histories differ before factual rule feedback")
    if same[-1].implied_rule() is not TypedRule.SAME_COLOR:
        raise ContractError("same-color Reader target is not grounded by its final event")
    if cross[-1].implied_rule() is not TypedRule.CROSS_COLOR:
        raise ContractError("cross-color Reader target is not grounded by its final event")
    return [
        ReaderExample(
            root.root_id,
            root.split,
            "pre_evidence_unknown",
            (),
            ReaderProposal(TypedRule.UNKNOWN, (), ()),
        ),
        ReaderExample(
            root.root_id,
            root.split,
            "noop_unknown",
            same_noop,
            ReaderProposal(TypedRule.UNKNOWN, (), ()),
        ),
        ReaderExample(
            root.root_id,
            root.split,
            "same_color_informative",
            same,
            ReaderProposal(TypedRule.SAME_COLOR, (same[-1].event_id,), ()),
        ),
        ReaderExample(
            root.root_id,
            root.split,
            "cross_color_informative",
            cross,
            ReaderProposal(TypedRule.CROSS_COLOR, (cross[-1].event_id,), ()),
        ),
    ]


def validate_reader_examples(
    examples: Sequence[ReaderExample],
    *,
    expected_root_ids: set[str],
    expected_split: str,
) -> None:
    """Fail closed on the exact root-grouped four-view Reader denominator."""

    if not examples or not expected_root_ids:
        raise ContractError("Reader examples and expected roots must be non-empty")
    expected = {
        (root_id, view_id) for root_id in expected_root_ids for view_id in REGISTERED_READER_VIEWS
    }
    observed = [(example.root_id, example.view_id) for example in examples]
    if len(observed) != len(set(observed)) or set(observed) != expected:
        raise ContractError(
            f"Reader example denominator mismatch: expected={len(expected)}, "
            f"rows={len(observed)}, unique={len(set(observed))}"
        )
    if any(example.split != expected_split for example in examples):
        raise ContractError("Reader examples cross the registered split boundary")

    by_root = {
        root_id: {example.view_id: example for example in examples if example.root_id == root_id}
        for root_id in expected_root_ids
    }
    for root_id, views in by_root.items():
        pre = views["pre_evidence_unknown"]
        noop = views["noop_unknown"]
        same = views["same_color_informative"]
        cross = views["cross_color_informative"]
        if pre.events or pre.target != ReaderProposal(TypedRule.UNKNOWN, (), ()):
            raise ContractError(f"{root_id} pre-evidence view is not exact UNKNOWN")
        if (
            not noop.events
            or any(event.informative for event in noop.events)
            or noop.target != ReaderProposal(TypedRule.UNKNOWN, (), ())
        ):
            raise ContractError(f"{root_id} no-op/prefix view is not exact UNKNOWN")
        if same.events[:-1] != cross.events[:-1]:
            raise ContractError(f"{root_id} same/cross histories differ before evidence")
        if (
            len(noop.events) != 1
            or noop.events[0].action != "INTERACT"
            or noop.events[0].agent_on_switch is not None
            or noop.events[0].movement_changed
        ):
            raise ContractError(f"{root_id} no-op Reader view is not the registered no-op")
        for example, mapping in (
            (same, TypedRule.SAME_COLOR),
            (cross, TypedRule.CROSS_COLOR),
        ):
            final = example.events[-1] if example.events else None
            expected_target = (
                None if final is None else ReaderProposal(mapping, (final.event_id,), ())
            )
            if (
                final is None
                or any(event.informative for event in example.events[:-1])
                or final.implied_rule() is not mapping
                or example.target != expected_target
            ):
                raise ContractError(f"{root_id} informative Reader view is not fact-grounded")
