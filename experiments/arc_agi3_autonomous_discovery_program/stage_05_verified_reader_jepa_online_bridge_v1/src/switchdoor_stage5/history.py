"""Registered real-observation histories for the Stage 5 Reader assay.

The event ledger is built by executing :class:`SpecEpisodeEnv`, parsing every
rendered RGB frame, and calling the already-frozen ``factual_event`` extractor.
No symbolic successor is converted directly into a Reader-visible event.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache

from switchdoor_ab.config import load_config as load_reader_config
from switchdoor_ab.contracts import Event
from switchdoor_ab.environment import SpecEpisodeEnv
from switchdoor_ab.experiment_a import factual_event
from switchdoor_ab.parser import PublicRGBParser
from switchdoor_ab.reader import ReaderExample, reader_prompt
from switchdoor_ab.reader_data import build_public_reader_examples
from switchdoor_ab.topology import registry as reader_registry
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.model import Action, SwitchMapping, WorldSpec

from .config import load_config
from .contracts import ContractError


@dataclass(frozen=True, slots=True)
class HistoryTemplate:
    template_id: str
    distractor_actions: tuple[Action, ...]

    @property
    def prefix_actions(self) -> tuple[Action, ...]:
        """All real actions before the uniquely informative probe."""

        route = tuple(
            Action(value) for value in load_config()["history"]["shared_route_to_red_switch"]
        )
        return self.distractor_actions + route


@dataclass(frozen=True, slots=True)
class DiagnosticHistory:
    template_id: str
    mapping: SwitchMapping
    pre_events: tuple[Event, ...]
    post_events: tuple[Event, ...]
    pre_rgb_sha256: tuple[str, ...]
    post_rgb_sha256: tuple[str, ...]
    actions: tuple[Action, ...]


def _registered_templates() -> tuple[tuple[HistoryTemplate, ...], HistoryTemplate]:
    history = load_config()["history"]
    raw_templates = history.get("templates")
    raw_bridge = history.get("bridge_template")
    if not isinstance(raw_templates, list) or not isinstance(raw_bridge, dict):
        raise ContractError("history template registry must live in experiment.json")

    def parse(value: object) -> HistoryTemplate:
        if not isinstance(value, dict) or set(value) != {"template_id", "distractor_actions"}:
            raise ContractError("history template fields changed")
        template_id = value["template_id"]
        actions = value["distractor_actions"]
        if not isinstance(template_id, str) or not template_id or not isinstance(actions, list):
            raise ContractError("history template is malformed")
        try:
            return HistoryTemplate(template_id, tuple(Action(action) for action in actions))
        except (TypeError, ValueError) as error:
            raise ContractError("history template contains an invalid action") from error

    delayed = tuple(parse(value) for value in raw_templates)
    bridge = parse(raw_bridge)
    if (
        len(delayed) != 16
        or [item.template_id for item in delayed] != [f"delayed_{index:02d}" for index in range(16)]
        or len({item.distractor_actions for item in delayed}) != 16
        or bridge != HistoryTemplate("bridge_shortest", ())
    ):
        raise ContractError("history template identities or denominator changed")
    return delayed, bridge


# The sole machine fact source owns the action registry; this module only
# materializes those actions through real RGB transitions.
DELAYED_TEMPLATES, BRIDGE_TEMPLATE = _registered_templates()


def _diagnostic_rows() -> tuple[str, ...]:
    value = tuple(str(row) for row in load_config()["history"]["diagnostic_rows"])
    if value != (
        "#######",
        "#A.r.G#",
        "#.....#",
        "#.....#",
        "#b....#",
        "#B...R#",
        "#######",
    ):
        raise ContractError("the frozen diagnostic layout changed")
    return value


@lru_cache(maxsize=1)
def diagnostic_specs() -> tuple[WorldSpec, WorldSpec, WorldSpec]:
    """Return the three-spec wrapper required by the real episode interface."""

    environment_levels = load_environment_config()["levels"]
    if len(environment_levels) != 3:
        raise ContractError("the source environment no longer has three levels")
    specs = (
        WorldSpec.from_grid(list(_diagnostic_rows())),
        WorldSpec.from_grid(list(environment_levels[1]["template"])),
        WorldSpec.from_grid(list(environment_levels[2]["template"])),
    )
    if tuple(spec.grid_size for spec in specs) != (7, 7, 11):
        raise ContractError("diagnostic SpecEpisodeEnv sizes changed")
    return specs


def _rgb_sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def build_diagnostic_history(
    template: HistoryTemplate | str,
    mapping: SwitchMapping | str,
    *,
    parser: PublicRGBParser | None = None,
) -> DiagnosticHistory:
    """Execute one fixed prefix and its final red-switch interaction."""

    selected = template_by_id(template) if isinstance(template, str) else template
    try:
        typed_mapping = SwitchMapping(mapping)
    except (TypeError, ValueError) as error:
        raise ContractError("mapping is not same_color or cross_color") from error
    public_parser = parser or PublicRGBParser.registered()
    environment = SpecEpisodeEnv(diagnostic_specs())
    observation = environment.reset(typed_mapping)
    current = public_parser.parse_initial(observation.rgb_frame)
    if current.layout.spec != diagnostic_specs()[0]:
        raise ContractError("RGB parser did not recover the diagnostic WorldSpec")

    events: list[Event] = []
    rgb_sha256 = [_rgb_sha256(observation.rgb_frame)]
    actions = selected.prefix_actions + (Action.INTERACT,)
    for index, action in enumerate(actions, start=1):
        result = environment.step(action)
        after = public_parser.parse(result.observation.rgb_frame, current.layout)
        events.append(
            factual_event(
                f"e{index:03d}",
                action,
                current,
                after,
                result.observation.status,
            )
        )
        rgb_sha256.append(_rgb_sha256(result.observation.rgb_frame))
        current = after
        if result.level_done or result.episode_done:
            raise ContractError("diagnostic acquisition terminated before its endpoint")

    pre_events = tuple(events[:-1])
    post_events = tuple(events)
    pre_rgb = tuple(rgb_sha256[:-1])
    post_rgb = tuple(rgb_sha256)
    distractors = pre_events[: len(selected.distractor_actions)]
    if (
        any(event.informative for event in pre_events)
        or len([event for event in post_events if event.informative]) != 1
        or not post_events[-1].informative
        or post_events[-1].agent_on_switch != "red"
        or post_events[-1].action != Action.INTERACT.value
        or current.state.agent != diagnostic_specs()[0].red_switch
    ):
        raise ContractError("diagnostic history is not uniquely informative at the final probe")
    if selected is not BRIDGE_TEMPLATE and (
        not any(event.movement_changed for event in distractors)
        or not any(not event.movement_changed for event in distractors)
    ):
        raise ContractError("a delayed template lacks a real movement/no-op distractor")
    return DiagnosticHistory(
        template_id=selected.template_id,
        mapping=typed_mapping,
        pre_events=pre_events,
        post_events=post_events,
        pre_rgb_sha256=pre_rgb,
        post_rgb_sha256=post_rgb,
        actions=actions,
    )


def build_history_twins(
    template: HistoryTemplate | str,
) -> tuple[DiagnosticHistory, DiagnosticHistory]:
    same = build_diagnostic_history(template, SwitchMapping.SAME_COLOR)
    cross = build_diagnostic_history(template, SwitchMapping.CROSS_COLOR)
    if (
        same.pre_events != cross.pre_events
        or same.pre_rgb_sha256 != cross.pre_rgb_sha256
        or same.actions != cross.actions
        or same.post_events[-1].implied_rule().value != "SAME_COLOR"
        or cross.post_events[-1].implied_rule().value != "CROSS_COLOR"
    ):
        raise ContractError("same/cross histories differ before real feedback or imply wrong rules")
    return same, cross


def template_by_id(template_id: str) -> HistoryTemplate:
    for template in (*DELAYED_TEMPLATES, BRIDGE_TEMPLATE):
        if template.template_id == template_id:
            return template
    raise ContractError(f"unknown history template: {template_id!r}")


def semantic_signature(events: Sequence[Event]) -> str:
    """Hash exactly Reader-visible semantics except arbitrary event ID spelling."""

    payload = [
        {key: value for key, value in event.to_model_dict().items() if key != "event_id"}
        for event in events
    ]
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def reader_prompt_sha256(events: Sequence[Event]) -> str:
    """Exact prompt identity retained in server-internal acquisition receipts."""

    return hashlib.sha256(reader_prompt(events).encode("utf-8")).hexdigest()


def signatures_from_reader_examples(examples: Sequence[ReaderExample]) -> frozenset[str]:
    return frozenset(semantic_signature(example.events) for example in examples)


@lru_cache(maxsize=1)
def experiment_a_registered_semantic_signatures() -> frozenset[str]:
    """Recover the frozen Experiment A semantic catalogue through public APIs.

    Experiment A preregisters exactly ten train/development/confirmation-overlap
    prompt signatures.  We stop once those ten normalized semantics have been
    observed; the upstream exhaustive census is the authority that no later
    root introduces an eleventh signature.
    """

    reader_config = load_reader_config()
    census = reader_config["protocols"]["A"]["reader_prompt_signature_census"]
    expected = int(census["unique_prompt_signatures_per_split"])
    if expected != 10 or any(
        int(census[key]) != expected
        for key in (
            "train_development_overlap",
            "train_confirmation_overlap",
            "development_confirmation_overlap",
        )
    ):
        raise ContractError("Experiment A registered prompt census changed")
    d4_seed = int(
        reader_config["shared_scientific_contract"]["randomization"]["split_assignment_seed"]
    )
    signatures: set[str] = set()
    for root in reader_registry("train"):
        examples = build_public_reader_examples(
            (root,),
            "train",
            d4_seed=d4_seed,
        )
        signatures.update(signatures_from_reader_examples(examples))
        if len(signatures) == expected:
            break
        if len(signatures) > expected:
            raise ContractError("normalized Experiment A semantics exceed its frozen census")
    if len(signatures) != expected:
        raise ContractError("could not reconstruct the Experiment A semantic catalogue")
    return frozenset(signatures)


def audit_history_templates() -> dict[str, object]:
    expected = int(load_config()["history"]["delayed_template_count"])
    if len(DELAYED_TEMPLATES) != expected:
        raise ContractError("delayed history-template denominator changed")
    delayed_signatures: set[str] = set()
    histories = 0
    for template in DELAYED_TEMPLATES:
        same, cross = build_history_twins(template)
        delayed_signatures.add(semantic_signature(same.pre_events))
        delayed_signatures.add(semantic_signature(same.post_events))
        delayed_signatures.add(semantic_signature(cross.post_events))
        histories += 2
    if len(delayed_signatures) != expected * 3:
        raise ContractError("delayed pre/post semantic signatures are not all unique")
    legacy = experiment_a_registered_semantic_signatures()
    overlap = delayed_signatures & legacy
    if overlap:
        raise ContractError("delayed semantics overlap the registered Experiment A catalogue")
    bridge_same, bridge_cross = build_history_twins(BRIDGE_TEMPLATE)
    bridge_signatures = {
        semantic_signature(bridge_same.post_events),
        semantic_signature(bridge_cross.post_events),
    }
    return {
        "status": "STAGE5_HISTORY_TEMPLATES_VALID",
        "delayed_templates": expected,
        "materialized_mapping_histories": histories,
        "unique_delayed_pre_post_semantic_signatures": len(delayed_signatures),
        "experiment_a_registered_semantic_signatures": len(legacy),
        "delayed_experiment_a_overlap": 0,
        "bridge_experiment_a_overlap": len(bridge_signatures & legacy),
        "events_derived_from_real_rgb": True,
        "event_id_ignored_only_in_semantic_signature": True,
    }


def _renamed_event_signature(events: Sequence[Event]) -> str:
    """Test helper proving that only ID spelling is normalized."""

    renamed = tuple(
        replace(event, event_id=f"renamed_{index:03d}")
        for index, event in enumerate(events, start=1)
    )
    return semantic_signature(renamed)


__all__ = [
    "BRIDGE_TEMPLATE",
    "DELAYED_TEMPLATES",
    "DiagnosticHistory",
    "HistoryTemplate",
    "audit_history_templates",
    "build_diagnostic_history",
    "build_history_twins",
    "diagnostic_specs",
    "experiment_a_registered_semantic_signatures",
    "reader_prompt_sha256",
    "semantic_signature",
    "signatures_from_reader_examples",
    "template_by_id",
]
