"""Deterministic negative-control construction.

The public model runner receives only the resulting frame/action request.  The
mapping from a recipient episode to a donor episode remains scorer-side so that
control construction cannot expose the target rule.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Iterable, Sequence

from .contracts import Action, Episode


def non_identity_action_corruption(
    actions: Sequence[Action],
    *,
    seed: int,
) -> tuple[Action, ...]:
    """Swap two unequal action tokens.

    This is deliberately called a corruption rather than a random permutation:
    repeated ``INTERACT`` tokens make many index permutations observationally
    identical.  Swapping two unequal tokens guarantees that at least two
    positions change while preserving the action multiset and sequence length.
    """

    frozen = tuple(actions)
    unequal_pairs = [
        (left, right)
        for left in range(len(frozen))
        for right in range(left + 1, len(frozen))
        if frozen[left] is not frozen[right]
    ]
    if not unequal_pairs:
        raise ValueError("cannot make a non-identity corruption of identical tokens")
    left, right = random.Random(seed).choice(unequal_pairs)
    corrupted = list(frozen)
    corrupted[left], corrupted[right] = corrupted[right], corrupted[left]
    changed = sum(before is not after for before, after in zip(frozen, corrupted))
    if changed < 2:
        raise AssertionError("action corruption did not change two token positions")
    return tuple(corrupted)


def build_group_derangement(
    group_ids: Sequence[str],
    *,
    seed: int,
) -> dict[str, str]:
    """Return a seeded bijection with no group mapped to itself."""

    ordered = list(group_ids)
    if len(ordered) < 2 or len(set(ordered)) != len(ordered):
        raise ValueError("a derangement needs at least two unique group IDs")
    shuffled = ordered.copy()
    random.Random(seed).shuffle(shuffled)
    for shift in range(1, len(shuffled)):
        donors = shuffled[shift:] + shuffled[:shift]
        mapping = dict(zip(shuffled, donors))
        if all(recipient != donor for recipient, donor in mapping.items()):
            return mapping
    raise AssertionError("failed to construct group derangement")


def build_cross_episode_donor_map(
    episodes: Sequence[Episode],
    *,
    seed: int,
) -> dict[str, str]:
    """Construct a one-to-one donor assignment for cross-episode controls.

    Donors have the same history template and action count, but come from a
    different scenario group and have a different rule.  Within each compatible
    bucket, scenario groups are deranged and rule IDs are rotated, so every
    episode is used exactly once as a donor.
    """

    by_bucket: dict[tuple[str, int], list[Episode]] = defaultdict(list)
    for episode in episodes:
        by_bucket[(episode.template_name, len(episode.actions))].append(episode)

    result: dict[str, str] = {}
    for bucket_index, (_, bucket) in enumerate(sorted(by_bucket.items())):
        by_group: dict[str, dict[str, Episode]] = defaultdict(dict)
        for episode in bucket:
            by_group[episode.scenario_group_id][episode.rule.config_id] = episode
        group_ids = sorted(by_group)
        if any(set(rules) != {"C0", "C1", "C2", "C3"} for rules in by_group.values()):
            raise ValueError("each donor bucket must contain complete four-rule groups")
        group_map = build_group_derangement(
            group_ids,
            seed=seed + bucket_index * 1_000_003,
        )
        rule_order = ("C0", "C1", "C2", "C3")
        for recipient_group in group_ids:
            donor_group = group_map[recipient_group]
            for rule_index, recipient_rule in enumerate(rule_order):
                donor_rule = rule_order[(rule_index + 1) % len(rule_order)]
                recipient = by_group[recipient_group][recipient_rule]
                donor = by_group[donor_group][donor_rule]
                result[recipient.episode_id] = donor.episode_id

    if set(result) != {episode.episode_id for episode in episodes}:
        raise AssertionError("cross-episode donor map is incomplete")
    if len(set(result.values())) != len(result):
        raise AssertionError("cross-episode donors must form a bijection")
    lookup = {episode.episode_id: episode for episode in episodes}
    for recipient_id, donor_id in result.items():
        recipient = lookup[recipient_id]
        donor = lookup[donor_id]
        if recipient.scenario_group_id == donor.scenario_group_id:
            raise AssertionError("cross-episode donor used the same scenario group")
        if recipient.rule == donor.rule:
            raise AssertionError("cross-episode donor used the same rule")
        if (
            recipient.template_name != donor.template_name
            or len(recipient.actions) != len(donor.actions)
        ):
            raise AssertionError("cross-episode donor changed template or length")
    return result


def build_final_control_records(
    episodes: Iterable[Episode],
    *,
    seed: int,
) -> tuple[dict[str, object], ...]:
    """Build scorer-side control instructions for the frozen final episodes."""

    frozen = tuple(episodes)
    if any(episode.split != "final" for episode in frozen):
        raise ValueError("formal controls may only be derived from final episodes")
    donor_map = build_cross_episode_donor_map(frozen, seed=seed)
    episode_by_id = {episode.episode_id: episode for episode in frozen}
    records: list[dict[str, object]] = []
    # Preserve the already-frozen recipient order from the public final
    # manifest.  Re-sorting here would silently discard data.seeds.run_order
    # and make controls execute in a different temporal order from Normal.
    for index, episode in enumerate(frozen):
        all_frames = list(range(len(episode.states)))
        corrupted = non_identity_action_corruption(
            episode.actions,
            seed=seed + index * 97,
        )
        records.extend(
            [
                {
                    "episode_id": episode.episode_id,
                    "condition": "normal_rgb",
                    "source_episode_id": episode.episode_id,
                    "frame_indices": all_frames,
                    "actions": [action.value for action in episode.actions],
                },
                {
                    "episode_id": episode.episode_id,
                    "condition": "oracle_symbolic",
                    "source_episode_id": episode.episode_id,
                    "frame_indices": [],
                    "actions": [action.value for action in episode.actions],
                },
                {
                    "episode_id": episode.episode_id,
                    "condition": "blank_image",
                    "source_episode_id": "__blank__",
                    "frame_indices": all_frames,
                    "actions": [action.value for action in episode.actions],
                },
                {
                    "episode_id": episode.episode_id,
                    "condition": "final_frame_only",
                    "source_episode_id": episode.episode_id,
                    "frame_indices": [len(episode.states) - 1],
                    "actions": [],
                },
                {
                    "episode_id": episode.episode_id,
                    "condition": "action_shuffle",
                    "source_episode_id": episode.episode_id,
                    "frame_indices": all_frames,
                    "actions": [action.value for action in corrupted],
                },
                {
                    "episode_id": episode.episode_id,
                    "condition": "cross_episode",
                    "source_episode_id": donor_map[episode.episode_id],
                    "frame_indices": all_frames,
                    "actions": [
                        action.value
                        for action in episode_by_id[
                            donor_map[episode.episode_id]
                        ].actions
                    ],
                },
            ]
        )
    return tuple(records)
