from __future__ import annotations

from typing import Any, Mapping

from .dsl import RULE_FIELDS


def _cell(value: Any) -> tuple[int, int] | None:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
    ):
        return None
    return int(value[0]), int(value[1])


def compatible_rules(record: Mapping[str, Any]) -> list[str]:
    """Return rules compatible with all non-null fields of one reading."""

    try:
        scene = record["scene"]
        trajectory = record["trajectory"]
        if len(trajectory) != 3:
            return []
        red_switch = _cell(scene["red_switch_cell"])
        blue_switch = _cell(scene["blue_switch_cell"])
        if red_switch is None or blue_switch is None or red_switch == blue_switch:
            return []
        agents = [
            _cell(row.get("agent_cell"))
            for row in trajectory
            if row.get("agent_cell") is not None
        ]
        if any(agent is None for agent in agents) or len(set(agents)) > 1:
            return []
        if agents:
            on_red = agents[0] == red_switch
            on_blue = agents[0] == blue_switch
            if on_red == on_blue:
                return []
            possible_switches = ["red" if on_red else "blue"]
        else:
            possible_switches = ["red", "blue"]
        observed: list[tuple[int | None, int | None]] = []
        for row in trajectory:
            doors = row["doors"]
            if (
                not isinstance(doors, Mapping)
                or doors.get("red") not in {"closed", "open", None}
                or doors.get("blue") not in {"closed", "open", None}
            ):
                return []
            observed.append(
                (
                    None if doors.get("red") is None else int(doors["red"] == "open"),
                    None if doors.get("blue") is None else int(doors["blue"] == "open"),
                )
            )
    except (KeyError, TypeError):
        return []

    result: list[str] = []
    for rule_id, (mapping, response) in RULE_FIELDS.items():
        rule_compatible = False
        for switch in possible_switches:
            target = (
                switch
                if mapping == "same_color"
                else ("blue" if switch == "red" else "red")
            )
            for initial_red in (0, 1):
                for initial_blue in (0, 1):
                    expected = [(initial_red, initial_blue)]
                    for _ in range(2):
                        red, blue = expected[-1]
                        current = red if target == "red" else blue
                        updated = 1 if response == "open_only" else 1 - current
                        expected.append(
                            (updated, blue) if target == "red" else (red, updated)
                        )
                    if all(
                        (seen_red is None or seen_red == expected_red)
                        and (seen_blue is None or seen_blue == expected_blue)
                        for (seen_red, seen_blue), (expected_red, expected_blue) in zip(
                            observed, expected, strict=True
                        )
                    ):
                        rule_compatible = True
                        break
                if rule_compatible:
                    break
            if rule_compatible:
                break
        if rule_compatible:
            result.append(rule_id)
    return result


def solve_bundle(evidence: Mapping[str, Any]) -> str | None:
    """Fractional compatibility vote used only as a fixed algorithmic reference."""

    records = evidence.get("observer_records")
    if not isinstance(records, list) or not records:
        return None
    votes = {rule: 0.0 for rule in RULE_FIELDS}
    for record in records:
        if not isinstance(record, Mapping):
            continue
        compatible = compatible_rules(record)
        if compatible:
            weight = 1.0 / len(compatible)
            for rule in compatible:
                votes[rule] += weight
    best = max(votes.values())
    winners = [rule for rule, score in votes.items() if score == best and best > 0]
    return winners[0] if len(winners) == 1 else None
