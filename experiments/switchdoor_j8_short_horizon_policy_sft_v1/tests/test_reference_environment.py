from __future__ import annotations

from pathlib import Path

import pytest

from j8_policy.common import ContractError, read_jsonl, sha256_file
from j8_policy.data import prepare_rollout_scenarios
from j8_policy.reference_environment import ReferenceSwitchDoorEnvironment


def _first_scenario(mini_data: Path, tmp_path: Path) -> dict[str, object]:
    path = tmp_path / "scenarios.jsonl"
    prepare_rollout_scenarios(mini_data, "preflight", path)
    return read_jsonl(path)[0]


def _registered_frame(mini_data: Path, frame_id: str) -> dict[str, object]:
    rows = read_jsonl(mini_data / "frames" / "preflight.jsonl")
    return next(row for row in rows if row["frame_id"] == frame_id)


def test_reset_renders_exact_registered_q0_without_private_leakage(
    mini_data: Path, tmp_path: Path
) -> None:
    scenario = _first_scenario(mini_data, tmp_path)
    registered = _registered_frame(mini_data, str(scenario["initial_query_frame_id"]))
    with ReferenceSwitchDoorEnvironment(tmp_path / "runtime") as environment:
        result = environment.reset(scenario)

    assert set(result) == {
        "task_id",
        "initial_query_image_path",
        "initial_query_png_sha256",
    }
    assert result["task_id"] == scenario["task_id"]
    assert result["initial_query_png_sha256"] == registered["png_sha256"]
    assert sha256_file(result["initial_query_image_path"]) == registered["png_sha256"]
    serialized = repr(result)
    for forbidden in ("rule_id", "world_spec", "task_spec", "gold", "latent"):
        assert forbidden not in serialized


def test_gold_plan_reaches_success_through_canonical_transitions(
    mini_data: Path, tmp_path: Path
) -> None:
    scenario = _first_scenario(mini_data, tmp_path)
    roots = read_jsonl(mini_data / "roots" / "preflight.jsonl")
    root = next(row for row in roots if row["root_id"] == scenario["root_id"])
    plan = root["roles"][scenario["role"]]["rules"][scenario["rule_id"]]["gold_plan"]

    environment = ReferenceSwitchDoorEnvironment(tmp_path / "runtime")
    environment.reset(scenario)
    transitions = [environment.step(action) for action in plan]

    assert transitions
    assert transitions[-1]["terminated"] is True
    assert transitions[-1]["success"] is True
    for transition in transitions:
        assert set(transition) == {
            "query_image_path",
            "query_png_sha256",
            "terminated",
            "success",
        }
        assert sha256_file(transition["query_image_path"]) == transition["query_png_sha256"]


def test_environment_rejects_unregistered_use(mini_data: Path, tmp_path: Path) -> None:
    environment = ReferenceSwitchDoorEnvironment(tmp_path / "runtime")
    with pytest.raises(ContractError, match="reset before step"):
        environment.step("INTERACT")

    scenario = _first_scenario(mini_data, tmp_path)
    scenario["gold_action"] = "INTERACT"
    with pytest.raises(ContractError, match="rollout scenario fields differ"):
        environment.reset(scenario)
