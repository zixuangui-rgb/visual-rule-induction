from __future__ import annotations

from dataclasses import dataclass
from statistics import fmean

from .agent import OracleRun, run_full_rule_oracle, run_state_only_oracle
from .belief import choose_informative_plan
from .configuration import ExperimentConfig
from .model import RULE_BY_ID, HiddenRuleEnvironment, initial_state
from .planner import shortest_plan
from .scenarios import make_scenarios


@dataclass(frozen=True)
class EpisodeResult:
    scenario_id: str
    actual_rule_id: str
    optimal_actions: int
    full_rule_oracle: OracleRun
    state_only_oracle: OracleRun

    @property
    def identified_correctly(self) -> bool:
        return self.state_only_oracle.inferred_rule_id == self.actual_rule_id

    @property
    def action_overhead(self) -> int:
        return self.state_only_oracle.total_actions - self.optimal_actions

    def to_dict(self, include_traces: bool = False) -> dict[str, object]:
        return {
            "scenario_id": self.scenario_id,
            "actual_rule_id": self.actual_rule_id,
            "optimal_actions": self.optimal_actions,
            "identified_correctly": self.identified_correctly,
            "state_only_action_overhead": self.action_overhead,
            "full_rule_oracle": self.full_rule_oracle.to_dict(include_traces),
            "state_only_oracle": self.state_only_oracle.to_dict(include_traces),
        }


def validate_scientific_contract(
    config: ExperimentConfig,
) -> dict[str, object]:
    scenarios = make_scenarios()
    solvable_pairs = 0
    for scenario_id in config.scenario_ids:
        scenario = scenarios[scenario_id]
        start = initial_state(scenario.spec)
        for rule_id in config.rule_ids:
            rule = RULE_BY_ID[rule_id]
            plan = shortest_plan(scenario.spec, start, rule)
            if plan is None:
                raise RuntimeError(
                    f"unsolvable scenario/rule pair: {scenario_id}/{rule_id}"
                )
            solvable_pairs += 1

        choice = choose_informative_plan(
            scenario.spec,
            start,
            tuple(RULE_BY_ID[rule_id] for rule_id in config.rule_ids),
            config.experiment_search_horizon,
        )
        if choice.worst_case_remaining != 1:
            raise RuntimeError(
                f"initial state does not allow full identification within "
                f"horizon: {scenario_id}"
            )

    return {
        "protocol_id": config.protocol_id,
        "valid": True,
        "scenario_count": len(config.scenario_ids),
        "rule_count": len(config.rule_ids),
        "solvable_scenario_rule_pairs": solvable_pairs,
        "initial_identifiability_verified": True,
    }


def run_suite(config: ExperimentConfig) -> tuple[EpisodeResult, ...]:
    validate_scientific_contract(config)
    scenarios = make_scenarios()
    episodes: list[EpisodeResult] = []

    for scenario_id in config.scenario_ids:
        spec = scenarios[scenario_id].spec
        for rule_id in config.rule_ids:
            rule = RULE_BY_ID[rule_id]
            optimal_plan = shortest_plan(spec, initial_state(spec), rule)
            if optimal_plan is None:
                raise RuntimeError(
                    f"unexpected unsolvable pair: {scenario_id}/{rule_id}"
                )

            full_run = run_full_rule_oracle(
                HiddenRuleEnvironment(spec, rule),
                known_rule=rule,
                max_actions=config.max_actions_per_episode,
            )
            if not full_run.success or full_run.total_actions != len(optimal_plan):
                raise RuntimeError(
                    "full-rule Oracle did not reproduce the BFS optimum for "
                    f"{scenario_id}/{rule_id}"
                )

            state_run = run_state_only_oracle(
                HiddenRuleEnvironment(spec, rule),
                search_horizon=config.experiment_search_horizon,
                max_actions=config.max_actions_per_episode,
            )
            episodes.append(
                EpisodeResult(
                    scenario_id=scenario_id,
                    actual_rule_id=rule_id,
                    optimal_actions=len(optimal_plan),
                    full_rule_oracle=full_run,
                    state_only_oracle=state_run,
                )
            )

    return tuple(episodes)


def make_report(
    config: ExperimentConfig,
    episodes: tuple[EpisodeResult, ...],
    include_traces: bool = False,
) -> dict[str, object]:
    if not episodes:
        raise ValueError("cannot report an empty evaluation")

    full_successes = sum(episode.full_rule_oracle.success for episode in episodes)
    state_successes = sum(
        episode.state_only_oracle.success for episode in episodes
    )
    identification_successes = sum(
        episode.identified_correctly for episode in episodes
    )
    return {
        "protocol_id": config.protocol_id,
        "episode_count": len(episodes),
        "conditions": {
            "full_rule_oracle": {
                "successes": full_successes,
                "success_rate": full_successes / len(episodes),
                "mean_total_actions": fmean(
                    episode.full_rule_oracle.total_actions
                    for episode in episodes
                ),
            },
            "state_only_oracle": {
                "successes": state_successes,
                "success_rate": state_successes / len(episodes),
                "correct_rule_identifications": identification_successes,
                "rule_identification_rate": identification_successes
                / len(episodes),
                "mean_identification_actions": fmean(
                    episode.state_only_oracle.identification_actions
                    for episode in episodes
                ),
                "mean_total_actions": fmean(
                    episode.state_only_oracle.total_actions
                    for episode in episodes
                ),
                "mean_action_overhead_vs_full_rule_optimum": fmean(
                    episode.action_overhead for episode in episodes
                ),
                "max_action_overhead_vs_full_rule_optimum": max(
                    episode.action_overhead for episode in episodes
                ),
            },
        },
        "episodes": [
            episode.to_dict(include_traces=include_traces)
            for episode in episodes
        ],
        "interpretation_boundary": (
            "This diagnostic validates symbolic rule identification and planning "
            "only; it does not evaluate visual perception, LLMs, JEPA, training, "
            "or ARC-AGI-3 performance."
        ),
    }

