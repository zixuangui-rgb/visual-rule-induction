from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch

from .bindings import stage1a_modules
from .config import (
    PROTOCOL_ID,
    ContractError,
    file_sha256,
    model_seeds,
    probability_pair,
    replay_arms,
    stable_domain_seed,
    scientific_config_sha256,
    scientific_implementation_sha256,
)
from .features import MODEL_VISIBLE_EVENT_FIELDS, ReaderLogitStore
from .models import (
    calibrated_probabilities,
    file_sha256 as model_file_sha256,
    load_v33_checkpoint_grid,
)
from .train import load_reader_checkpoint, verify_freeze_receipt


@dataclass(frozen=True, slots=True)
class ReaderPrediction:
    belief: tuple[float, float]
    per_seed: Mapping[int, tuple[float, float]]
    family: str
    intervention: str = "none"

    def __post_init__(self) -> None:
        probability_pair(self.belief, name="ensemble belief")
        if not self.per_seed:
            raise ContractError("reader prediction must retain per-seed probabilities")
        for seed, belief in self.per_seed.items():
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ContractError("reader seed must be an integer")
            probability_pair(belief, name=f"seed {seed} belief")


class ReaderProvider(Protocol):
    def predict(
        self,
        history: Mapping[str, Any],
        *,
        prefix: str,
        family: str,
        evidence_mask: Sequence[bool] | None = None,
        event_order: Sequence[int] | None = None,
    ) -> ReaderPrediction: ...

    def last_win(self, history: Mapping[str, Any]) -> ReaderPrediction: ...


class FrozenReaderProvider:
    """Read-only five-seed reader bound to the global freeze receipt.

    The provider accepts only the registered event whitelist.  It never sees a
    target, root identity, prior, layout, exact belief, audit event, or branch
    successor.  All artifact identity checks happen once at construction.
    """

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        logit_db: str | Path,
        freeze_receipt: str | Path,
        v33_dir: str | Path,
        device: str | torch.device = "cpu",
        formal: bool = True,
    ) -> None:
        self.config = config
        self.device = torch.device(device)
        self.seeds = model_seeds(config)
        self.freeze = verify_freeze_receipt(
            config,
            freeze_receipt,
            require_current_implementation=formal,
        )
        if formal and self.freeze.get("scientific_implementation_sha256") != (
            scientific_implementation_sha256()
        ):
            raise ContractError("reader freeze binds another scientific implementation")
        self.store = ReaderLogitStore(logit_db, read_only=True)
        cache_metadata: Mapping[str, Any] = self.store.metadata()
        if formal:
            cache_metadata = self.store.require_formal(
                split="confirmation",
                seeds=self.seeds,
                config_sha256=scientific_config_sha256(config),
            )
        self.v33 = load_v33_checkpoint_grid(v33_dir, config=config, device=self.device)
        if tuple(self.v33) != self.seeds:
            raise ContractError("V3.3 grid differs from the registered seed order")
        self.models: dict[str, dict[int, torch.nn.Module]] = {
            "adapted": {},
            "scratch": {},
            "zero_shot": {},
        }
        implementation = str(self.freeze["scientific_implementation_sha256"])
        frozen_upstream = self.freeze.get("upstream_v33_grid")
        frozen_readers = self.freeze.get("reader_checkpoint_grid")
        frozen_calibration = self.freeze.get("calibration_receipts")
        if not all(
            isinstance(value, Mapping)
            for value in (frozen_upstream, frozen_readers, frozen_calibration)
        ):
            raise ContractError("reader freeze receipt is missing its artifact grids")
        cached_upstream = cache_metadata.get("upstream_v33_grid")
        if formal and not isinstance(cached_upstream, Mapping):
            raise ContractError("reader-logit cache lacks its V3.3 checkpoint grid")
        if formal:
            comparable_keys = {
                "file_sha256",
                "t7_state_sha256",
                "history_state_sha256",
            }
            expected_cache_grid = {
                str(seed): {
                    key: value
                    for key, value in entry.items()
                    if key in comparable_keys
                }
                for seed, entry in frozen_upstream.items()  # type: ignore[union-attr]
                if isinstance(entry, Mapping)
            }
            observed_cache_grid = {
                str(seed): {
                    key: value
                    for key, value in entry.items()
                    if key in comparable_keys
                }
                for seed, entry in cached_upstream.items()  # type: ignore[union-attr]
                if isinstance(entry, Mapping)
            }
            if observed_cache_grid != expected_cache_grid:
                raise ContractError("reader-logit cache binds another V3.3 grid")
            encoder = cache_metadata.get("encoder_identity")
            registered_encoder = config["upstream"]["encoder"]
            if not isinstance(encoder, Mapping) or any(
                encoder.get(key) != value
                for key, value in {
                    "source_root_commit": registered_encoder["source_commit"],
                    "checkpoint_sha256": registered_encoder["checkpoint_sha256"],
                    "checkpoint_key": registered_encoder["checkpoint_key"],
                    "preprocess": registered_encoder["preprocess"],
                    "native_output_shape": registered_encoder["native_output_shape"],
                    "pooled_output_shape": registered_encoder["pooled_output_shape"],
                    "source_kind": "real_vjepa",
                    "mock": False,
                }.items()
            ):
                raise ContractError("reader-logit cache binds another encoder")
        self.temperatures: dict[str, dict[int, float]] = {
            "adapted": {},
            "scratch": {},
            "zero_shot": {},
        }
        for seed in self.seeds:
            bundle = self.v33[seed]
            upstream = frozen_upstream.get(str(seed))  # type: ignore[union-attr]
            if not isinstance(upstream, Mapping) or any(
                upstream.get(key) != expected
                for key, expected in {
                    "file_sha256": bundle.checkpoint_sha256,
                    "t7_state_sha256": bundle.t7_state_sha256,
                    "history_state_sha256": bundle.history_state_sha256,
                }.items()
            ):
                raise ContractError("freeze receipt binds another V3.3 checkpoint grid")
            self.models["zero_shot"][seed] = bundle.history_belief_head
            for family in ("adapted", "scratch"):
                family_grid = frozen_readers.get(family)  # type: ignore[union-attr]
                entry = family_grid.get(str(seed)) if isinstance(family_grid, Mapping) else None
                if not isinstance(entry, Mapping):
                    raise ContractError("freeze receipt lacks a reader checkpoint")
                checkpoint_path = Path(str(entry.get("path", "")))
                if (
                    not checkpoint_path.is_file()
                    or model_file_sha256(checkpoint_path) != entry.get("file_sha256")
                ):
                    raise ContractError("frozen reader checkpoint file identity changed")
                model, checkpoint = load_reader_checkpoint(
                    checkpoint_path,
                    config=config,
                    family=family,
                    seed=seed,
                    device=self.device,
                    expected_implementation_sha256=implementation,
                )
                if checkpoint.get("model_state_sha256") != entry.get("model_state_sha256"):
                    raise ContractError("frozen reader checkpoint state identity changed")
                self.models[family][seed] = model
            for family in self.temperatures:
                family_grid = frozen_calibration.get(family)  # type: ignore[union-attr]
                entry = family_grid.get(str(seed)) if isinstance(family_grid, Mapping) else None
                if not isinstance(entry, Mapping):
                    raise ContractError("freeze receipt lacks a calibration entry")
                temperature = float(entry.get("selected_temperature", float("nan")))
                if not math.isfinite(temperature) or temperature <= 0:
                    raise ContractError("frozen calibration temperature is invalid")
                self.temperatures[family][seed] = temperature

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> FrozenReaderProvider:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    @staticmethod
    def _events(
        history: Mapping[str, Any],
        *,
        prefix: str,
        event_order: Sequence[int] | None,
    ) -> list[dict[str, Any]]:
        prefixes = history.get("prefixes")
        selected = prefixes.get(prefix) if isinstance(prefixes, Mapping) else None
        raw = selected.get("events") if isinstance(selected, Mapping) else None
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or not raw:
            raise ContractError("reader prefix is missing")
        events = [dict(event) for event in raw if isinstance(event, Mapping)]
        if len(events) != len(raw) or any(
            set(event) != MODEL_VISIBLE_EVENT_FIELDS for event in events
        ):
            raise ContractError("reader prefix exposes a forbidden or missing field")
        if event_order is not None:
            order = [int(index) for index in event_order]
            if sorted(order) != list(range(len(events))):
                raise ContractError("history intervention is not a permutation")
            events = [events[index] for index in order]
        # event_order is a positional channel, not an immutable sample ID.  A
        # history-shuffle intervention reindexes it after permuting full events.
        return [{**event, "event_order": index} for index, event in enumerate(events)]

    def predict(
        self,
        history: Mapping[str, Any],
        *,
        prefix: str,
        family: str,
        evidence_mask: Sequence[bool] | None = None,
        event_order: Sequence[int] | None = None,
    ) -> ReaderPrediction:
        if family not in self.models:
            raise ContractError(f"unregistered reader family: {family}")
        events = self._events(history, prefix=prefix, event_order=event_order)
        if evidence_mask is not None and len(evidence_mask) != len(events):
            raise ContractError("reader evidence mask length differs from its prefix")
        actions = torch.tensor(
            [[int(event["action_index"]) for event in events]],
            dtype=torch.long,
            device=self.device,
        )
        statuses = torch.tensor(
            [[int(event["status_index"]) for event in events]],
            dtype=torch.long,
            device=self.device,
        )
        lengths = torch.tensor([len(events)], dtype=torch.long, device=self.device)
        mask = None
        if evidence_mask is not None:
            mask = torch.tensor([list(evidence_mask)], dtype=torch.bool, device=self.device)
        per_seed: dict[int, tuple[float, float]] = {}
        for seed in self.seeds:
            reader_logits = self.store.sequence(events, seed).unsqueeze(0).to(self.device)
            model = self.models[family][seed]
            with torch.inference_mode():
                logits = model(
                    reader_logits,
                    actions,
                    statuses,
                    lengths,
                    evidence_mask=mask,
                )
                pair = calibrated_probabilities(
                    logits,
                    self.temperatures[family][seed],
                )[0].detach().cpu().tolist()
            per_seed[seed] = probability_pair(pair, name=f"{family} seed {seed} belief")
        return ReaderPrediction(
            belief=_mean_beliefs(per_seed.values()),
            per_seed=per_seed,
            family=family,
            intervention=(
                "history_shuffle"
                if event_order is not None
                else "direction_mask"
                if evidence_mask is not None
                else "none"
            ),
        )

    def last_win(self, history: Mapping[str, Any]) -> ReaderPrediction:
        events = self._events(
            history,
            prefix="p3_l2_start_full",
            event_order=None,
        )
        event = events[-1]
        if int(event["status_index"]) != 1:
            raise ContractError("last-factual-WIN control does not end at WIN")
        per_seed: dict[int, tuple[float, float]] = {}
        for seed in self.seeds:
            logits = torch.tensor(self.store.get(str(event["frame_id"]), seed)).unsqueeze(0)
            pair = calibrated_probabilities(logits, 1.0)[0].tolist()
            per_seed[seed] = probability_pair(pair, name=f"T7 seed {seed} belief")
        return ReaderPrediction(
            belief=_mean_beliefs(per_seed.values()),
            per_seed=per_seed,
            family="frozen_t7",
        )


def _row_id(parts: Sequence[object]) -> str:
    encoded = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:32]


def _state_signature(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _state_signature(item) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_state_signature(item) for item in value]
    return value


def _trace_signature(trace: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    keys = (
        "action",
        "chosen_intent",
        "state_before",
        "state_after",
        "event_kind",
        "reached_goal",
        "status",
        "belief_before",
        "belief_after",
        "candidate_evaluations",
        "selected_by",
    )
    return [{key: _state_signature(step.get(key)) for key in keys} for step in trace]


def run_l2_branch(
    config: Mapping[str, Any],
    history: Mapping[str, Any],
    belief: Sequence[float],
    *,
    reader_was_called: bool = False,
) -> dict[str, Any]:
    """Run one isolated L2 branch with the unchanged Stage 1A downstream loop."""

    modules = stage1a_modules()
    env, policies = modules.env, modules.policies
    posterior = probability_pair(belief, name="L2 initial belief")
    snapshot = history["l2_snapshot"]
    layout = env.layout_from_dict(snapshot["layout"])
    state = env.state_from_dict(snapshot["public_state"])
    initial_state_value = env.state_to_dict(state)
    target = env.TargetColor(str(history["target"]))
    cap = int(snapshot["action_cap"])
    if cap <= 0:
        raise ContractError("L2 action cap must be positive")
    visited = {policies.public_state_key(state)}
    committed_intent = None
    trace: list[dict[str, Any]] = []
    first_intent: str | None = None
    initial_belief = posterior
    for step_index in range(cap):
        context = policies.PolicyContext(
            root_id=str(history["root_id"]),
            panel=str(history["panel"]),
            level_index=2,
            layout=layout,
            state=state,
            belief=posterior,
            visited_public_states=frozenset(visited),
            step_index=step_index,
            repetition=0,
            random_seed=int(config["design"]["randomization"]["history_shuffle_seed"]),
            scripted_order=None,
            committed_intent=committed_intent,
        )
        decision = policies.decide("active_goal_main", context)
        if first_intent is None:
            first_intent = decision.intent.value
        before_state, before_belief = state, posterior
        successor = env.step(layout, state, decision.action, target)
        status = env.status_for_state(successor)
        reached = env.reached_goal(layout, state, successor)
        kind = env.transition_kind(layout, state, decision.action, successor, target)
        committed_intent = None if reached is not None else decision.intent
        # This is the unchanged Stage 1A real-event updater. The reader is not
        # called again and the new event is never appended to its prefix.
        posterior = env.update_public_posterior(posterior, reached=reached, status=status)
        state = successor
        visited.add(policies.public_state_key(state))
        trace.append(
            {
                "step_index": step_index,
                "real": True,
                "reader_called": False,
                "reader_history_writeback": False,
                "chosen_intent": decision.intent.value,
                "action": decision.action.name,
                "candidate_evaluations": decision.candidate_evaluations,
                "selected_by": decision.selected_by,
                "state_before": env.state_to_dict(before_state),
                "state_after": env.state_to_dict(successor),
                "event_kind": kind,
                "reached_goal": None if reached is None else reached.value,
                "status": status,
                "belief_before": list(before_belief),
                "belief_after": list(posterior),
            }
        )
        if successor.terminated:
            break
    success = bool(state.terminated)
    actions = len(trace)
    capped_cost = actions if success else cap
    return {
        "l2_success": success,
        "l2_actions": actions,
        "l2_capped_cost": capped_cost,
        "shared_l2_action_cap": cap,
        "l2_efficiency": 1.0 - capped_cost / cap,
        "first_intent": first_intent,
        "initial_belief": list(initial_belief),
        "final_belief": list(posterior),
        "initial_public_state": initial_state_value,
        "failure_code": None if success else "ACTION_CAP_EXHAUSTED",
        "reader_calls": int(reader_was_called),
        "branch_events_written_to_reader_history": 0,
        "trace": trace,
    }


def structured_history_belief(history: Mapping[str, Any]) -> tuple[float, float]:
    """Independently reconstruct belief from public factual audit events."""

    env = stage1a_modules().env
    posterior = probability_pair(history["l2_snapshot"]["prior"], name="public prior")
    audit_events = history.get("audit_events")
    if not isinstance(audit_events, Sequence) or not audit_events:
        raise ContractError("history lacks public audit events")
    for event in audit_events:
        if not isinstance(event, Mapping):
            raise ContractError("history audit event is malformed")
        reached = event.get("reached_goal")
        posterior = env.update_public_posterior(
            posterior,
            reached=None if reached is None else str(reached),
            status=str(event["status"]),
        )
    return probability_pair(posterior, name="structured history belief")


def _mean_beliefs(values: Iterable[Sequence[float]]) -> tuple[float, float]:
    pairs = [probability_pair(value) for value in values]
    if not pairs:
        raise ContractError("cannot ensemble an empty reader seed set")
    return probability_pair(
        (sum(pair[0] for pair in pairs) / len(pairs), sum(pair[1] for pair in pairs) / len(pairs)),
        name="ensemble belief",
    )


def _mask_from(history: Mapping[str, Any], *, mode: str) -> list[bool]:
    prefix = history["prefixes"]["p3_l2_start_full"]
    length = int(prefix["length"])
    decisive = int(prefix["decisive_event_index"])
    final = int(prefix["final_event_index"])
    if not 0 <= decisive <= final < length:
        raise ContractError("invalid decisive/final event indices")
    if mode == "key_event_direction_masked":
        return [index >= decisive for index in range(length)]
    if mode == "postfeedback_tail_masked":
        return [decisive < index < final for index in range(length)]
    raise ContractError(f"unknown history mask: {mode}")


def _shuffle_order(config: Mapping[str, Any], history: Mapping[str, Any]) -> list[int]:
    import random

    length = int(history["prefixes"]["p3_l2_start_full"]["length"])
    order = list(range(length))
    rng = random.Random(
        stable_domain_seed(
            int(config["design"]["randomization"]["history_shuffle_seed"]),
            history["history_id"],
            "history-shuffle",
        )
    )
    rng.shuffle(order)
    return order


def _history_indices(
    histories: Sequence[Mapping[str, Any]],
) -> tuple[
    dict[tuple[str, str, float, str], Mapping[str, Any]],
    dict[tuple[str, str, float, str], Mapping[str, Any]],
]:
    direct: dict[tuple[str, str, float, str], Mapping[str, Any]] = {}
    donor_groups: dict[tuple[object, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for history in histories:
        key = (
            str(history["panel"]),
            str(history["root_id"]),
            float(history["p_green"]),
            str(history["target"]),
        )
        if key in direct:
            raise ContractError(f"duplicate history identity: {key}")
        direct[key] = history
        factor = history["factor_cell"]
        donor_key = (
            str(history["panel"]),
            str(history["split"]),
            str(factor["topology"]),
            str(factor["probe_cost_direction"]),
            str(factor["button_position"]),
            float(history["p_green"]),
            str(history["target"]),
        )
        donor_groups[donor_key].append(history)
    donors: dict[tuple[str, str, float, str], Mapping[str, Any]] = {}
    for group in donor_groups.values():
        ordered = sorted(group, key=lambda row: str(row["root_id"]))
        if len(ordered) % 2:
            raise ContractError("same-target donor groups must have even size")
        for index in range(0, len(ordered), 2):
            left, right = ordered[index], ordered[index + 1]
            left_key = (
                str(left["panel"]),
                str(left["root_id"]),
                float(left["p_green"]),
                str(left["target"]),
            )
            right_key = (
                str(right["panel"]),
                str(right["root_id"]),
                float(right["p_green"]),
                str(right["target"]),
            )
            donors[left_key], donors[right_key] = right, left
    return direct, donors


def _branch_row(
    history: Mapping[str, Any],
    arm: str,
    branch: Mapping[str, Any],
    *,
    diagnostics: Mapping[str, Any],
) -> dict[str, Any]:
    key = (
        history["panel"],
        history["split"],
        history["root_id"],
        history["p_green"],
        history["target"],
        arm,
    )
    return {
        "protocol_id": PROTOCOL_ID,
        "schema_version": "stage01b-replay-row-v1",
        "row_id": _row_id(key),
        "history_id": history["history_id"],
        "panel": history["panel"],
        "split": history["split"],
        "root_id": history["root_id"],
        "dyad_id": history["dyad_id"],
        "factor_cell": history["factor_cell"],
        "p_green": float(history["p_green"]),
        "target": history["target"],
        "target_weight_within_prior": float(history["target_weight_within_prior"]),
        "prior_variant_weight": float(history["prior_variant_weight"]),
        "arm": arm,
        **dict(branch),
        "diagnostics": dict(diagnostics),
    }


def run_history_rows(
    config: Mapping[str, Any],
    history: Mapping[str, Any],
    *,
    provider: ReaderProvider,
    opposite: Mapping[str, Any],
    donor: Mapping[str, Any],
) -> list[dict[str, Any]]:
    exact = probability_pair(history["prefixes"]["p3_l2_start_full"]["exact_belief"])
    prior = probability_pair(history["l2_snapshot"]["prior"])
    structured = structured_history_belief(history)
    if structured != exact:
        raise ContractError("structured history oracle differs from frozen exact belief")
    main = provider.predict(history, prefix="p3_l2_start_full", family="adapted")
    p2 = provider.predict(history, prefix="p2_causal_cut", family="adapted")
    zero = provider.predict(history, prefix="p3_l2_start_full", family="zero_shot")
    scratch = provider.predict(history, prefix="p3_l2_start_full", family="scratch")
    last_win = provider.last_win(history)
    evidence = provider.predict(
        history,
        prefix="p3_l2_start_full",
        family="adapted",
        evidence_mask=_mask_from(history, mode="key_event_direction_masked"),
    )
    tail = provider.predict(
        history,
        prefix="p3_l2_start_full",
        family="adapted",
        evidence_mask=_mask_from(history, mode="postfeedback_tail_masked"),
    )
    opposite_prediction = provider.predict(
        opposite, prefix="p3_l2_start_full", family="adapted"
    )
    donor_prediction = provider.predict(donor, prefix="p3_l2_start_full", family="adapted")
    shuffled = provider.predict(
        history,
        prefix="p3_l2_start_full",
        family="adapted",
        event_order=_shuffle_order(config, history),
    )
    exact_branch = run_l2_branch(config, history, exact)
    flipped = (exact[1], exact[0])
    flipped_branch = run_l2_branch(config, history, flipped)
    p2_branch = run_l2_branch(config, history, p2.belief, reader_was_called=True)
    reference = history["l2_snapshot"].get("stage1a_reference")
    if not isinstance(reference, Mapping) or not isinstance(reference.get("trace"), Sequence):
        raise ContractError("history lacks the replay-bound Stage 1A L2 reference")
    stage1a_reference_first_intent = reference.get("first_intent")
    exact_replay_match = _trace_signature(exact_branch["trace"]) == _trace_signature(
        reference["trace"]
    ) and (
        bool(reference.get("success")) == exact_branch["l2_success"]
        and int(reference.get("capped_cost")) == exact_branch["l2_capped_cost"]
    )
    common_diagnostics = {
        "prefix_event_count": int(history["prefixes"]["p3_l2_start_full"]["length"]),
        "source_stage1a_row_id": history["source_stage1a_row_id"],
        "reader_branch_history_writeback": False,
    }
    loso: dict[str, dict[str, Any]] = {}
    registered_seeds = model_seeds(config)
    if set(main.per_seed) != set(registered_seeds):
        raise ContractError("adapted reader prediction does not contain all five seeds")
    for dropped in registered_seeds:
        belief = _mean_beliefs(
            value for seed, value in main.per_seed.items() if int(seed) != int(dropped)
        )
        branch = run_l2_branch(config, history, belief, reader_was_called=True)
        loso[str(dropped)] = {
            "belief": list(belief),
            "first_intent": branch["first_intent"],
            "l2_success": branch["l2_success"],
            "l2_capped_cost": branch["l2_capped_cost"],
            "l2_efficiency": branch["l2_efficiency"],
        }
    belief_by_arm: dict[str, tuple[float, float]] = {
        "exact_belief_replay": exact,
        "structured_history_oracle": structured,
        "reader_adapted_main": main.belief,
        "reader_zero_shot": zero.belief,
        "reader_scratch": scratch.belief,
        "level_reset_prior_only": prior,
        "last_factual_win_t7": last_win.belief,
        "key_event_direction_masked": evidence.belief,
        "postfeedback_tail_masked": tail.belief,
        "opposite_twin_history": opposite_prediction.belief,
        "same_target_donor": donor_prediction.belief,
        "history_shuffle": shuffled.belief,
        "reader_computed_but_blocked": prior,
    }
    if set(belief_by_arm) != set(replay_arms(config)):
        raise ContractError("implemented replay arm set differs from config")
    rows = []
    model_called_arms = {
        "reader_adapted_main",
        "reader_zero_shot",
        "reader_scratch",
        "last_factual_win_t7",
        "key_event_direction_masked",
        "postfeedback_tail_masked",
        "opposite_twin_history",
        "same_target_donor",
        "history_shuffle",
        "reader_computed_but_blocked",
    }
    for arm in replay_arms(config):
        branch = (
            exact_branch
            if arm == "exact_belief_replay"
            else run_l2_branch(
                config,
                history,
                belief_by_arm[arm],
                reader_was_called=arm in model_called_arms,
            )
        )
        diagnostics: dict[str, Any] = dict(common_diagnostics)
        diagnostics["belief_source"] = arm
        if arm == "reader_adapted_main":
            diagnostics.update(
                {
                    "per_seed_beliefs": {
                        str(seed): list(value) for seed, value in sorted(main.per_seed.items())
                    },
                    "p2_belief": list(p2.belief),
                    "p2_first_intent": p2_branch["first_intent"],
                    "exact_first_intent": exact_branch["first_intent"],
                    "loso": loso,
                }
            )
        if arm == "exact_belief_replay":
            diagnostics.update(
                {
                    "stage1a_exact_replay_match": exact_replay_match,
                    "stage1a_reference_first_intent": stage1a_reference_first_intent,
                    "flipped_exact_first_intent": flipped_branch["first_intent"],
                    "flipped_exact_l2_efficiency": flipped_branch["l2_efficiency"],
                }
            )
        if arm == "reader_computed_but_blocked":
            diagnostics["computed_reader_belief"] = list(main.belief)
            diagnostics["planner_received_belief"] = list(prior)
        rows.append(
            _branch_row(
                history,
                arm,
                branch,
                diagnostics=diagnostics,
            )
        )
    return rows


def iter_registered_rows(
    config: Mapping[str, Any],
    histories: Sequence[Mapping[str, Any]],
    *,
    provider: ReaderProvider,
    shard_index: int = 0,
    shard_count: int = 1,
) -> Iterable[dict[str, Any]]:
    if shard_count <= 0 or not 0 <= shard_index < shard_count:
        raise ContractError("invalid shard index/count")
    direct, donors = _history_indices(histories)
    selected = sorted(
        direct.items(),
        key=lambda item: (item[0][0], item[0][1], item[0][2], item[0][3]),
    )
    for index, (key, history) in enumerate(selected):
        if index % shard_count != shard_index:
            continue
        opposite_target = "blue" if key[3] == "green" else "green"
        opposite_key = (key[0], key[1], key[2], opposite_target)
        if opposite_key not in direct or key not in donors:
            raise ContractError("history lacks registered opposite twin or donor")
        yield from run_history_rows(
            config,
            history,
            provider=provider,
            opposite=direct[opposite_key],
            donor=donors[key],
        )


def write_rows(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    opener = gzip.open if destination.suffix == ".gz" else open
    count = 0
    with opener(temporary, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    dict(row),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
            handle.write("\n")
            count += 1
    temporary.replace(destination)
    return {"path": str(destination), "rows": count, "sha256": file_sha256(destination)}


def read_rows(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for value in paths:
        path = Path(value)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    return rows


def _assert_replay_equal(expected: Any, observed: Any, *, path: str = "row") -> None:
    if isinstance(expected, Mapping):
        if not isinstance(observed, Mapping) or set(expected) != set(observed):
            raise ContractError(f"replay artifact mapping differs at {path}")
        for key in expected:
            _assert_replay_equal(expected[key], observed[key], path=f"{path}.{key}")
        return
    if isinstance(expected, Sequence) and not isinstance(expected, (str, bytes)):
        if (
            not isinstance(observed, Sequence)
            or isinstance(observed, (str, bytes))
            or len(expected) != len(observed)
        ):
            raise ContractError(f"replay artifact sequence differs at {path}")
        for index, (left, right) in enumerate(zip(expected, observed, strict=True)):
            _assert_replay_equal(left, right, path=f"{path}[{index}]")
        return
    if isinstance(expected, float):
        try:
            value = float(observed)
        except (TypeError, ValueError) as error:
            raise ContractError(f"replay artifact numeric type differs at {path}") from error
        if not math.isfinite(value) or not math.isclose(
            expected,
            value,
            rel_tol=1e-7,
            abs_tol=1e-8,
        ):
            raise ContractError(f"replay artifact numeric value differs at {path}")
        return
    if expected != observed or type(expected) is not type(observed):
        raise ContractError(f"replay artifact value differs at {path}")


def verify_saved_rows(
    config: Mapping[str, Any],
    histories: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    *,
    provider: ReaderProvider,
) -> dict[str, Any]:
    """Recompute every registered row and reject stale or mutated summaries/traces."""

    observed: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        row_id = row.get("row_id")
        if not isinstance(row_id, str) or row_id in observed:
            raise ContractError("saved replay rows contain an invalid or duplicate row_id")
        observed[row_id] = row
    checked = 0
    for expected in iter_registered_rows(config, histories, provider=provider):
        row_id = str(expected["row_id"])
        candidate = observed.pop(row_id, None)
        if candidate is None:
            raise ContractError(f"saved replay rows omit {row_id}")
        _assert_replay_equal(expected, candidate, path=f"row[{row_id}]")
        checked += 1
    if observed:
        raise ContractError("saved replay rows contain unregistered extras")
    return {
        "check_id": "full_replay_recomputation",
        "status": "PASS",
        "rows_recomputed": checked,
        "numeric_tolerance": {"relative": 1e-7, "absolute": 1e-8},
    }
