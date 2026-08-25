"""Frozen adapted-reader inference and fixed-denominator belief caches."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import reprlib
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Self

from .bindings import load_v1_config, stage1b_v1_modules
from .data import rows_jsonl_sha256, verify_history_receipt
from .lineage import (
    _parse_utc,
    _scientific_config_sha256,
    _scientific_implementation_sha256,
    file_sha256,
    resolve_adapted_checkpoint_grid,
    utc_now,
    value_sha256,
    verify_adoption_receipt,
    verify_model_free_assay_certificate,
)

BELIEF_ROW_SCHEMA = "arc-agi3-stage01b-prior-override-belief-row-v2"
BELIEF_CACHE_RECEIPT_SCHEMA = "arc-agi3-stage01b-prior-override-belief-cache-receipt-v2"
LOGIT_CACHE_SCHEMA = "arc-agi3-stage01b-prior-override-reader-logits-v2"
MODEL_VISIBLE_EVENT_FIELDS = frozenset({"frame_id", "action_index", "status_index", "event_order"})
READER_FAILURE_SCOPE = "all_reader_dependent_arms_and_derived_branches_for_history"
CONFIRMATION_EVIDENCE_FIELDS = (
    "history_receipt_sha256",
    "history_receipt_file_sha256",
    "confirmation_assay_certificate_sha256",
    "confirmation_assay_certificate_file_sha256",
    "confirmation_pre_history_frame_set_sha256",
    "confirmation_exposure_sha256",
    "root_bank_sha256",
    "stage1a_identity",
)
PREDICTION_ROLES = {
    "main_p3": ("adapted", "none"),
    "p2_causal_cut": ("adapted", "none"),
    "postfeedback_tail_masked": ("adapted", "direction_mask"),
    "key_event_direction_masked": ("adapted", "direction_mask"),
    "last_factual_win_t7": ("frozen_t7", "last_factual_win"),
}


class ReaderError(RuntimeError):
    """Raised for invalid reader input, artifacts, or cache contracts."""


_RAW_OUTPUT_MISSING = object()


class ModelOutputFailure(RuntimeError):
    """Provider signal that a completed request yielded no parseable model output.

    Providers must not use this for loader, cache, checkpoint, OOM, SQLite, or
    numeric-implementation failures; those exceptions remain fatal to the run.
    """

    def __init__(self, message: str, *, raw_output: Any = _RAW_OUTPUT_MISSING) -> None:
        super().__init__(message)
        self.raw_output_available = raw_output is not _RAW_OUTPUT_MISSING
        self.raw_output = None if raw_output is _RAW_OUTPUT_MISSING else raw_output


class _RegisteredPredictionFailure(ReaderError):
    """Retain whether a registered prediction call returned a raw value."""

    def __init__(
        self,
        *,
        prediction_name: str,
        error: Exception,
        raw_output: Any | None = None,
        raw_output_available: bool,
    ) -> None:
        message, _ = _bounded_text(error, limit=1000)
        super().__init__(message)
        self.prediction_name = prediction_name
        self.original_error_type = type(error).__name__
        self.original_message = message
        self.raw_output_available = raw_output_available
        self.raw_output_preview = (
            _safe_raw_output_preview(raw_output) if raw_output_available else None
        )


def _probability_pair(value: Any, *, name: str) -> tuple[float, float]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 2:
        raise ReaderError(f"{name} must contain two probabilities")
    try:
        pair = float(value[0]), float(value[1])
    except (TypeError, ValueError) as error:
        raise ReaderError(f"{name} contains a non-numeric value") from error
    if any(not math.isfinite(item) or item < 0.0 for item in pair) or not math.isclose(
        sum(pair), 1.0, rel_tol=0.0, abs_tol=1e-7
    ):
        raise ReaderError(f"{name} must be finite, non-negative, and sum to one")
    return pair


def _model_output_pair(value: Any, *, name: str) -> tuple[float, float]:
    """Classify only a returned malformed probability pair as model output failure."""

    try:
        return _probability_pair(value, name=name)
    except ReaderError as error:
        raise ModelOutputFailure(str(error), raw_output=value) from error


@dataclass(frozen=True, slots=True)
class ReaderPrediction:
    belief: tuple[float, float]
    per_seed: Mapping[int, tuple[float, float]]
    family: str = "adapted"
    intervention: str = "none"

    def __post_init__(self) -> None:
        _probability_pair(self.belief, name="ensemble belief")
        if not self.per_seed:
            raise ReaderError("reader prediction lacks per-seed probabilities")
        for seed, belief in self.per_seed.items():
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ReaderError("reader seed must be an integer")
            _probability_pair(belief, name=f"seed {seed} belief")


class BeliefProvider(Protocol):
    def predict(
        self,
        history: Mapping[str, Any],
        *,
        prefix: str,
        family: str = "adapted",
        evidence_mask: Sequence[bool] | None = None,
        event_order: Sequence[int] | None = None,
    ) -> ReaderPrediction: ...

    def last_win(self, history: Mapping[str, Any]) -> ReaderPrediction: ...


def _configured_seeds(config: Mapping[str, Any]) -> tuple[int, ...] | None:
    candidates: list[Any] = [config.get("adopted_reader"), config.get("reader")]
    upstream = config.get("upstream")
    if isinstance(upstream, Mapping):
        candidates.extend(
            upstream.get(key)
            for key in (
                "reader_adoption",
                "v3_3_reader_bundle",
                "stage1b_v1",
                "adopted_reader",
            )
        )
    for candidate in candidates:
        raw = candidate.get("seeds") if isinstance(candidate, Mapping) else None
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            try:
                seeds = tuple(int(seed) for seed in raw)
            except (TypeError, ValueError) as error:
                raise ReaderError("configured reader seed grid is malformed") from error
            if len(seeds) != 5 or len(set(seeds)) != 5:
                raise ReaderError("config must register one ordered five-seed reader grid")
            return seeds
    return None


def _required_configured_seeds(config: Mapping[str, Any]) -> tuple[int, ...]:
    seeds = _configured_seeds(config)
    if seeds is None:
        raise ReaderError("config lacks the registered five reader seeds")
    return seeds


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _read_json_object(path: str | Path, *, name: str) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ReaderError(f"cannot read {name}: {path}") from error
    if not isinstance(value, dict):
        raise ReaderError(f"{name} is not an object")
    return value


def verify_formal_confirmation_evidence(
    config: Mapping[str, Any],
    *,
    history_bank_sha256: str,
    history_receipt: str | Path,
    confirmation_assay_certificate: str | Path,
    v2_implementation_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify the model-free evidence that authorises confirmation inference.

    This check intentionally happens at each learned producer, not only in the
    orchestration CLI.  A formal confirmation model call is therefore impossible
    through the public cache/reader APIs without a frozen history receipt that
    itself binds the clean PASS assay completed before RGB materialisation.
    """

    if not _is_sha256(history_bank_sha256):
        raise ReaderError("formal confirmation history-bank digest is malformed")
    implementation = _scientific_implementation_sha256(v2_implementation_sha256)
    receipt_path = Path(history_receipt)
    unverified_history = _read_json_object(receipt_path, name="formal confirmation history receipt")
    expected_roots = int(config["design"]["splits"]["confirmation"]["independent_root_dyad_count"])
    expected_histories = expected_roots * 4
    if not _is_sha256(unverified_history.get("root_bank_sha256")) or not _is_sha256(
        unverified_history.get("confirmation_exposure_sha256")
    ):
        raise ReaderError("formal confirmation history receipt lineage is malformed")

    assay_path = Path(confirmation_assay_certificate)
    try:
        assay = verify_model_free_assay_certificate(
            config,
            assay_path,
            split="confirmation",
            expected_root_bank_sha256=str(unverified_history["root_bank_sha256"]),
            expected_confirmation_exposure_sha256=str(
                unverified_history["confirmation_exposure_sha256"]
            ),
            require_pass=True,
            v2_implementation_sha256=implementation,
        )
    except Exception as error:
        raise ReaderError("formal confirmation assay verification failed") from error
    try:
        history = verify_history_receipt(
            config,
            receipt_path,
            split="confirmation",
            formal=True,
            expected_history_bank_sha256=history_bank_sha256,
            expected_root_bank_sha256=str(assay["root_bank_sha256"]),
            expected_stage1a_identity=assay["stage1a_identity"],
            expected_histories=expected_histories,
            expected_confirmation_exposure_sha256=str(assay["confirmation_exposure_sha256"]),
            expected_confirmation_assay_sha256=str(assay["confirmation_assay_certificate_sha256"]),
            expected_confirmation_assay_file_sha256=file_sha256(assay_path),
            expected_confirmation_pre_history_frame_set_sha256=str(
                assay["pre_history_frame_set_sha256"]
            ),
        )
    except Exception as error:
        raise ReaderError("formal confirmation history receipt verification failed") from error
    try:
        started = _parse_utc(
            history.get("generation_started_at_utc"),
            name="formal confirmation history generation start",
        )
        generated = _parse_utc(
            history.get("generated_at_utc"),
            name="formal confirmation history generation completion",
        )
        assay_completed = _parse_utc(
            assay.get("generated_at_utc"),
            name="formal confirmation assay completion",
        )
    except Exception as error:
        raise ReaderError("formal confirmation evidence timestamps are malformed") from error
    if started <= assay_completed or generated < started:
        raise ReaderError("formal confirmation histories were not generated after the PASS assay")
    return {
        "history_receipt_sha256": str(history["receipt_sha256"]),
        "history_receipt_file_sha256": file_sha256(receipt_path),
        "confirmation_assay_certificate_sha256": str(
            assay["confirmation_assay_certificate_sha256"]
        ),
        "confirmation_assay_certificate_file_sha256": file_sha256(assay_path),
        "confirmation_pre_history_frame_set_sha256": str(assay["pre_history_frame_set_sha256"]),
        "confirmation_exposure_sha256": str(history["confirmation_exposure_sha256"]),
        "root_bank_sha256": str(history["root_bank_sha256"]),
        "stage1a_identity": dict(history["stage1a_identity"]),
        "histories": expected_histories,
        "pre_history_frame_ids": list(assay["pre_history_frame_ids"]),
    }


def _require_confirmation_evidence_metadata(
    metadata: Mapping[str, Any],
    evidence: Mapping[str, Any],
) -> None:
    if any(metadata.get(field) != evidence.get(field) for field in CONFIRMATION_EVIDENCE_FIELDS):
        raise ReaderError("reader-logit cache binds another confirmation evidence chain")
    if int(metadata.get("histories", -1)) != int(evidence.get("histories", -2)):
        raise ReaderError("reader-logit cache confirmation denominator differs")


def _require_logit_metadata_identity(
    metadata: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
    implementation_sha256: str,
    adoption: Mapping[str, Any],
    adoption_path: str | Path,
    split: str,
    formal: bool,
    history_bank_sha256: str,
) -> None:
    expected = {
        "cache_schema": LOGIT_CACHE_SCHEMA,
        "protocol_id": config.get("protocol_id"),
        "config_sha256": _scientific_config_sha256(config),
        "scientific_implementation_sha256": implementation_sha256,
        "adoption_receipt_sha256": adoption.get("adoption_receipt_sha256"),
        "adoption_receipt_file_sha256": file_sha256(adoption_path),
        "split": split,
        "formal": bool(formal),
        "history_bank_sha256": history_bank_sha256,
    }
    if any(metadata.get(key) != wanted for key, wanted in expected.items()):
        raise ReaderError("reader-logit cache scientific lineage differs")


def _model_visible_events(
    history: Mapping[str, Any],
    prefix: str,
    *,
    event_order: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    prefixes = history.get("prefixes")
    selected = prefixes.get(prefix) if isinstance(prefixes, Mapping) else None
    raw = selected.get("events") if isinstance(selected, Mapping) else None
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or not raw:
        raise ReaderError(f"history lacks non-empty {prefix} events")
    events: list[dict[str, Any]] = []
    for index, event in enumerate(raw):
        if not isinstance(event, Mapping) or set(event) != MODEL_VISIBLE_EVENT_FIELDS:
            raise ReaderError("history exposes a forbidden or missing model-visible field")
        frame_id = event.get("frame_id")
        if (
            not isinstance(frame_id, str)
            or len(frame_id) != 64
            or any(character not in "0123456789abcdef" for character in frame_id)
        ):
            raise ReaderError("model-visible frame_id is not a lowercase SHA-256")
        action, status, order = (
            event.get("action_index"),
            event.get("status_index"),
            event.get("event_order"),
        )
        if (
            isinstance(action, bool)
            or not isinstance(action, int)
            or action not in range(5)
            or isinstance(status, bool)
            or not isinstance(status, int)
            or status not in (0, 1)
            or isinstance(order, bool)
            or not isinstance(order, int)
            or order != index
        ):
            raise ReaderError("model-visible action/status/order is invalid")
        events.append({str(key): event[key] for key in MODEL_VISIBLE_EVENT_FIELDS})
    declared_length = selected.get("length") if isinstance(selected, Mapping) else None
    if declared_length is not None and int(declared_length) != len(events):
        raise ReaderError("history prefix length differs from its event count")
    if event_order is not None:
        permutation = [int(index) for index in event_order]
        if sorted(permutation) != list(range(len(events))):
            raise ReaderError("history intervention is not a permutation")
        events = [events[index] for index in permutation]
    return [{**event, "event_order": index} for index, event in enumerate(events)]


def validate_history_model_inputs(history: Mapping[str, Any]) -> None:
    """Validate both registered model-facing prefixes before any inference try/except."""

    _model_visible_events(history, "p2_causal_cut")
    p3 = _model_visible_events(history, "p3_l2_start_full")
    if int(p3[-1]["status_index"]) != 1:
        raise ReaderError("P3 model-visible history does not end at factual WIN")
    history_id = history.get("history_id")
    if not isinstance(history_id, str) or not history_id:
        raise ReaderError("history lacks history_id")


def _mask_from(history: Mapping[str, Any], *, mode: str) -> list[bool]:
    prefixes = history.get("prefixes")
    p3 = prefixes.get("p3_l2_start_full") if isinstance(prefixes, Mapping) else None
    if not isinstance(p3, Mapping):
        raise ReaderError("history lacks P3 mask metadata")
    length = int(p3.get("length", -1))
    decisive = int(p3.get("decisive_event_index", -1))
    final = int(p3.get("final_event_index", -1))
    if not 0 <= decisive <= final < length or final != length - 1:
        raise ReaderError("history decisive/final event indices are invalid")
    if mode == "key_event_direction_masked":
        return [index >= decisive for index in range(length)]
    if mode == "postfeedback_tail_masked":
        return [decisive < index < final for index in range(length)]
    raise ReaderError(f"unknown evidence mask: {mode}")


def _mean_beliefs(values: Iterable[Sequence[float]], *, name: str) -> tuple[float, float]:
    pairs = [_probability_pair(value, name=name) for value in values]
    if not pairs:
        raise ReaderError(f"cannot average empty {name}")
    return _probability_pair(
        (
            sum(pair[0] for pair in pairs) / len(pairs),
            sum(pair[1] for pair in pairs) / len(pairs),
        ),
        name=name,
    )


class FrozenAdaptedReader:
    """Read-only v1 adapted ensemble over a v2-bound T7 logit cache.

    Only the five adapted HistoryGRU checkpoints are instantiated.  Scratch and
    zero-shot families are neither required nor loaded.  The in-memory belief
    cache is keyed solely by model-visible events plus the explicit intervention.
    """

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        adoption_receipt: str | Path,
        logit_db: str | Path,
        expected_history_bank_sha256: str | None = None,
        history_receipt: str | Path | None = None,
        confirmation_assay_certificate: str | Path | None = None,
        v1_base: str | Path | None = None,
        checkpoint_dir: str | Path | None = None,
        checkpoint_map: Mapping[str, Any] | str | Path | None = None,
        device: str = "cpu",
        split: str = "confirmation",
        formal: bool = True,
        enable_belief_cache: bool = True,
        v2_implementation_sha256: str | None = None,
    ) -> None:
        if split not in {"dry_run", "confirmation"}:
            raise ReaderError(f"reader inference rejects split {split!r}")
        if formal and expected_history_bank_sha256 is None:
            raise ReaderError("formal reader inference requires history-bank identity")
        if expected_history_bank_sha256 is not None and not _is_sha256(
            expected_history_bank_sha256
        ):
            raise ReaderError("expected_history_bank_sha256 is malformed")
        implementation = _scientific_implementation_sha256(v2_implementation_sha256)
        confirmation_evidence: dict[str, Any] | None = None
        if formal and split == "confirmation":
            if history_receipt is None or confirmation_assay_certificate is None:
                raise ReaderError(
                    "formal confirmation reader requires history receipt and PASS assay"
                )
            confirmation_evidence = verify_formal_confirmation_evidence(
                config,
                history_bank_sha256=str(expected_history_bank_sha256),
                history_receipt=history_receipt,
                confirmation_assay_certificate=confirmation_assay_certificate,
                v2_implementation_sha256=implementation,
            )
        try:
            import torch
        except ImportError as error:
            raise ReaderError("PyTorch is required for frozen reader inference") from error
        self.torch = torch
        self.config = config
        self.device = torch.device(device)
        self.split = split
        self.modules = stage1b_v1_modules(v1_base)
        self.v1_config = load_v1_config(v1_base)
        self.implementation_sha256 = implementation
        self.config_sha256 = _scientific_config_sha256(config)
        self.adoption_path = Path(adoption_receipt)
        self.adoption = verify_adoption_receipt(
            config,
            self.adoption_path,
            v1_base=v1_base,
            # Parent-core evidence changes only the combined final state; it is
            # not part of the reader's model/input identity.
            require_core_evidence=False,
            v2_implementation_sha256=self.implementation_sha256,
        )
        reader = self.adoption["reader"]
        self.seeds = tuple(int(seed) for seed in reader["seeds"])
        configured = _required_configured_seeds(config)
        if configured != self.seeds:
            raise ReaderError("v2 config seed order differs from the adopted reader")
        if confirmation_evidence is not None:
            with self.modules.features.ReaderLogitStore(logit_db, read_only=True) as gate_store:
                gate_metadata = gate_store.metadata()
            _require_logit_metadata_identity(
                gate_metadata,
                config=config,
                implementation_sha256=self.implementation_sha256,
                adoption=self.adoption,
                adoption_path=self.adoption_path,
                split=self.split,
                formal=True,
                history_bank_sha256=str(expected_history_bank_sha256),
            )
            _require_confirmation_evidence_metadata(gate_metadata, confirmation_evidence)
        expected_grid = reader["checkpoint_grid"]
        paths = resolve_adapted_checkpoint_grid(
            expected_grid,
            self.seeds,
            checkpoint_dir=checkpoint_dir,
            checkpoint_map=checkpoint_map,
        )
        v1_implementation = str(self.adoption["source_v1"]["scientific_implementation_sha256"])
        self.models: dict[int, Any] = {}
        self._loaded_state_sha256: dict[int, str] = {}
        for seed in self.seeds:
            model, checkpoint = self.modules.train.load_reader_checkpoint(
                paths[seed],
                config=self.v1_config,
                family="adapted",
                seed=seed,
                device=self.device,
                expected_implementation_sha256=v1_implementation,
            )
            observed = str(self.modules.models.state_dict_sha256(model.state_dict()))
            expected = str(expected_grid[str(seed)]["model_state_sha256"])
            if observed != expected or checkpoint.get("model_state_sha256") != expected:
                raise ReaderError(f"adapted checkpoint state differs for seed {seed}")
            if any(parameter.requires_grad for parameter in model.parameters()):
                raise ReaderError(f"adapted reader seed {seed} remained trainable")
            self.models[seed] = model
            self._loaded_state_sha256[seed] = observed
        self.temperatures = {
            seed: float(reader["temperature_grid"][str(seed)]["selected_temperature"])
            for seed in self.seeds
        }
        self._loaded_temperatures = dict(self.temperatures)
        self.logit_db = Path(logit_db)
        self.logit_db_sha256 = file_sha256(self.logit_db)
        self.store = self.modules.features.ReaderLogitStore(self.logit_db, read_only=True)
        metadata: Mapping[str, Any] = self.store.metadata()
        if (
            expected_history_bank_sha256 is not None
            and metadata.get("history_bank_sha256") != expected_history_bank_sha256
        ):
            raise ReaderError("reader-logit cache binds another complete history bank")
        if formal:
            metadata = self.store.require_formal(
                split=self.split,
                seeds=self.seeds,
                config_sha256=self.config_sha256,
            )
            if metadata.get("protocol_id") != config.get("protocol_id"):
                raise ReaderError("reader-logit cache protocol identity differs")
            if (
                metadata.get("scientific_implementation_sha256") != self.implementation_sha256
                or metadata.get("adoption_receipt_sha256") != self.adoption_receipt_sha256
                or metadata.get("adoption_receipt_file_sha256") != file_sha256(self.adoption_path)
            ):
                raise ReaderError("reader-logit cache binds another v2 adoption/implementation")
            if expected_history_bank_sha256 is not None:
                _require_logit_metadata_identity(
                    metadata,
                    config=config,
                    implementation_sha256=self.implementation_sha256,
                    adoption=self.adoption,
                    adoption_path=self.adoption_path,
                    split=self.split,
                    formal=True,
                    history_bank_sha256=expected_history_bank_sha256,
                )
            if confirmation_evidence is not None:
                _require_confirmation_evidence_metadata(metadata, confirmation_evidence)
        cached_upstream = metadata.get("upstream_v33_grid")
        adopted_upstream = reader.get("upstream_v33_grid")
        if formal and (
            not isinstance(cached_upstream, Mapping) or not isinstance(adopted_upstream, Mapping)
        ):
            raise ReaderError("reader-logit cache lacks its adopted V3.3 identity")
        if isinstance(cached_upstream, Mapping) and isinstance(adopted_upstream, Mapping):
            keys = ("file_sha256", "t7_state_sha256", "history_state_sha256")
            cached_comparable = {
                str(seed): {key: cached_upstream[str(seed)].get(key) for key in keys}
                for seed in self.seeds
                if isinstance(cached_upstream.get(str(seed)), Mapping)
            }
            adopted_comparable = {
                str(seed): {key: adopted_upstream[str(seed)].get(key) for key in keys}
                for seed in self.seeds
                if isinstance(adopted_upstream.get(str(seed)), Mapping)
            }
            if cached_comparable != adopted_comparable:
                raise ReaderError("reader-logit cache binds another V3.3 seed grid")
        if formal:
            encoder = metadata.get("encoder_identity")
            registered_encoder = reader.get("encoder_registration")
            if not isinstance(encoder, Mapping) or not isinstance(registered_encoder, Mapping):
                raise ReaderError("reader-logit cache lacks its adopted encoder identity")
            expected_encoder = {
                "source_root_commit": registered_encoder.get("source_commit"),
                "checkpoint_sha256": registered_encoder.get("checkpoint_sha256"),
                "checkpoint_key": registered_encoder.get("checkpoint_key"),
                "preprocess": registered_encoder.get("preprocess"),
                "native_output_shape": registered_encoder.get("native_output_shape"),
                "pooled_output_shape": registered_encoder.get("pooled_output_shape"),
                "source_kind": "real_vjepa",
                "mock": False,
            }
            if any(encoder.get(key) != wanted for key, wanted in expected_encoder.items()):
                raise ReaderError("reader-logit cache binds another encoder")
        self.cache_metadata = dict(metadata)
        self.enable_belief_cache = bool(enable_belief_cache)
        self._belief_cache: dict[str, ReaderPrediction] = {}
        self.logical_calls = 0
        self.model_evaluations = 0
        self.cache_hits = 0
        self._closed = False

    @property
    def adoption_receipt_sha256(self) -> str:
        return str(self.adoption["adoption_receipt_sha256"])

    @staticmethod
    def _cache_key(
        events: Sequence[Mapping[str, Any]],
        *,
        prefix: str,
        evidence_mask: Sequence[bool] | None,
        event_order: Sequence[int] | None,
        family: str,
    ) -> str:
        return value_sha256(
            {
                "family": family,
                "prefix": prefix,
                "events": list(events),
                "evidence_mask": None
                if evidence_mask is None
                else [bool(value) for value in evidence_mask],
                "event_order": None
                if event_order is None
                else [int(value) for value in event_order],
            }
        )

    def predict(
        self,
        history: Mapping[str, Any],
        *,
        prefix: str,
        family: str = "adapted",
        evidence_mask: Sequence[bool] | None = None,
        event_order: Sequence[int] | None = None,
    ) -> ReaderPrediction:
        if self._closed:
            raise ReaderError("reader is closed")
        if family != "adapted":
            raise ReaderError("v2 reader loads only the adopted family")
        self.logical_calls += 1
        events = _model_visible_events(history, prefix, event_order=event_order)
        if evidence_mask is not None and len(evidence_mask) != len(events):
            raise ReaderError("reader evidence mask length differs from its prefix")
        cache_key = self._cache_key(
            events,
            prefix=prefix,
            evidence_mask=evidence_mask,
            event_order=event_order,
            family=family,
        )
        if self.enable_belief_cache and cache_key in self._belief_cache:
            self.cache_hits += 1
            return self._belief_cache[cache_key]
        actions = self.torch.tensor(
            [[int(event["action_index"]) for event in events]],
            dtype=self.torch.long,
            device=self.device,
        )
        statuses = self.torch.tensor(
            [[int(event["status_index"]) for event in events]],
            dtype=self.torch.long,
            device=self.device,
        )
        lengths = self.torch.tensor([len(events)], dtype=self.torch.long, device=self.device)
        mask = None
        if evidence_mask is not None:
            mask = self.torch.tensor(
                [[bool(value) for value in evidence_mask]],
                dtype=self.torch.bool,
                device=self.device,
            )
        per_seed: dict[int, tuple[float, float]] = {}
        for seed in self.seeds:
            reader_logits = self.store.sequence(events, seed).unsqueeze(0).to(self.device)
            with self.torch.inference_mode():
                logits = self.models[seed](
                    reader_logits,
                    actions,
                    statuses,
                    lengths,
                    evidence_mask=mask,
                )
                pair = (
                    self.modules.models.calibrated_probabilities(
                        logits,
                        self.temperatures[seed],
                    )[0]
                    .detach()
                    .cpu()
                    .tolist()
                )
            per_seed[seed] = _model_output_pair(pair, name=f"adapted seed {seed} belief")
        prediction = ReaderPrediction(
            belief=_mean_beliefs(per_seed.values(), name="adapted ensemble belief"),
            per_seed=per_seed,
            family="adapted",
            intervention=(
                "event_order"
                if event_order is not None
                else "direction_mask"
                if evidence_mask is not None
                else "none"
            ),
        )
        self.model_evaluations += 1
        if self.enable_belief_cache:
            self._belief_cache[cache_key] = prediction
        return prediction

    def last_win(self, history: Mapping[str, Any]) -> ReaderPrediction:
        if self._closed:
            raise ReaderError("reader is closed")
        self.logical_calls += 1
        events = _model_visible_events(history, "p3_l2_start_full")
        event = events[-1]
        if int(event["status_index"]) != 1:
            raise ReaderError("last-WIN control does not end at factual WIN")
        key = value_sha256({"family": "frozen_t7", "event": event})
        if self.enable_belief_cache and key in self._belief_cache:
            self.cache_hits += 1
            return self._belief_cache[key]
        per_seed: dict[int, tuple[float, float]] = {}
        for seed in self.seeds:
            logits = self.torch.tensor(self.store.get(str(event["frame_id"]), seed)).unsqueeze(0)
            pair = self.modules.models.calibrated_probabilities(logits, 1.0)[0].tolist()
            per_seed[seed] = _model_output_pair(pair, name=f"T7 seed {seed} belief")
        prediction = ReaderPrediction(
            belief=_mean_beliefs(per_seed.values(), name="last-WIN T7 ensemble belief"),
            per_seed=per_seed,
            family="frozen_t7",
            intervention="last_factual_win",
        )
        self.model_evaluations += 1
        if self.enable_belief_cache:
            self._belief_cache[key] = prediction
        return prediction

    def cache_summary(self) -> dict[str, Any]:
        content = {
            key: {
                "belief": list(value.belief),
                "per_seed": {
                    str(seed): list(pair) for seed, pair in sorted(value.per_seed.items())
                },
                "family": value.family,
                "intervention": value.intervention,
            }
            for key, value in sorted(self._belief_cache.items())
        }
        return {
            "entries": len(content),
            "logical_calls": self.logical_calls,
            "model_evaluations": self.model_evaluations,
            "cache_hits": self.cache_hits,
            "content_sha256": value_sha256(content),
        }

    def close(self) -> None:
        if self._closed:
            return
        mutation: ReaderError | None = None
        if self.temperatures != self._loaded_temperatures:
            mutation = ReaderError("an adapted reader temperature mutated during inference")
        for seed, model in self.models.items():
            observed = str(self.modules.models.state_dict_sha256(model.state_dict()))
            if observed != self._loaded_state_sha256[seed]:
                mutation = ReaderError(
                    f"adapted reader state mutated during inference for seed {seed}"
                )
                break
        try:
            self.store.close()
        finally:
            self._closed = True
        if mutation is not None:
            raise mutation

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def _prediction_payload(
    value: Any,
    *,
    name: str,
    expected_seeds: Sequence[int] | None = None,
    expected_family: str | None = None,
    expected_intervention: str | None = None,
) -> dict[str, Any]:
    if isinstance(value, Mapping):
        belief_value = value.get("belief")
        per_seed_value = value.get("per_seed")
        family = value.get("family", "adapted")
        intervention = value.get("intervention", "none")
    else:
        belief_value = getattr(value, "belief", None)
        per_seed_value = getattr(value, "per_seed", None)
        family = getattr(value, "family", "adapted")
        intervention = getattr(value, "intervention", "none")
    belief = _probability_pair(belief_value, name=f"{name}.belief")
    if not isinstance(per_seed_value, Mapping) or len(per_seed_value) != 5:
        raise ReaderError(f"{name} must retain exactly five per-seed beliefs")
    try:
        per_seed = {
            str(int(seed)): list(_probability_pair(pair, name=f"{name}.seed_{seed}"))
            for seed, pair in per_seed_value.items()
        }
    except (TypeError, ValueError) as error:
        raise ReaderError(f"{name} contains a non-integer reader seed") from error
    if len(per_seed) != 5:
        raise ReaderError(f"{name} contains duplicate reader seeds")
    if expected_seeds is not None and set(per_seed) != {str(int(seed)) for seed in expected_seeds}:
        raise ReaderError(f"{name} seed grid differs from the registered reader")
    family = str(family)
    intervention = str(intervention)
    if expected_family is not None and family != expected_family:
        raise ReaderError(f"{name} family differs from {expected_family}")
    if expected_intervention is not None and intervention != expected_intervention:
        raise ReaderError(f"{name} intervention differs from {expected_intervention}")
    return {
        "belief": list(belief),
        "per_seed": dict(sorted(per_seed.items(), key=lambda item: int(item[0]))),
        "family": family,
        "intervention": intervention,
    }


def _bounded_text(value: object, *, limit: int) -> tuple[str, bool]:
    try:
        text = str(value)
    except Exception as error:  # noqa: BLE001
        text = f"<unprintable {type(value).__name__}: {type(error).__name__}>"
    if len(text) <= limit:
        return text, False
    return text[:limit], True


def _safe_raw_output_preview(value: Any) -> dict[str, Any]:
    """Create a bounded, JSON-safe preview without trusting output repr hooks."""

    renderer = reprlib.Repr()
    renderer.maxlevel = 3
    renderer.maxdict = 8
    renderer.maxlist = 8
    renderer.maxtuple = 8
    renderer.maxset = 8
    renderer.maxfrozenset = 8
    renderer.maxdeque = 8
    renderer.maxarray = 8
    renderer.maxstring = 512
    renderer.maxlong = 512
    renderer.maxother = 512
    try:
        raw_repr = renderer.repr(value)
    except Exception as error:  # noqa: BLE001
        raw_repr = f"<repr failed: {type(error).__name__}>"
    raw_repr, repr_truncated = _bounded_text(raw_repr, limit=2000)
    type_name, _ = _bounded_text(f"{type(value).__module__}.{type(value).__qualname__}", limit=256)
    structure: dict[str, Any] = {"kind": "object"}
    try:
        if isinstance(value, Mapping):
            structure["kind"] = "mapping"
            structure["length"] = len(value)
            keys: list[str] = []
            for index, key in enumerate(value):
                if index >= 16:
                    break
                try:
                    key_repr = renderer.repr(key)
                except Exception as error:  # noqa: BLE001
                    key_repr = f"<key repr failed: {type(error).__name__}>"
                keys.append(_bounded_text(key_repr, limit=256)[0])
            structure["keys"] = keys
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            structure["kind"] = "sequence"
            structure["length"] = len(value)
            structure["item_types"] = [
                _bounded_text(type(item).__name__, limit=128)[0] for item in value[:16]
            ]
        else:
            fields: dict[str, dict[str, Any]] = {}
            for field in ("belief", "per_seed", "family", "intervention"):
                try:
                    item = getattr(value, field)
                except Exception as error:  # noqa: BLE001
                    fields[field] = {"inspection_error_type": type(error).__name__}
                else:
                    try:
                        item_repr = renderer.repr(item)
                    except Exception as error:  # noqa: BLE001
                        item_repr = f"<repr failed: {type(error).__name__}>"
                    fields[field] = {
                        "python_type": _bounded_text(type(item).__name__, limit=128)[0],
                        "repr": _bounded_text(item_repr, limit=512)[0],
                    }
            if fields:
                structure["registered_fields"] = fields
    except Exception as error:  # noqa: BLE001
        structure = {"kind": "inspection_failure", "error_type": type(error).__name__}
    return {
        "python_type": type_name,
        "repr": raw_repr,
        "repr_truncated": repr_truncated,
        "structure": structure,
    }


def _invoke_registered_prediction(
    call: Callable[[], Any],
    *,
    name: str,
    expected_seeds: Sequence[int],
    expected_family: str,
    expected_intervention: str,
) -> dict[str, Any]:
    try:
        raw_output = call()
    except ModelOutputFailure as error:
        raise _RegisteredPredictionFailure(
            prediction_name=name,
            error=error,
            raw_output=error.raw_output,
            raw_output_available=error.raw_output_available,
        ) from error
    try:
        return _prediction_payload(
            raw_output,
            name=name,
            expected_seeds=expected_seeds,
            expected_family=expected_family,
            expected_intervention=expected_intervention,
        )
    except Exception as error:
        raise _RegisteredPredictionFailure(
            prediction_name=name,
            error=error,
            raw_output=raw_output,
            raw_output_available=True,
        ) from error


def _loso_beliefs(main: Mapping[str, Any]) -> dict[str, list[float]]:
    per_seed = main.get("per_seed")
    if not isinstance(per_seed, Mapping) or len(per_seed) != 5:
        raise ReaderError("main prediction lacks its five-seed grid")
    result: dict[str, list[float]] = {}
    for dropped in sorted(per_seed, key=int):
        belief = _mean_beliefs(
            (pair for seed, pair in per_seed.items() if seed != dropped),
            name=f"LOSO drop {dropped}",
        )
        result[str(dropped)] = list(belief)
    return result


def _belief_row_id(protocol_id: str, history_id: str) -> str:
    return hashlib.sha256(f"{protocol_id}\x1f{history_id}\x1fbelief-cache-v2".encode()).hexdigest()[
        :32
    ]


def infer_belief_rows(
    config: Mapping[str, Any],
    histories: Sequence[Mapping[str, Any]],
    provider: BeliefProvider,
    *,
    expected_history_bank_sha256: str | None = None,
) -> list[dict[str, Any]]:
    """Infer one fixed-denominator cache row per history.

    Malformed model-visible histories fail closed before inference.  Once inputs
    pass that contract, an explicitly signalled model-output failure or a returned
    malformed output is retained as MODEL_FAILURE. Infrastructure, cache, loader,
    checkpoint, OOM, and implementation exceptions remain fatal.
    """

    protocol_id = str(config.get("protocol_id", ""))
    if not protocol_id:
        raise ReaderError("config lacks protocol_id")
    splits = {history.get("split") for history in histories}
    if splits == {"confirmation"} and expected_history_bank_sha256 is None:
        raise ReaderError("confirmation belief inference requires history-bank identity")
    if expected_history_bank_sha256 is not None:
        if not _is_sha256(expected_history_bank_sha256):
            raise ReaderError("expected history-bank identity is malformed")
        if rows_jsonl_sha256(histories) != expected_history_bank_sha256:
            raise ReaderError(
                "belief inference inputs are not the exact registered history-bank bytes"
            )
    seeds = _required_configured_seeds(config)
    indexed: dict[str, Mapping[str, Any]] = {}
    for history in histories:
        validate_history_model_inputs(history)
        history_id = str(history["history_id"])
        if history_id in indexed:
            raise ReaderError(f"duplicate history_id: {history_id}")
        indexed[history_id] = history
    rows: list[dict[str, Any]] = []
    for history_id, history in sorted(
        indexed.items(),
        key=lambda item: (
            str(item[1].get("panel")),
            str(item[1].get("root_id")),
            float(item[1].get("p_green", 0.0)),
            str(item[1].get("target")),
        ),
    ):
        base: dict[str, Any] = {
            "protocol_id": protocol_id,
            "schema_version": BELIEF_ROW_SCHEMA,
            "belief_row_id": _belief_row_id(protocol_id, history_id),
            "history_id": history_id,
            "panel": history.get("panel"),
            "split": history.get("split"),
            "root_id": history.get("root_id"),
            "dyad_id": history.get("dyad_id"),
            "p_green": float(history.get("p_green")),
            "target": history.get("target"),
        }
        try:
            main = _invoke_registered_prediction(
                lambda history=history: provider.predict(
                    history, prefix="p3_l2_start_full", family="adapted"
                ),
                name="main_p3",
                expected_seeds=seeds,
                expected_family="adapted",
                expected_intervention="none",
            )
            p2 = _invoke_registered_prediction(
                lambda history=history: provider.predict(
                    history, prefix="p2_causal_cut", family="adapted"
                ),
                name="p2_causal_cut",
                expected_seeds=seeds,
                expected_family="adapted",
                expected_intervention="none",
            )
            tail = _invoke_registered_prediction(
                lambda history=history: provider.predict(
                    history,
                    prefix="p3_l2_start_full",
                    family="adapted",
                    evidence_mask=_mask_from(history, mode="postfeedback_tail_masked"),
                ),
                name="postfeedback_tail_masked",
                expected_seeds=seeds,
                expected_family="adapted",
                expected_intervention="direction_mask",
            )
            key_masked = _invoke_registered_prediction(
                lambda history=history: provider.predict(
                    history,
                    prefix="p3_l2_start_full",
                    family="adapted",
                    evidence_mask=_mask_from(history, mode="key_event_direction_masked"),
                ),
                name="key_event_direction_masked",
                expected_seeds=seeds,
                expected_family="adapted",
                expected_intervention="direction_mask",
            )
            last_win = _invoke_registered_prediction(
                lambda history=history: provider.last_win(history),
                name="last_factual_win_t7",
                expected_seeds=seeds,
                expected_family="frozen_t7",
                expected_intervention="last_factual_win",
            )
            row = {
                **base,
                "status": "OK",
                "predictions": {
                    "main_p3": main,
                    "p2_causal_cut": p2,
                    "postfeedback_tail_masked": tail,
                    "key_event_direction_masked": key_masked,
                    "last_factual_win_t7": last_win,
                },
                "main_per_seed": main["per_seed"],
                "loso_beliefs": _loso_beliefs(main),
                "reader_failure_scope": None,
                "failure": None,
            }
        # Legal input is already validated above. Retain only registered output
        # failures; infrastructure and implementation exceptions fail closed.
        except _RegisteredPredictionFailure as registered:
            failure: dict[str, Any] = {
                "category": "MODEL_OUTPUT_FAILURE",
                "scope": READER_FAILURE_SCOPE,
                "prediction_name": registered.prediction_name,
                "error_type": registered.original_error_type,
                "message": registered.original_message,
                "raw_output_available": registered.raw_output_available,
            }
            if registered.raw_output_available:
                failure["raw_output_preview"] = registered.raw_output_preview
            row = {
                **base,
                "status": "MODEL_FAILURE",
                "predictions": None,
                "main_per_seed": None,
                "loso_beliefs": None,
                # This conservative history-level policy preserves one row per
                # legal input. Replay applies failure cost to every
                # reader-dependent arm/derived branch for this history, while
                # exact/reset/structured/blocked/exact-flipped still run.
                "reader_failure_scope": READER_FAILURE_SCOPE,
                "failure": failure,
            }
        rows.append(row)
    return rows


def _open_text(path: Path, mode: str):
    return (
        gzip.open(path, mode, encoding="utf-8")
        if path.suffix == ".gz"
        else path.open(mode, encoding="utf-8")
    )


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = ".tmp.gz" if path.suffix == ".gz" else ".tmp"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=suffix, dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with _open_text(temporary, "wt") as handle:
            for row in rows:
                handle.write(
                    json.dumps(
                        dict(row),
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                )
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        # gzip writes its footer while closing, after the in-context fsync.
        # Reopen and fsync the complete byte stream before atomic publication.
        with temporary.open("rb") as complete:
            os.fsync(complete.fileno())
        try:
            # Publish without an overwrite race. The temporary lives in the
            # same directory, so the hard link is one atomic visibility step.
            os.link(temporary, path)
        except FileExistsError as error:
            raise ReaderError(f"refusing to overwrite belief cache: {path}") from error
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_write_receipt(path: Path, value: Mapping[str, Any]) -> None:
    if path.exists():
        raise ReaderError(f"refusing to overwrite belief-cache receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as error:
            raise ReaderError(f"refusing to overwrite belief-cache receipt: {path}") from error
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()


def _belief_input_lineage(
    config: Mapping[str, Any],
    values: Sequence[Mapping[str, Any]],
    *,
    history_bank_sha256: str,
    logit_db: str | Path,
    adoption: Mapping[str, Any],
    adoption_receipt: str | Path,
    history_receipt: str | Path | None,
    confirmation_assay_certificate: str | Path | None,
    v1_base: str | Path | None,
    implementation_sha256: str,
) -> tuple[str, bool, dict[str, Any]]:
    splits = {value.get("split") for value in values}
    if len(splits) != 1 or next(iter(splits), None) not in {"dry_run", "confirmation"}:
        raise ReaderError("belief cache inputs do not share one registered split")
    split = str(next(iter(splits)))
    formal = split == "confirmation"
    modules = stage1b_v1_modules(v1_base)
    with modules.features.ReaderLogitStore(logit_db, read_only=True) as store:
        metadata = store.metadata()
    _require_logit_metadata_identity(
        metadata,
        config=config,
        implementation_sha256=implementation_sha256,
        adoption=adoption,
        adoption_path=adoption_receipt,
        split=split,
        formal=formal,
        history_bank_sha256=history_bank_sha256,
    )
    evidence: dict[str, Any] = {}
    if formal:
        if history_receipt is None or confirmation_assay_certificate is None:
            raise ReaderError(
                "formal confirmation belief cache requires history receipt and PASS assay"
            )
        evidence = verify_formal_confirmation_evidence(
            config,
            history_bank_sha256=history_bank_sha256,
            history_receipt=history_receipt,
            confirmation_assay_certificate=confirmation_assay_certificate,
            v2_implementation_sha256=implementation_sha256,
        )
        _require_confirmation_evidence_metadata(metadata, evidence)
        evidence.pop("pre_history_frame_ids", None)
        if int(evidence["histories"]) != len(values):
            raise ReaderError("formal confirmation belief denominator differs from its receipt")
    return split, formal, evidence


def write_belief_cache(
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    cache_path: str | Path,
    history_bank_sha256: str,
    logit_db: str | Path,
    adoption_receipt: str | Path,
    history_receipt: str | Path | None = None,
    confirmation_assay_certificate: str | Path | None = None,
    receipt_path: str | Path | None = None,
    v1_base: str | Path | None = None,
    v2_implementation_sha256: str | None = None,
) -> dict[str, Any]:
    """Atomically write belief rows and a receipt binding all scientific inputs."""

    if {row.get("split") for row in rows} == {"confirmation"} and (
        history_receipt is None or confirmation_assay_certificate is None
    ):
        raise ReaderError(
            "formal confirmation belief cache requires history receipt and PASS assay"
        )
    destination = Path(cache_path)
    if destination.exists():
        raise ReaderError(f"refusing to overwrite belief cache: {destination}")
    if not _is_sha256(history_bank_sha256):
        raise ReaderError("history_bank_sha256 is malformed")
    if not rows:
        raise ReaderError("belief cache cannot be written with an empty denominator")
    ids = [row.get("belief_row_id") for row in rows]
    if any(not isinstance(row_id, str) or not row_id for row_id in ids) or len(ids) != len(
        set(ids)
    ):
        raise ReaderError("belief rows contain a missing or duplicate belief_row_id")
    expected_seeds = _required_configured_seeds(config)
    for row in rows:
        history_id = row.get("history_id")
        if (
            not isinstance(history_id, str)
            or not history_id
            or row.get("belief_row_id")
            != _belief_row_id(str(config.get("protocol_id")), history_id)
        ):
            raise ReaderError("belief row identity does not derive from its history")
        _validate_belief_row_payload(
            row,
            protocol_id=str(config.get("protocol_id")),
            expected_seeds=expected_seeds,
        )
    implementation = _scientific_implementation_sha256(v2_implementation_sha256)
    adoption = verify_adoption_receipt(
        config,
        adoption_receipt,
        v1_base=v1_base,
        v2_implementation_sha256=implementation,
    )
    split, formal, confirmation_evidence = _belief_input_lineage(
        config,
        rows,
        history_bank_sha256=history_bank_sha256,
        logit_db=logit_db,
        adoption=adoption,
        adoption_receipt=adoption_receipt,
        history_receipt=history_receipt,
        confirmation_assay_certificate=confirmation_assay_certificate,
        v1_base=v1_base,
        implementation_sha256=implementation,
    )
    _atomic_write_rows(destination, rows)
    receipt: dict[str, Any] = {
        "receipt_schema": BELIEF_CACHE_RECEIPT_SCHEMA,
        "protocol_id": config.get("protocol_id"),
        "config_sha256": _scientific_config_sha256(config),
        "scientific_implementation_sha256": implementation,
        "created_at_utc": utc_now(),
        "split": split,
        "formal": formal,
        "belief_cache_path_hint": str(destination.resolve()),
        "belief_cache_file_sha256": file_sha256(destination),
        "history_bank_sha256": history_bank_sha256,
        "logit_db_sha256": file_sha256(logit_db),
        "adoption_receipt_sha256": adoption["adoption_receipt_sha256"],
        "adoption_receipt_file_sha256": file_sha256(adoption_receipt),
        "rows": len(rows),
        "ok_rows": sum(row.get("status") == "OK" for row in rows),
        "model_failure_rows": sum(row.get("status") == "MODEL_FAILURE" for row in rows),
        **confirmation_evidence,
    }
    receipt["receipt_sha256"] = value_sha256(receipt)
    receipt_destination = (
        Path(receipt_path)
        if receipt_path is not None
        else destination.with_name(destination.name + ".receipt.json")
    )
    try:
        _atomic_write_receipt(receipt_destination, receipt)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return {**receipt, "receipt_path": str(receipt_destination)}


def read_belief_cache(paths: Sequence[str | Path] | str | Path) -> list[dict[str, Any]]:
    values = [paths] if isinstance(paths, (str, Path)) else list(paths)
    rows: list[dict[str, Any]] = []
    for value in values:
        path = Path(value)
        line_number = 0
        try:
            with _open_text(path, "rt") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ReaderError(f"non-object belief row at {path}:{line_number}")
                    rows.append(row)
        except json.JSONDecodeError as error:
            raise ReaderError(f"invalid belief-cache JSON at {path}:{line_number}") from error
        except (OSError, UnicodeError) as error:
            raise ReaderError(f"cannot read belief cache: {path}") from error
    return rows


def _read_receipt(path: str | Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ReaderError(f"cannot read belief-cache receipt: {path}") from error
    if not isinstance(value, dict):
        raise ReaderError("belief-cache receipt is not an object")
    claimed = value.get("receipt_sha256")
    payload = {key: item for key, item in value.items() if key != "receipt_sha256"}
    if claimed != value_sha256(payload):
        raise ReaderError("belief-cache receipt self-hash does not verify")
    return value


def _validate_prediction_payload(
    value: Any,
    *,
    name: str,
    expected_seeds: Sequence[int],
) -> None:
    _prediction_payload(value, name=name, expected_seeds=expected_seeds)


def _validate_raw_output_preview(value: Any) -> None:
    if (
        not isinstance(value, Mapping)
        or not isinstance(value.get("python_type"), str)
        or not value.get("python_type")
        or len(value["python_type"]) > 256
        or not isinstance(value.get("repr"), str)
        or len(value["repr"]) > 2000
        or not isinstance(value.get("repr_truncated"), bool)
        or not isinstance(value.get("structure"), Mapping)
    ):
        raise ReaderError("MODEL_OUTPUT_FAILURE raw-output preview is malformed")
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ReaderError("MODEL_OUTPUT_FAILURE raw-output preview is not JSON-safe") from error
    if len(encoded) > 8192:
        raise ReaderError("MODEL_OUTPUT_FAILURE raw-output preview is not bounded")


def _validate_belief_row_payload(
    row: Mapping[str, Any],
    *,
    protocol_id: str,
    expected_seeds: Sequence[int],
) -> None:
    if row.get("protocol_id") != protocol_id or row.get("schema_version") != BELIEF_ROW_SCHEMA:
        raise ReaderError("belief row protocol/schema identity differs")
    status = row.get("status")
    if status == "OK":
        predictions = row.get("predictions")
        if not isinstance(predictions, Mapping) or set(predictions) != set(PREDICTION_ROLES):
            raise ReaderError("OK belief row prediction registry differs")
        for name, prediction in predictions.items():
            _validate_prediction_payload(
                prediction,
                name=str(name),
                expected_seeds=expected_seeds,
            )
        if any(
            (
                predictions[name].get("family"),
                predictions[name].get("intervention"),
            )
            != role
            for name, role in PREDICTION_ROLES.items()
        ):
            raise ReaderError("OK belief row prediction role metadata differs")
        main = predictions["main_p3"]
        if row.get("main_per_seed") != main.get("per_seed"):
            raise ReaderError("belief row duplicates inconsistent main per-seed values")
        if row.get("loso_beliefs") != _loso_beliefs(main):
            raise ReaderError("belief row LOSO values differ from its main seed grid")
        if row.get("failure") is not None or row.get("reader_failure_scope") is not None:
            raise ReaderError("OK belief row contains failure metadata")
    elif status == "MODEL_FAILURE":
        failure = row.get("failure")
        if (
            not isinstance(failure, Mapping)
            or failure.get("category") != "MODEL_OUTPUT_FAILURE"
            or failure.get("scope") != READER_FAILURE_SCOPE
            or (
                failure.get("prediction_name") is not None
                and failure.get("prediction_name") not in PREDICTION_ROLES
            )
            or not isinstance(failure.get("error_type"), str)
            or not isinstance(failure.get("message"), str)
            or len(failure.get("message", "")) > 1000
            or not isinstance(failure.get("raw_output_available"), bool)
            or row.get("predictions") is not None
            or row.get("main_per_seed") is not None
            or row.get("loso_beliefs") is not None
            or row.get("reader_failure_scope") != READER_FAILURE_SCOPE
        ):
            raise ReaderError("MODEL_FAILURE belief row is malformed")
        if failure["raw_output_available"]:
            _validate_raw_output_preview(failure.get("raw_output_preview"))
        elif "raw_output_preview" in failure:
            raise ReaderError(
                "MODEL_OUTPUT_FAILURE without a returned value claims a raw-output preview"
            )
    else:
        raise ReaderError("belief row status is outside OK/MODEL_FAILURE")


def verify_belief_cache(
    config: Mapping[str, Any],
    histories: Sequence[Mapping[str, Any]],
    *,
    cache_path: str | Path,
    receipt_path: str | Path,
    history_bank_sha256: str,
    logit_db: str | Path,
    adoption_receipt: str | Path,
    history_receipt: str | Path | None = None,
    confirmation_assay_certificate: str | Path | None = None,
    v1_base: str | Path | None = None,
    v2_implementation_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify cache bytes, receipt lineage, and exact one-row-per-history closure."""

    if {history.get("split") for history in histories} == {"confirmation"} and (
        history_receipt is None or confirmation_assay_certificate is None
    ):
        raise ReaderError(
            "formal confirmation belief cache requires history receipt and PASS assay"
        )
    receipt = _read_receipt(receipt_path)
    implementation = _scientific_implementation_sha256(v2_implementation_sha256)
    adoption = verify_adoption_receipt(
        config,
        adoption_receipt,
        v1_base=v1_base,
        v2_implementation_sha256=implementation,
    )
    if not _is_sha256(history_bank_sha256):
        raise ReaderError("history_bank_sha256 is malformed")
    split, formal, confirmation_evidence = _belief_input_lineage(
        config,
        histories,
        history_bank_sha256=history_bank_sha256,
        logit_db=logit_db,
        adoption=adoption,
        adoption_receipt=adoption_receipt,
        history_receipt=history_receipt,
        confirmation_assay_certificate=confirmation_assay_certificate,
        v1_base=v1_base,
        implementation_sha256=implementation,
    )
    if formal and rows_jsonl_sha256(histories) != history_bank_sha256:
        raise ReaderError(
            "formal belief verification inputs are not the exact registered history-bank bytes"
        )
    expected = {
        "receipt_schema": BELIEF_CACHE_RECEIPT_SCHEMA,
        "protocol_id": config.get("protocol_id"),
        "config_sha256": _scientific_config_sha256(config),
        "scientific_implementation_sha256": implementation,
        "split": split,
        "formal": formal,
        "belief_cache_file_sha256": file_sha256(cache_path),
        "history_bank_sha256": history_bank_sha256,
        "logit_db_sha256": file_sha256(logit_db),
        "adoption_receipt_sha256": adoption["adoption_receipt_sha256"],
        "adoption_receipt_file_sha256": file_sha256(adoption_receipt),
        **confirmation_evidence,
    }
    if any(receipt.get(key) != wanted for key, wanted in expected.items()):
        raise ReaderError("belief-cache receipt binds another artifact lineage")
    rows = read_belief_cache(cache_path)
    expected_histories: dict[str, Mapping[str, Any]] = {}
    for history in histories:
        history_id = history.get("history_id")
        if not isinstance(history_id, str) or not history_id or history_id in expected_histories:
            raise ReaderError("history bank contains missing or duplicate history_id")
        expected_histories[history_id] = history
    if not expected_histories:
        raise ReaderError("history bank has an empty belief-cache denominator")
    expected_seeds = _required_configured_seeds(config)
    observed: dict[str, Mapping[str, Any]] = {}
    row_ids: set[str] = set()
    for row in rows:
        _validate_belief_row_payload(
            row,
            protocol_id=str(config.get("protocol_id")),
            expected_seeds=expected_seeds,
        )
        history_id = str(row.get("history_id", ""))
        if history_id in observed or history_id not in expected_histories:
            raise ReaderError("belief cache contains a duplicate or unregistered history")
        expected_row_id = _belief_row_id(str(config.get("protocol_id")), history_id)
        if row.get("belief_row_id") != expected_row_id or expected_row_id in row_ids:
            raise ReaderError("belief row identity is missing or duplicated")
        row_ids.add(expected_row_id)
        history = expected_histories[history_id]
        for field in ("panel", "split", "root_id", "dyad_id", "target"):
            if row.get(field) != history.get(field):
                raise ReaderError(f"belief row/history binding differs at {field}")
        if not math.isclose(
            float(row.get("p_green", float("nan"))),
            float(history.get("p_green", float("nan"))),
            rel_tol=0.0,
            abs_tol=0.0,
        ):
            raise ReaderError("belief row/history p_green differs")
        observed[history_id] = row
    if set(observed) != set(expected_histories):
        raise ReaderError("belief cache does not close the fixed history denominator")
    if (
        int(receipt.get("rows", -1)) != len(rows)
        or int(receipt.get("ok_rows", -1)) != sum(row["status"] == "OK" for row in rows)
        or int(receipt.get("model_failure_rows", -1))
        != sum(row["status"] == "MODEL_FAILURE" for row in rows)
    ):
        raise ReaderError("belief-cache receipt denominator summary differs from rows")
    return {
        "status": "PASS",
        "rows": len(rows),
        "ok_rows": int(receipt["ok_rows"]),
        "model_failure_rows": int(receipt["model_failure_rows"]),
        "belief_cache_file_sha256": receipt["belief_cache_file_sha256"],
        "receipt_sha256": receipt["receipt_sha256"],
    }


__all__ = [
    "BELIEF_CACHE_RECEIPT_SCHEMA",
    "BELIEF_ROW_SCHEMA",
    "CONFIRMATION_EVIDENCE_FIELDS",
    "MODEL_VISIBLE_EVENT_FIELDS",
    "PREDICTION_ROLES",
    "READER_FAILURE_SCOPE",
    "BeliefProvider",
    "FrozenAdaptedReader",
    "ModelOutputFailure",
    "ReaderError",
    "ReaderPrediction",
    "infer_belief_rows",
    "read_belief_cache",
    "validate_history_model_inputs",
    "verify_belief_cache",
    "verify_formal_confirmation_evidence",
    "write_belief_cache",
]
