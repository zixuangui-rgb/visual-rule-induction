"""Small reference CLI for qualification, training, evaluation, and scoring."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import switchdoor_three_level
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.model import Action, Color, SwitchMapping, initial_state
from switchdoor_three_level.render import render_rgb

from .config import load_config, scientific_config_sha256
from .contracts import ContractError, EventLedger, RuleBelief, TypedRule
from .environment import SpecEpisodeEnv
from .experiment_a import (
    ExperimentAArm,
    factual_event,
    registered_oracle_lengths,
    run_experiment_a_episode,
    typed_rule_flip_assay,
)
from .parser import PublicRGBParser
from .planning import choose_action
from .reader import (
    FunctionReader,
    GroundTruthScriptedReader,
    QwenLoRAReader,
    load_reader_jsonl,
    parse_reader_output,
    reader_prompt,
    system_prompt,
    train_qwen_lora,
    write_reader_jsonl,
)
from .reader_data import (
    build_public_reader_examples,
    build_public_reader_examples_for_materialized,
    validate_reader_examples,
)
from .stats import (
    deterministic_query_census,
    finite_function_census,
    full_vs_reset_root_differences,
    root_first_paired_bootstrap,
)
from .topology import (
    audit_registry,
    materialize_confirmation_root,
    materialize_root,
    registry,
)


def _emit(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tree_sha256(path: Path) -> str:
    if not path.is_dir():
        raise ContractError(f"artifact directory is missing: {path}")
    digest = hashlib.sha256()
    files = sorted(candidate for candidate in path.rglob("*") if candidate.is_file())
    if not files:
        raise ContractError(f"artifact directory is empty: {path}")
    for candidate in files:
        digest.update(str(candidate.relative_to(path)).encode("utf-8"))
        digest.update(bytes.fromhex(_sha256(candidate)))
    return digest.hexdigest()


def _canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(f"cannot load JSON artifact: {path}") from error
    if not isinstance(value, dict):
        raise ContractError(f"JSON artifact must contain one object: {path}")
    return value


def _prompt_sha256() -> str:
    return hashlib.sha256(system_prompt().encode("utf-8")).hexdigest()


def _scientific_implementation_sha256() -> str:
    """Bind the two small source trees without depending on Git cleanliness or paths."""

    roots = {
        "switchdoor_ab": Path(__file__).resolve().parent,
        "switchdoor_three_level": Path(switchdoor_three_level.__file__).resolve().parent,
    }
    digest = hashlib.sha256()
    files_found = 0
    for label, root in sorted(roots.items()):
        for candidate in sorted(root.rglob("*.py")):
            files_found += 1
            digest.update(f"{label}/{candidate.relative_to(root)}".encode())
            digest.update(bytes.fromhex(_sha256(candidate)))
    digest.update(b"switchdoor_three_level/config/experiment.json")
    digest.update(bytes.fromhex(_canonical_json_sha256(load_environment_config())))
    if files_found == 0:
        raise ContractError("scientific implementation source tree is empty")
    return digest.hexdigest()


def _training_implementation_sha256() -> str:
    """Bind data construction and LoRA optimization without coupling later scorer edits."""

    package = Path(__file__).resolve().parent
    main_files = (
        "config.py",
        "contracts.py",
        "environment.py",
        "experiment_a.py",
        "parser.py",
        "planning.py",
        "reader.py",
        "reader_data.py",
        "topology.py",
    )
    digest = hashlib.sha256()
    for filename in main_files:
        candidate = package / filename
        digest.update(f"switchdoor_ab/{filename}".encode())
        digest.update(bytes.fromhex(_sha256(candidate)))
    environment_root = Path(switchdoor_three_level.__file__).resolve().parent
    for candidate in sorted(environment_root.rglob("*.py")):
        digest.update(f"switchdoor_three_level/{candidate.relative_to(environment_root)}".encode())
        digest.update(bytes.fromhex(_sha256(candidate)))
    digest.update(b"switchdoor_three_level/config/experiment.json")
    digest.update(bytes.fromhex(_canonical_json_sha256(load_environment_config())))
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def _release_accelerator_cache() -> None:
    """Release one seed before loading the next; this is an environment adaptation."""

    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise ContractError(f"invalid JSONL line {line_number}: {path}") from error
        if not isinstance(value, dict):
            raise ContractError(f"JSONL line {line_number} is not an object")
        rows.append(value)
    if not rows:
        raise ContractError(f"JSONL is empty: {path}")
    return rows


def command_audit_config(_args: argparse.Namespace) -> None:
    config = load_config()
    _emit(
        {
            "status": "SCIENTIFIC_CONFIG_VALID",
            "protocol_family_id": config["protocol_family_id"],
            "scientific_config_sha256": scientific_config_sha256(),
        }
    )


def command_audit_topology(args: argparse.Namespace) -> None:
    report = audit_registry(exhaustive_d4=args.exhaustive_d4)
    report["scientific_config_sha256"] = scientific_config_sha256()
    _emit(report)


def _reader_prompt_signature(events: Sequence[Any]) -> str:
    return hashlib.sha256(reader_prompt(events).encode("utf-8")).hexdigest()


def _registered_reader_examples(split: str) -> list[Any]:
    config = load_config()
    roots = registry(split)
    if split == "confirmation":
        examples = [
            example
            for root in roots
            for example in build_public_reader_examples_for_materialized(
                materialize_confirmation_root(root)
            )
        ]
    else:
        examples = build_public_reader_examples(
            roots,
            split,
            d4_seed=int(
                config["shared_scientific_contract"]["randomization"]["split_assignment_seed"]
            ),
        )
    validate_reader_examples(
        examples,
        expected_root_ids={root.root_id for root in roots},
        expected_split=split,
    )
    return examples


def command_audit_reader_signatures(_args: argparse.Namespace) -> None:
    """Prove the finite assay domain and replay every unique formal call."""

    config = load_config()
    expected = config["protocols"]["A"]["reader_prompt_signature_census"]
    schedule = config["protocols"]["A"]["reader_query_schedule"]
    signatures_by_split: dict[str, set[str]] = {}
    view_counts_by_split: dict[str, dict[str, int]] = {}
    pair_counts_by_split: dict[str, int] = {}
    roots_by_split = {
        split: {root.root_id: root for root in registry(split)}
        for split in ("train", "development", "confirmation")
    }
    representative_cases_by_split: dict[str, dict[str, tuple[str, SwitchMapping]]] = {}
    formal_expected_by_split: dict[str, set[str]] = {}
    for split in ("train", "development", "confirmation"):
        examples = _registered_reader_examples(split)
        by_view: dict[str, set[str]] = defaultdict(set)
        by_root: dict[str, dict[str, str]] = defaultdict(dict)
        representatives: dict[str, tuple[str, SwitchMapping]] = {}
        for example in examples:
            signature = _reader_prompt_signature(example.events)
            by_view[example.view_id].add(signature)
            by_root[example.root_id][example.view_id] = signature
            if example.view_id == "same_color_informative":
                representatives.setdefault(signature, (example.root_id, SwitchMapping.SAME_COLOR))
            elif example.view_id == "cross_color_informative":
                representatives.setdefault(signature, (example.root_id, SwitchMapping.CROSS_COLOR))
        signatures_by_split[split] = set().union(*by_view.values())
        view_counts_by_split[split] = {view: len(by_view[view]) for view in sorted(by_view)}
        pair_counts_by_split[split] = len(
            {
                (
                    views["same_color_informative"],
                    views["cross_color_informative"],
                )
                for views in by_root.values()
            }
        )
        formal_expected = (
            by_view["pre_evidence_unknown"]
            | by_view["same_color_informative"]
            | by_view["cross_color_informative"]
        )
        if len(formal_expected) != schedule["formal_episode_unique_prompt_signatures_per_split"]:
            raise ContractError("Reader formal prompt-signature registration differs")
        if len(representatives) != len(formal_expected) - 1:
            raise ContractError("Reader formal-call representatives are incomplete")
        representative_cases_by_split[split] = representatives
        formal_expected_by_split[split] = formal_expected
    overlaps = {
        "train_development_overlap": len(
            signatures_by_split["train"] & signatures_by_split["development"]
        ),
        "train_confirmation_overlap": len(
            signatures_by_split["train"] & signatures_by_split["confirmation"]
        ),
        "development_confirmation_overlap": len(
            signatures_by_split["development"] & signatures_by_split["confirmation"]
        ),
    }
    if any(
        len(signatures) != expected["unique_prompt_signatures_per_split"]
        for signatures in signatures_by_split.values()
    ):
        raise ContractError("Reader unique prompt-signature count differs from registration")
    if any(
        counts != expected["unique_prompt_signatures_by_view"]
        for counts in view_counts_by_split.values()
    ):
        raise ContractError("Reader view-specific prompt-signature census differs")
    if any(
        count != expected["unique_history_swap_pairs"] for count in pair_counts_by_split.values()
    ):
        raise ContractError("Reader History Swap signature-pair census differs")
    if any(overlaps[key] != expected[key] for key in overlaps):
        raise ContractError("Reader prompt-signature cross-split overlap differs")

    formal_signatures_by_split: dict[str, set[str]] = {}
    replayed_cells_by_split: dict[str, int] = {}
    registered_cells_by_split: dict[str, int] = {}
    registered_calls_by_split: dict[str, int] = {}
    for split in ("train", "development", "confirmation"):
        d4_seed = int(
            config["shared_scientific_contract"]["randomization"][
                "confirmation_d4_seed" if split == "confirmation" else "split_assignment_seed"
            ]
        )
        formal_signatures: set[str] = set()
        replayed_cells = 0
        for expected_signature, (root_id, mapping) in sorted(
            representative_cases_by_split[split].items()
        ):
            root = roots_by_split[split][root_id]
            materialized = _materialized(split, root, d4_seed)
            specs = tuple(level.spec for level in materialized.levels)
            for arm in (ExperimentAArm.FULL_CARRY, ExperimentAArm.LEVEL_RESET):
                recorded_events: list[tuple[Any, ...]] = []
                scripted = GroundTruthScriptedReader()

                def record(
                    events: Sequence[Any],
                    *,
                    sink: list[tuple[Any, ...]] = recorded_events,
                    delegate: GroundTruthScriptedReader = scripted,
                ) -> str:
                    sink.append(tuple(events))
                    return delegate.generate(events)

                result = run_experiment_a_episode(
                    root_id=root.root_id,
                    specs=specs,
                    mapping=mapping,
                    model_seed=0,
                    arm=arm,
                    reader=FunctionReader(record),
                )
                observed_signatures = {
                    _reader_prompt_signature(events) for events in recorded_events
                }
                if not result.completed_all_levels:
                    raise ContractError("formal Reader-call audit failed its scripted control")
                if (
                    len(recorded_events) != schedule["formal_episode_calls_per_learned_arm_cell"]
                    or len(result.reader_calls) != len(recorded_events)
                    or recorded_events[0]
                    or not recorded_events[1]
                    or not recorded_events[1][-1].informative
                    or expected_signature not in observed_signatures
                    or not observed_signatures <= formal_expected_by_split[split]
                    or any(not call.point.startswith("L1:") for call in result.reader_calls)
                ):
                    raise ContractError("formal Reader query schedule differs from registration")
                formal_signatures.update(observed_signatures)
                replayed_cells += 1
        if formal_signatures != formal_expected_by_split[split]:
            raise ContractError("formal Reader prompt-signature count differs from registration")
        if not formal_signatures <= signatures_by_split["train"]:
            raise ContractError("formal Reader call falls outside the train-seen prompt domain")
        formal_signatures_by_split[split] = formal_signatures
        replayed_cells_by_split[split] = replayed_cells
        registered_seed_count = len(config["shared_scientific_contract"]["model_seeds"])
        registered_cells = (
            len(roots_by_split[split])
            * len(tuple(SwitchMapping))
            * len((ExperimentAArm.FULL_CARRY, ExperimentAArm.LEVEL_RESET))
            * registered_seed_count
        )
        registered_cells_by_split[split] = registered_cells
        registered_calls_by_split[split] = (
            registered_cells * schedule["formal_episode_calls_per_learned_arm_cell"]
        )
    _emit(
        {
            "status": "READER_PROMPT_SIGNATURE_CENSUS_VALID",
            "formal_scope": config["protocols"]["A"]["reader_evaluation_scope"],
            "unique_signatures_by_split": {
                split: len(signatures) for split, signatures in signatures_by_split.items()
            },
            "unique_signatures_by_view_and_split": view_counts_by_split,
            "unique_history_swap_pairs_by_split": pair_counts_by_split,
            "formal_episode_unique_signatures_by_split": {
                split: len(signatures) for split, signatures in formal_signatures_by_split.items()
            },
            "formal_episode_registered_cells_by_split": registered_cells_by_split,
            "formal_episode_registered_calls_by_split": registered_calls_by_split,
            "formal_episode_registered_model_seeds": len(
                config["shared_scientific_contract"]["model_seeds"]
            ),
            "formal_runner_replayed_representative_cells_by_split": replayed_cells_by_split,
            "formal_episode_query_levels": schedule["levels"],
            "formal_episode_signatures_subset_of_train": all(
                signatures <= signatures_by_split["train"]
                for signatures in formal_signatures_by_split.values()
            ),
            **overlaps,
            "sampling_interval": None,
            "scientific_config_sha256": scientific_config_sha256(),
        }
    )


def command_prepare_a(args: argparse.Namespace) -> None:
    if args.split not in {"train", "development"}:
        raise ContractError("Reader target preparation is restricted to train/development")
    config = load_config()
    roots = registry(args.split)
    d4_seed = int(config["shared_scientific_contract"]["randomization"]["split_assignment_seed"])
    examples = build_public_reader_examples(roots, args.split, d4_seed=d4_seed)
    validate_reader_examples(
        examples,
        expected_root_ids={root.root_id for root in roots},
        expected_split=args.split,
    )
    output = Path(args.output)
    digest = write_reader_jsonl(output, examples)
    _emit(
        {
            "status": "READER_DATA_PREPARED",
            "split": args.split,
            "roots": len(roots),
            "examples": len(examples),
            "output": str(output),
            "sha256": digest,
            "scientific_config_sha256": scientific_config_sha256(),
        }
    )


def _validate_reader_data_against_registered_generator(
    examples: Sequence[Any],
    *,
    split: str,
) -> None:
    """Require exact ordered pixels-to-events output, not merely plausible labels."""

    config = load_config()
    roots = registry(split)
    expected = build_public_reader_examples(
        roots,
        split,
        d4_seed=int(config["shared_scientific_contract"]["randomization"]["split_assignment_seed"]),
    )
    observed_rows = [example.to_json() for example in examples]
    expected_rows = [example.to_json() for example in expected]
    if observed_rows != expected_rows:
        raise ContractError(
            "Reader JSONL differs from the exact registered public-RGB generator output/order"
        )


def command_train_a(args: argparse.Namespace) -> None:
    config = load_config()
    recipe = config["protocols"]["A"]["training_recipe"]
    examples = load_reader_jsonl(args.train_jsonl, expected_split="train")
    expected_roots = {root.root_id for root in registry("train")}
    validate_reader_examples(
        examples,
        expected_root_ids=expected_roots,
        expected_split="train",
    )
    _validate_reader_data_against_registered_generator(examples, split="train")
    destination = Path(args.output)
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ContractError("Reader training output must be a new or empty directory")
    runtime_model_source = args.model_source or recipe["base_model_id"]
    base_model_identity = args.base_model_identity or recipe["base_model_id"]
    receipts: dict[str, Any] = {}
    for seed in config["shared_scientific_contract"]["model_seeds"]:
        output = destination / f"seed_{seed}"
        receipts[str(seed)] = train_qwen_lora(
            train_examples=examples,
            output_dir=output,
            model_name=runtime_model_source,
            seed=int(seed),
            lora_rank=int(recipe["lora_rank"]),
            lora_alpha=int(recipe["lora_alpha"]),
            lora_dropout=float(recipe["lora_dropout"]),
            target_modules=tuple(recipe["lora_target_modules"]),
            epochs=int(recipe["epochs"]),
            batch_size=int(recipe["micro_batch_size"]),
            gradient_accumulation_steps=int(recipe["gradient_accumulation_steps"]),
            learning_rate=float(recipe["learning_rate"]),
            weight_decay=float(recipe["weight_decay"]),
            gradient_clip=float(recipe["gradient_clip"]),
            max_length=int(recipe["max_sequence_length"]),
            device=args.device,
        )
        _release_accelerator_cache()
    adapter_hashes = {
        str(seed): _tree_sha256(destination / f"seed_{seed}")
        for seed in config["shared_scientific_contract"]["model_seeds"]
    }
    manifest = {
        "status": "READER_LORA_TRAINING_COMPLETE",
        "protocol_id": config["protocols"]["A"]["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "train_jsonl": str(Path(args.train_jsonl)),
        "train_jsonl_sha256": _sha256(Path(args.train_jsonl)),
        "train_roots": len(expected_roots),
        "train_examples": len(examples),
        "base_model_identity": base_model_identity,
        "runtime_model_source_record": runtime_model_source,
        "prompt_sha256": _prompt_sha256(),
        "training_implementation_sha256": _training_implementation_sha256(),
        "training_recipe": recipe,
        "adapter_tree_sha256_by_seed": adapter_hashes,
        "receipts": receipts,
    }
    manifest_path = destination / "training_manifest.json"
    _write_json(manifest_path, manifest)
    _emit(
        {
            **manifest,
            "training_manifest": str(manifest_path),
            "training_manifest_sha256": _sha256(manifest_path),
        }
    )


def _validate_training_manifest(
    adapter_root: Path,
    *,
    base_model_identity: str,
) -> dict[str, Any]:
    """Bind formal evaluation to the exact registered LoRA training output."""

    config = load_config()
    manifest_path = adapter_root / "training_manifest.json"
    manifest = _read_json(manifest_path)
    expected_seeds = [int(seed) for seed in config["shared_scientific_contract"]["model_seeds"]]
    checks = {
        "status": "READER_LORA_TRAINING_COMPLETE",
        "protocol_id": config["protocols"]["A"]["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "train_roots": len(registry("train")),
        "train_examples": len(registry("train")) * 4,
        "base_model_identity": base_model_identity,
        "prompt_sha256": _prompt_sha256(),
        "training_implementation_sha256": _training_implementation_sha256(),
        "training_recipe": config["protocols"]["A"]["training_recipe"],
    }
    for field, expected in checks.items():
        if manifest.get(field) != expected:
            raise ContractError(f"Reader training manifest binding mismatch: {field}")
    receipts = manifest.get("receipts")
    hashes = manifest.get("adapter_tree_sha256_by_seed")
    if not isinstance(receipts, dict) or set(receipts) != {str(seed) for seed in expected_seeds}:
        raise ContractError("Reader training manifest has the wrong receipt seeds")
    if not isinstance(hashes, dict) or set(hashes) != {str(seed) for seed in expected_seeds}:
        raise ContractError("Reader training manifest has the wrong adapter hash seeds")
    recipe = config["protocols"]["A"]["training_recipe"]
    for seed in expected_seeds:
        adapter = adapter_root / f"seed_{seed}"
        receipt = receipts[str(seed)]
        if not isinstance(receipt, dict):
            raise ContractError("Reader training receipt must be an object")
        if receipt.get("model_name") != manifest.get("runtime_model_source_record"):
            raise ContractError(f"seed {seed} training model source differs from the manifest")
        receipt_path = adapter / "training_receipt.json"
        if _read_json(receipt_path) != receipt:
            raise ContractError(f"seed {seed} training receipt differs from the manifest")
        expected_receipt_fields = {
            "schema": "switchdoor-ab-reader-lora-v1",
            "seed": seed,
            "train_roots": len(registry("train")),
            "train_examples": len(registry("train")) * 4,
            "epochs": recipe["epochs"],
            "micro_batch_size": recipe["micro_batch_size"],
            "gradient_accumulation_steps": recipe["gradient_accumulation_steps"],
            "learning_rate": recipe["learning_rate"],
            "optimizer": recipe["optimizer"],
            "weight_decay": recipe["weight_decay"],
            "lr_scheduler": recipe["lr_scheduler"],
            "gradient_clip": recipe["gradient_clip"],
            "max_sequence_length": recipe["max_sequence_length"],
            "lora": {
                "rank": recipe["lora_rank"],
                "alpha": recipe["lora_alpha"],
                "dropout": recipe["lora_dropout"],
                "target_modules": recipe["lora_target_modules"],
            },
        }
        for field, expected in expected_receipt_fields.items():
            if receipt.get(field) != expected:
                raise ContractError(f"seed {seed} training receipt mismatch: {field}")
        trainable_count = receipt.get("trainable_parameter_count")
        resolved_modules = receipt.get("resolved_lora_module_names")
        if (
            isinstance(trainable_count, bool)
            or not isinstance(trainable_count, int)
            or trainable_count <= 0
            or not isinstance(resolved_modules, list)
            or not resolved_modules
            or any(not isinstance(name, str) or not name for name in resolved_modules)
        ):
            raise ContractError(f"seed {seed} training receipt lacks resolved LoRA scope")
        resolved_targets = {name.rsplit(".", maxsplit=1)[-1] for name in resolved_modules}
        registered_targets = set(recipe["lora_target_modules"])
        if not resolved_targets <= registered_targets or resolved_targets != registered_targets:
            raise ContractError(f"seed {seed} resolved LoRA modules differ from registration")
        files = receipt.get("files_sha256")
        if not isinstance(files, dict) or not files:
            raise ContractError(f"seed {seed} training receipt lacks artifact hashes")
        for filename, expected_hash in files.items():
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise ContractError(f"seed {seed} receipt has an unsafe artifact name")
            candidate = adapter / filename
            if _sha256(candidate) != expected_hash:
                raise ContractError(f"seed {seed} adapter artifact hash mismatch: {filename}")
        if _tree_sha256(adapter) != hashes[str(seed)]:
            raise ContractError(f"seed {seed} adapter tree differs from training manifest")
    return manifest


def command_freeze_a(args: argparse.Namespace) -> None:
    """Create the immutable scientific binding required before confirmation."""

    output = Path(args.output)
    if output.exists():
        raise ContractError("freeze manifest output already exists and may not be overwritten")
    config = load_config()
    adapter_root = Path(args.adapter_root)
    base_model_identity = (
        args.base_model_identity or config["protocols"]["A"]["training_recipe"]["base_model_id"]
    )
    if "@" not in base_model_identity and not base_model_identity.startswith("sha256:"):
        raise ContractError(
            "formal freeze requires an immutable base identity such as model@revision or sha256:..."
        )
    training_manifest = _validate_training_manifest(
        adapter_root,
        base_model_identity=base_model_identity,
    )
    train_jsonl = Path(args.train_jsonl)
    if _sha256(train_jsonl) != training_manifest.get("train_jsonl_sha256"):
        raise ContractError("freeze training JSONL differs from the registered training manifest")
    train_examples = load_reader_jsonl(train_jsonl, expected_split="train")
    validate_reader_examples(
        train_examples,
        expected_root_ids={root.root_id for root in registry("train")},
        expected_split="train",
    )
    _validate_reader_data_against_registered_generator(train_examples, split="train")
    topology_audit = audit_registry(exhaustive_d4=True)
    bindings = {
        "protocol_id": config["protocols"]["A"]["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "scientific_implementation_sha256": _scientific_implementation_sha256(),
        "prompt_sha256": _prompt_sha256(),
        "reader_output_schema": [
            "mapping",
            "supporting_event_ids",
            "contradicting_event_ids",
        ],
        "base_model_identity": base_model_identity,
        "training_manifest_sha256": _sha256(adapter_root / "training_manifest.json"),
        "train_jsonl_sha256": _sha256(train_jsonl),
        "adapter_tree_sha256_by_seed": training_manifest["adapter_tree_sha256_by_seed"],
        "topology_audit_sha256": _canonical_json_sha256(topology_audit),
        "registered_confirmation_roots": len(registry("confirmation")),
        "registered_confirmation_rows": (
            len(registry("confirmation"))
            * len(SwitchMapping)
            * len(config["shared_scientific_contract"]["model_seeds"])
            * len(ExperimentAArm)
        ),
        "confirmation_runs": 1,
    }
    manifest = {
        "schema": "switchdoor-ab-confirmation-freeze-v1",
        "status": "CONFIRMATION_FROZEN_NOT_YET_CONSUMED",
        "freeze_id": _canonical_json_sha256(bindings),
        "created_at_utc": datetime.now(UTC).isoformat(),
        "bindings": bindings,
    }
    _write_json(output, manifest)
    _emit({**manifest, "freeze_manifest": str(output), "freeze_manifest_sha256": _sha256(output)})


def _validate_freeze_manifest(
    path: Path,
    *,
    adapter_root: Path,
    base_model_identity: str,
    allow_consumed: bool = False,
) -> dict[str, Any]:
    manifest = _read_json(path)
    if manifest.get("schema") != "switchdoor-ab-confirmation-freeze-v1":
        raise ContractError("confirmation freeze manifest schema changed")
    if manifest.get("status") != "CONFIRMATION_FROZEN_NOT_YET_CONSUMED":
        raise ContractError("confirmation freeze manifest is not eligible for use")
    bindings = manifest.get("bindings")
    if not isinstance(bindings, dict):
        raise ContractError("confirmation freeze manifest lacks bindings")
    if manifest.get("freeze_id") != _canonical_json_sha256(bindings):
        raise ContractError("confirmation freeze ID does not match its bindings")
    current = {
        "scientific_config_sha256": scientific_config_sha256(),
        "scientific_implementation_sha256": _scientific_implementation_sha256(),
        "prompt_sha256": _prompt_sha256(),
        "base_model_identity": base_model_identity,
        "training_manifest_sha256": _sha256(adapter_root / "training_manifest.json"),
    }
    for field, expected in current.items():
        if bindings.get(field) != expected:
            raise ContractError(f"confirmation freeze binding mismatch: {field}")
    if bindings.get("topology_audit_sha256") != _canonical_json_sha256(
        audit_registry(exhaustive_d4=True)
    ):
        raise ContractError("confirmation topology audit differs from the frozen binding")
    training_manifest = _validate_training_manifest(
        adapter_root,
        base_model_identity=base_model_identity,
    )
    if bindings.get("adapter_tree_sha256_by_seed") != training_manifest.get(
        "adapter_tree_sha256_by_seed"
    ):
        raise ContractError("confirmation adapter hashes differ from the frozen binding")
    for candidate in path.parent.glob("*.confirmation_receipt.json"):
        receipt = _read_json(candidate)
        if receipt.get("freeze_id") == manifest.get("freeze_id") and not allow_consumed:
            raise ContractError(f"this confirmation freeze was already consumed: {candidate}")
    return manifest


def _materialized(split: str, root: Any, d4_seed: int) -> Any:
    return (
        materialize_confirmation_root(root)
        if split == "confirmation"
        else materialize_root(root, d4_seed=d4_seed)
    )


def command_smoke_a(args: argparse.Namespace) -> None:
    config = load_config()
    d4_seed = int(config["shared_scientific_contract"]["randomization"]["split_assignment_seed"])
    development_roots = registry("development")
    if not 1 <= args.roots <= len(development_roots):
        raise ContractError(f"smoke-a roots must be between 1 and {len(development_roots)}")
    roots = development_roots[: args.roots]
    rows: list[dict[str, Any]] = []
    for root in roots:
        materialized = _materialized("development", root, d4_seed)
        specs = tuple(level.spec for level in materialized.levels)
        for mapping in SwitchMapping:
            for arm in ExperimentAArm:
                result = run_experiment_a_episode(
                    root_id=root.root_id,
                    specs=specs,
                    mapping=mapping,
                    model_seed=0,
                    arm=arm,
                    reader=None
                    if arm is ExperimentAArm.ORACLE_RULE
                    else GroundTruthScriptedReader(),
                )
                row = result.to_json()
                row["transforms"] = list(materialized.transforms)
                row["reader_kind"] = "scripted_readiness_control"
                rows.append(row)
    summary = {
        "status": "SCRIPTED_READINESS_SMOKE_COMPLETE",
        "formal_model_result": False,
        "roots": len(roots),
        "registered_cells": len(rows),
        "completed_cells": sum(bool(row["completed_all_levels"]) for row in rows),
    }
    if args.output:
        output = Path(args.output)
        _write_jsonl(output, rows)
        summary["rows"] = str(output)
        summary["rows_sha256"] = _sha256(output)
    _emit(summary)


def _evaluate_reader_examples(reader: Any, examples: Sequence[Any]) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for example in examples:
        raw: str | None = None
        try:
            raw = reader.generate(example.events)
            proposal = parse_reader_output(raw)
            belief = RuleBelief()
            verification = belief.apply(proposal, example.events)
            exact = (
                verification.accepted
                and proposal == example.target
                and belief.mapping is example.target.mapping
            )
            rows[example.view_id] = {
                "expected_mapping": example.target.mapping.value,
                "raw_output": raw,
                "parsed_mapping": proposal.mapping.value,
                "accepted": verification.accepted,
                "verification": verification.reason,
                "exact": exact,
            }
        except Exception as error:  # noqa: BLE001 - fixed-denominator model failure
            kind = (
                "reader_timeout"
                if type(error).__name__ == "ReaderTimeoutError"
                else f"reader_failure:{type(error).__name__}"
            )
            rows[example.view_id] = {
                "expected_mapping": example.target.mapping.value,
                "raw_output": raw,
                "parsed_mapping": None,
                "accepted": False,
                "verification": kind,
                "exact": False,
            }
    return rows


def _validate_reader_assay_record(record: Mapping[str, Any], example: Any) -> None:
    if set(record) != {
        "expected_mapping",
        "raw_output",
        "parsed_mapping",
        "accepted",
        "verification",
        "exact",
    }:
        raise ContractError("Experiment A Reader assay row fields differ")
    if record["expected_mapping"] != example.target.mapping.value:
        raise ContractError("Experiment A Reader assay expected mapping differs")
    raw = record["raw_output"]
    if raw is None:
        if (
            record["parsed_mapping"] is not None
            or record["accepted"] is not False
            or record["exact"] is not False
            or not str(record["verification"]).startswith("reader_")
        ):
            raise ContractError("Experiment A failed Reader assay row is inconsistent")
        return
    if not isinstance(raw, str):
        raise ContractError("Experiment A Reader assay raw output must be string or null")
    try:
        proposal = parse_reader_output(raw)
        belief = RuleBelief()
        verification = belief.apply(proposal, example.events)
        expected = {
            "parsed_mapping": proposal.mapping.value,
            "accepted": verification.accepted,
            "verification": verification.reason,
            "exact": (
                verification.accepted
                and proposal == example.target
                and belief.mapping is example.target.mapping
            ),
        }
    except Exception as error:  # noqa: BLE001 - audit the recorded model failure
        expected = {
            "parsed_mapping": None,
            "accepted": False,
            "verification": f"reader_failure:{type(error).__name__}",
            "exact": False,
        }
    if any(record[field] != expected[field] for field in expected):
        raise ContractError("Experiment A Reader assay score differs from raw output")


def _history_branch_from_prefix(record: Mapping[str, Any], expected: TypedRule) -> dict[str, Any]:
    return {
        "raw_output": record["raw_output"],
        "parsed_mapping": record["parsed_mapping"],
        "verification": record["verification"],
        "pass": bool(record["accepted"] and record["parsed_mapping"] == expected.value),
    }


def command_run_a(args: argparse.Namespace) -> None:
    if args.split not in {"development", "confirmation"}:
        raise ContractError("learned Experiment A runner supports development/confirmation")
    config = load_config()
    shared = config["shared_scientific_contract"]
    d4_seed = int(
        shared["randomization"][
            "confirmation_d4_seed" if args.split == "confirmation" else "split_assignment_seed"
        ]
    )
    run_order_seed = int(shared["randomization"]["arm_run_order_seed"])
    recipe = config["protocols"]["A"]["training_recipe"]
    output = Path(args.output)
    assays_path = output.with_suffix(".assays.json")
    if output.exists() or assays_path.exists():
        raise ContractError("Experiment A output paths already exist and may not be overwritten")
    adapter_root = Path(args.adapter_root)
    runtime_model_source = args.model_source or recipe["base_model_id"]
    base_model_identity = args.base_model_identity or recipe["base_model_id"]
    _validate_training_manifest(
        adapter_root,
        base_model_identity=base_model_identity,
    )
    config_identity = scientific_config_sha256()
    implementation_identity = _scientific_implementation_sha256()
    prompt_identity = _prompt_sha256()
    training_manifest_identity = _sha256(adapter_root / "training_manifest.json")
    render_config = load_environment_config()["render"]
    freeze: dict[str, Any] | None = None
    freeze_path: Path | None = None
    if args.split == "confirmation":
        if not args.freeze_manifest:
            raise ContractError("confirmation requires --freeze-manifest")
        freeze_path = Path(args.freeze_manifest)
        freeze = _validate_freeze_manifest(
            freeze_path,
            adapter_root=adapter_root,
            base_model_identity=base_model_identity,
        )
    elif args.freeze_manifest:
        raise ContractError("development must run before, not through, a confirmation freeze")

    rows: list[dict[str, Any]] = []
    assays: dict[str, Any] = {
        "schema": "switchdoor-ab-experiment-a-assays-v1",
        "split": args.split,
        "scientific_config_sha256": config_identity,
        "prompt_sha256": prompt_identity,
        "freeze_id": None if freeze is None else freeze["freeze_id"],
        "reader_prefix_by_seed_root": {},
        "history_swap_by_seed_root": {},
        "typed_rule_flip_by_root": {},
    }
    assay_prompt_queries_by_seed: dict[str, int] = {}
    for seed in shared["model_seeds"]:
        adapter = adapter_root / f"seed_{seed}"
        adapter_identity = _tree_sha256(adapter)
        reader = QwenLoRAReader.load(
            model_name=runtime_model_source,
            adapter_dir=adapter,
            device=args.device,
            max_new_tokens=int(config["protocols"]["A"]["reader_decoding"]["max_new_tokens"]),
            wall_clock_timeout_seconds=float(
                config["protocols"]["A"]["reader_decoding"]["wall_clock_timeout_seconds"]
            ),
        )
        assays["reader_prefix_by_seed_root"][str(seed)] = {}
        assays["history_swap_by_seed_root"][str(seed)] = {}
        prefix_cache: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        for root in registry(args.split):
            materialized = _materialized(args.split, root, d4_seed)
            specs = tuple(level.spec for level in materialized.levels)
            reader_examples = build_public_reader_examples_for_materialized(materialized)
            validate_reader_examples(
                reader_examples,
                expected_root_ids={root.root_id},
                expected_split=args.split,
            )
            root_prefix: dict[str, Any] = {}
            for example in reader_examples:
                signature = _reader_prompt_signature(example.events)
                target = example.target.to_dict()
                cached = prefix_cache.get(signature)
                if cached is None:
                    record = _evaluate_reader_examples(reader, (example,))[example.view_id]
                    prefix_cache[signature] = (target, record)
                else:
                    cached_target, record = cached
                    if cached_target != target:
                        raise ContractError(
                            "one model-visible Reader prompt has conflicting registered targets"
                        )
                root_prefix[example.view_id] = dict(record)
            assays["reader_prefix_by_seed_root"][str(seed)][root.root_id] = root_prefix

            history = {
                "same_history": _history_branch_from_prefix(
                    root_prefix["same_color_informative"], TypedRule.SAME_COLOR
                ),
                "cross_history": _history_branch_from_prefix(
                    root_prefix["cross_color_informative"], TypedRule.CROSS_COLOR
                ),
            }
            history["directional_flip"] = bool(
                history["same_history"]["pass"] and history["cross_history"]["pass"]
            )
            history["fixed_l2_start_rgb_sha256"] = hashlib.sha256(
                render_rgb(
                    specs[1],
                    initial_state(specs[1]),
                    render_config,
                )
            ).hexdigest()
            history["fixed_request_prompt_sha256"] = prompt_identity
            assays["history_swap_by_seed_root"][str(seed)][root.root_id] = history
            assays["typed_rule_flip_by_root"].setdefault(
                root.root_id,
                {
                    "L2": typed_rule_flip_assay(specs[1]),
                    "L3": typed_rule_flip_assay(specs[2]),
                },
            )
            cells = [(mapping, arm) for mapping in SwitchMapping for arm in ExperimentAArm]
            random.Random(f"{run_order_seed}:{root.root_id}:{seed}").shuffle(cells)
            for mapping, arm in cells:
                result = run_experiment_a_episode(
                    root_id=root.root_id,
                    specs=specs,
                    mapping=mapping,
                    model_seed=int(seed),
                    arm=arm,
                    reader=None if arm is ExperimentAArm.ORACLE_RULE else reader,
                    action_cap_multiplier=float(shared["action_cap"]["multiplier"]),
                )
                row = result.to_json()
                row.update(
                    {
                        "split": args.split,
                        "transforms": list(materialized.transforms),
                        "scientific_config_sha256": config_identity,
                        "scientific_implementation_sha256": implementation_identity,
                        "prompt_sha256": prompt_identity,
                        "adapter_tree_sha256": adapter_identity,
                        "training_manifest_sha256": training_manifest_identity,
                        "base_model_identity": base_model_identity,
                        "runtime_model_source_record": runtime_model_source,
                        "freeze_id": None if freeze is None else freeze["freeze_id"],
                    }
                )
                rows.append(row)
        expected_queries = int(
            config["protocols"]["A"]["reader_prompt_signature_census"][
                "unique_prompt_signatures_per_split"
            ]
        )
        if len(prefix_cache) != expected_queries:
            raise ContractError("run-a Reader assay prompt census differs from registration")
        assay_prompt_queries_by_seed[str(seed)] = len(prefix_cache)
        del reader
        _release_accelerator_cache()
    _verify_a_denominator(rows, args.split)
    _write_jsonl(output, rows)
    _write_json(assays_path, assays)
    summary = {
        "status": "EXPERIMENT_A_ROWS_COMPLETE",
        "split": args.split,
        "rows": str(output),
        "rows_count": len(rows),
        "rows_sha256": _sha256(output),
        "assays": str(assays_path),
        "assays_sha256": _sha256(assays_path),
        "freeze_id": None if freeze is None else freeze["freeze_id"],
        "training_manifest_sha256": training_manifest_identity,
        "reader_assay_unique_prompt_queries_by_seed": assay_prompt_queries_by_seed,
    }
    if freeze is not None:
        assert freeze_path is not None
        receipt_path = freeze_path.with_suffix(".confirmation_receipt.json")
        receipt = {
            "schema": "switchdoor-ab-confirmation-receipt-v1",
            "status": "CONFIRMATION_COMPLETE",
            "freeze_id": freeze["freeze_id"],
            "completed_at_utc": datetime.now(UTC).isoformat(),
            "rows_count": len(rows),
            "rows_sha256": summary["rows_sha256"],
            "assays_sha256": summary["assays_sha256"],
            "confirmation_run_id": _canonical_json_sha256(
                {
                    "freeze_id": freeze["freeze_id"],
                    "rows_sha256": summary["rows_sha256"],
                    "assays_sha256": summary["assays_sha256"],
                }
            ),
        }
        _write_json(receipt_path, receipt)
        summary["confirmation_receipt"] = str(receipt_path)
        summary["confirmation_run_id"] = receipt["confirmation_run_id"]
    _emit(summary)


def _replay_recorded_reader_call(
    call: Mapping[str, Any],
    ledger: EventLedger,
    belief: RuleBelief,
    *,
    expected_point: str,
) -> None:
    fields = {
        "point",
        "raw_output",
        "parsed_mapping",
        "accepted",
        "reason",
        "belief_before",
        "belief_after",
    }
    if set(call) != fields or call["point"] != expected_point:
        raise ContractError("Experiment A Reader call schema/point differs on replay")
    if call["belief_before"] != belief.mapping.value:
        raise ContractError("Experiment A Reader call belief-before differs on replay")
    raw = call["raw_output"]
    if raw is not None and not isinstance(raw, str):
        raise ContractError("Experiment A Reader raw output must be string or null")
    if raw is None:
        reason = call["reason"]
        if (
            call["parsed_mapping"] is not None
            or call["accepted"] is not False
            or not isinstance(reason, str)
            or not (reason == "reader_timeout" or reason.startswith("reader_failure:"))
        ):
            raise ContractError("Experiment A failed Reader call is inconsistent")
        belief.rejected_updates += 1
        belief.last_reason = reason
        expected_mapping = None
        expected_accepted = False
    else:
        try:
            proposal = parse_reader_output(raw)
            verification = belief.apply(proposal, ledger.snapshot())
            expected_mapping = proposal.mapping.value
            expected_accepted = verification.accepted
            reason = verification.reason
        except Exception as error:  # noqa: BLE001 - replay recorded model failure
            belief.rejected_updates += 1
            reason = f"reader_failure:{type(error).__name__}"
            belief.last_reason = reason
            expected_mapping = None
            expected_accepted = False
    if (
        call["parsed_mapping"] != expected_mapping
        or call["accepted"] is not expected_accepted
        or call["reason"] != reason
        or call["belief_after"] != belief.mapping.value
    ):
        raise ContractError("Experiment A Reader call differs from raw-output replay")


def _verify_a_environment_trace(row: Mapping[str, Any], specs: Sequence[Any]) -> None:
    """Replay pixels, physics, factual ledger, and recorded Reader outputs."""

    mapping = SwitchMapping(str(row["mapping"]))
    typed = TypedRule.SAME_COLOR if mapping is SwitchMapping.SAME_COLOR else TypedRule.CROSS_COLOR
    try:
        arm = ExperimentAArm(str(row["arm"]))
    except ValueError as error:
        raise ContractError("Experiment A row has an invalid arm") from error
    oracle_lengths = registered_oracle_lengths(specs, typed)
    multiplier = float(load_config()["shared_scientific_contract"]["action_cap"]["multiplier"])
    levels = row["levels"]
    for level, oracle in zip(levels, oracle_lengths, strict=True):
        if level["oracle_actions"] != oracle or level["action_cap"] != max(
            oracle, math.ceil(oracle * multiplier)
        ):
            raise ContractError("Experiment A oracle/action-cap binding differs from the root")

    environment = SpecEpisodeEnv(specs)
    observation = environment.reset(mapping)
    parser = PublicRGBParser.registered()
    traces = row["traces"]
    calls = row["reader_calls"]
    cursor = 0
    call_cursor = 0
    event_index = 0
    blocked = False
    ledger = EventLedger()
    belief = RuleBelief()
    for level_index, (spec, level) in enumerate(zip(specs, levels, strict=True), start=1):
        level_id = f"L{level_index}"
        level_traces: list[Mapping[str, Any]] = []
        while cursor < len(traces) and traces[cursor].get("level_id") == level_id:
            level_traces.append(traces[cursor])
            cursor += 1
        if len(level_traces) != level["actions"]:
            raise ContractError("Experiment A per-level trace count differs from actions")
        if blocked:
            if (
                level_traces
                or level["actions"] != 0
                or not str(level["outcome"]).startswith("NOT_REACHED:")
            ):
                raise ContractError("Experiment A trace continues after a failed level")
            continue
        if level_index > 1 and arm is ExperimentAArm.LEVEL_RESET:
            ledger.clear()
            belief.reset()
        level_call_start = call_cursor
        if arm is ExperimentAArm.ORACLE_RULE:
            belief.mapping = typed
            belief.last_reason = "oracle_injection"
        elif level_index == 1:
            if call_cursor >= len(calls) or not isinstance(calls[call_cursor], Mapping):
                raise ContractError("Experiment A lacks a registered initial Reader call")
            _replay_recorded_reader_call(
                calls[call_cursor],
                ledger,
                belief,
                expected_point=f"{level_id}:initial",
            )
            call_cursor += 1
        level_event_offset = len(ledger)
        parsed = parser.parse_initial(observation.rgb_frame)
        if parsed.layout.spec != spec:
            raise ContractError("Experiment A replay recovered a different registered spec")
        last_level_done = False
        first_effective_switch: str | None = None
        for action_index, trace in enumerate(level_traces, start=1):
            if trace.get("action_index") != action_index:
                raise ContractError("Experiment A trace action index is not contiguous")
            if trace.get("before_rgb_sha256") != hashlib.sha256(observation.rgb_frame).hexdigest():
                raise ContractError("Experiment A trace before-frame hash differs on replay")
            try:
                action = Action(str(trace["action"]))
            except ValueError as error:
                raise ContractError("Experiment A trace contains an invalid action") from error
            expected_action = choose_action(
                spec,
                parsed.state,
                belief.mapping,
                ledger.snapshot()[level_event_offset:],
                required_first_switch=Color.RED if level_index == 1 else None,
            )
            if action is not expected_action:
                raise ContractError("Experiment A action differs from the fixed planner")
            belief_before = belief.mapping.value
            if trace.get("belief_before") != belief_before:
                raise ContractError("Experiment A trace belief-before differs on replay")
            result = environment.step(action)
            after = parser.parse(result.observation.rgb_frame, parsed.layout)
            event_index += 1
            event = factual_event(
                f"e{event_index:03d}",
                action,
                parsed,
                after,
                result.observation.status,
            )
            if trace.get("event") != event.to_model_dict():
                raise ContractError("Experiment A factual event differs on replay")
            ledger.append(event)
            nested_call = trace.get("reader_call")
            if (
                arm is not ExperimentAArm.ORACLE_RULE
                and level_index == 1
                and action is Action.INTERACT
            ):
                if call_cursor >= len(calls) or not isinstance(calls[call_cursor], Mapping):
                    raise ContractError("Experiment A lacks an interaction Reader call")
                if nested_call != calls[call_cursor]:
                    raise ContractError("Experiment A trace/global Reader calls differ")
                _replay_recorded_reader_call(
                    calls[call_cursor],
                    ledger,
                    belief,
                    expected_point=f"{level_id}:after_action_{action_index}",
                )
                call_cursor += 1
            elif nested_call is not None:
                raise ContractError("Experiment A has a Reader call at an unregistered point")
            if trace.get("belief_after") != belief.mapping.value:
                raise ContractError("Experiment A trace belief-after differs on replay")
            if (
                trace.get("after_rgb_sha256")
                != hashlib.sha256(result.observation.rgb_frame).hexdigest()
            ):
                raise ContractError("Experiment A trace after-frame hash differs on replay")
            if trace.get("status") != result.observation.status:
                raise ContractError("Experiment A trace status differs on replay")
            if first_effective_switch is None and event.informative:
                first_effective_switch = event.agent_on_switch
            observation = result.observation
            parsed = after
            last_level_done = result.level_done
        if level["reader_output_failures"] != sum(
            not bool(call["accepted"]) for call in calls[level_call_start:call_cursor]
        ):
            raise ContractError("Experiment A per-level Reader failure count differs")
        if level["first_effective_switch"] != first_effective_switch:
            raise ContractError("Experiment A first-effective-switch summary differs")
        if level_index == 1 and first_effective_switch != Color.RED.value:
            raise ContractError(
                "Experiment A L1 lacks the registered informative red-switch discovery probe"
            )
        if bool(level["completed"]):
            if not level_traces or not last_level_done or level["outcome"] != "WIN":
                raise ContractError("Experiment A completed level does not replay to WIN")
            if level_index < len(specs):
                observation = environment.advance_level()
        else:
            if last_level_done:
                raise ContractError("Experiment A failed level actually reaches WIN on replay")
            if level["outcome"] == "ACTION_CAP":
                if level["actions"] != level["action_cap"]:
                    raise ContractError("Experiment A ACTION_CAP row stopped before its cap")
            else:
                raise ContractError(
                    "Experiment A has an unverified deterministic parser/planner stop; "
                    "recover the identical registered cell before scoring"
                )
            blocked = True
    if cursor != len(traces):
        raise ContractError("Experiment A trace has an invalid level order")
    if call_cursor != len(calls):
        raise ContractError("Experiment A has unbound Reader calls")


def _verify_a_denominator(rows: Sequence[Mapping[str, Any]], split: str) -> None:
    if split not in {"development", "confirmation"}:
        raise ContractError("Experiment A scored split is invalid")
    config = load_config()
    expected = {
        (root.root_id, mapping.value, int(seed), arm.value)
        for root in registry(split)
        for mapping in SwitchMapping
        for seed in config["shared_scientific_contract"]["model_seeds"]
        for arm in ExperimentAArm
    }
    observed = {
        (str(row["root_id"]), str(row["mapping"]), int(row["model_seed"]), str(row["arm"]))
        for row in rows
    }
    if len(rows) != len(observed) or observed != expected:
        raise ContractError(
            f"Experiment A denominator mismatch: expected={len(expected)}, "
            f"rows={len(rows)}, unique={len(observed)}"
        )
    exact_fields = {
        "root_id",
        "mapping",
        "model_seed",
        "arm",
        "completed_all_levels",
        "primary_cost_l2_l3",
        "levels",
        "reader_calls",
        "traces",
        "split",
        "transforms",
        "scientific_config_sha256",
        "scientific_implementation_sha256",
        "prompt_sha256",
        "adapter_tree_sha256",
        "training_manifest_sha256",
        "base_model_identity",
        "runtime_model_source_record",
        "freeze_id",
    }
    d4_seed = int(
        config["shared_scientific_contract"]["randomization"][
            "confirmation_d4_seed" if split == "confirmation" else "split_assignment_seed"
        ]
    )
    materialized_by_root = {
        root.root_id: _materialized(split, root, d4_seed) for root in registry(split)
    }
    transforms = {
        root_id: list(materialized.transforms)
        for root_id, materialized in materialized_by_root.items()
    }
    config_identity = scientific_config_sha256()
    implementation_identity = _scientific_implementation_sha256()
    prompt_identity = _prompt_sha256()
    adapter_by_seed: dict[int, set[str]] = defaultdict(set)
    shared_bindings: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if set(row) != exact_fields:
            raise ContractError("Experiment A row fields differ from the registered schema")
        if row["split"] != split or row["transforms"] != transforms[str(row["root_id"])]:
            raise ContractError("Experiment A row split/transform binding differs")
        if row["scientific_config_sha256"] != config_identity:
            raise ContractError("Experiment A row scientific config identity differs")
        if row["scientific_implementation_sha256"] != implementation_identity:
            raise ContractError("Experiment A row implementation identity differs")
        if row["prompt_sha256"] != prompt_identity:
            raise ContractError("Experiment A row prompt identity differs")
        for field in (
            "adapter_tree_sha256",
            "training_manifest_sha256",
            "prompt_sha256",
            "scientific_implementation_sha256",
        ):
            value = row[field]
            if not isinstance(value, str) or len(value) != 64:
                raise ContractError(f"Experiment A row has invalid SHA-256 field: {field}")
        seed = int(row["model_seed"])
        adapter_by_seed[seed].add(str(row["adapter_tree_sha256"]))
        for field in (
            "training_manifest_sha256",
            "base_model_identity",
            "runtime_model_source_record",
        ):
            value = row[field]
            if not isinstance(value, str) or not value:
                raise ContractError(f"Experiment A row lacks provenance field: {field}")
            shared_bindings[field].add(value)
        freeze_id = row["freeze_id"]
        if split == "confirmation":
            if not isinstance(freeze_id, str) or len(freeze_id) != 64:
                raise ContractError("confirmation row lacks one frozen confirmation identity")
            shared_bindings["freeze_id"].add(freeze_id)
        elif freeze_id is not None:
            raise ContractError("development row unexpectedly claims a confirmation freeze")

        levels = row["levels"]
        traces = row["traces"]
        calls = row["reader_calls"]
        if not isinstance(levels, list) or [level.get("level_id") for level in levels] != [
            "L1",
            "L2",
            "L3",
        ]:
            raise ContractError("Experiment A row must contain exactly L1/L2/L3")
        if not isinstance(traces, list) or not isinstance(calls, list):
            raise ContractError("Experiment A row traces/reader_calls must be arrays")
        if len(traces) != sum(int(level.get("actions", -1)) for level in levels):
            raise ContractError("Experiment A trace count differs from recorded actions")
        for level in levels:
            actions = level.get("actions")
            cap = level.get("action_cap")
            oracle = level.get("oracle_actions")
            cost = level.get("penalized_normalized_cost")
            completed = level.get("completed")
            if (
                isinstance(actions, bool)
                or not isinstance(actions, int)
                or isinstance(cap, bool)
                or not isinstance(cap, int)
                or isinstance(oracle, bool)
                or not isinstance(oracle, int)
                or not 0 <= actions <= cap
                or oracle <= 0
                or not isinstance(completed, bool)
                or isinstance(cost, bool)
                or not isinstance(cost, (int, float))
                or not math.isfinite(float(cost))
            ):
                raise ContractError("Experiment A level row is malformed")
            expected_cost = actions / oracle if completed else cap / oracle
            if not math.isclose(float(cost), expected_cost, rel_tol=0, abs_tol=1e-12):
                raise ContractError("Experiment A penalized level cost is inconsistent")
        if row["completed_all_levels"] is not all(bool(level["completed"]) for level in levels):
            raise ContractError("Experiment A episode completion flag is inconsistent")
        expected_primary = (
            sum(float(levels[index]["penalized_normalized_cost"]) for index in (1, 2)) / 2
        )
        if not math.isclose(
            float(row["primary_cost_l2_l3"]),
            expected_primary,
            rel_tol=0,
            abs_tol=1e-12,
        ):
            raise ContractError("Experiment A primary episode cost is inconsistent")
        for trace in traces:
            if not isinstance(trace, dict):
                raise ContractError("Experiment A trace must be an object")
            for field in ("before_rgb_sha256", "after_rgb_sha256"):
                if not isinstance(trace.get(field), str) or len(trace[field]) != 64:
                    raise ContractError("Experiment A trace lacks RGB identity")
        for call in calls:
            if not isinstance(call, dict) or not isinstance(call.get("accepted"), bool):
                raise ContractError("Experiment A Reader call is malformed")
        _verify_a_environment_trace(
            row,
            tuple(level.spec for level in materialized_by_root[str(row["root_id"])].levels),
        )
    if any(len(values) != 1 for values in adapter_by_seed.values()):
        raise ContractError("Experiment A mixes adapter identities within a model seed")
    if set(adapter_by_seed) != set(config["shared_scientific_contract"]["model_seeds"]):
        raise ContractError("Experiment A adapter seed bindings are incomplete")
    if any(len(values) != 1 for values in shared_bindings.values()):
        raise ContractError("Experiment A rows mix frozen provenance bindings")


def command_score_a(args: argparse.Namespace) -> None:
    input_path = Path(args.input)
    rows = _read_jsonl(input_path)
    splits = {str(row.get("split")) for row in rows}
    if len(splits) != 1 or next(iter(splits)) not in {"development", "confirmation"}:
        raise ContractError("Experiment A rows must contain one registered scored split")
    split = next(iter(splits))
    _verify_a_denominator(rows, split)
    assays_path = Path(args.assays) if args.assays else input_path.with_suffix(".assays.json")
    assays = _read_json(assays_path)
    expected_assay_fields = {
        "schema",
        "split",
        "scientific_config_sha256",
        "prompt_sha256",
        "freeze_id",
        "reader_prefix_by_seed_root",
        "history_swap_by_seed_root",
        "typed_rule_flip_by_root",
    }
    if set(assays) != expected_assay_fields:
        raise ContractError("Experiment A assay artifact fields differ")
    if (
        assays["schema"] != "switchdoor-ab-experiment-a-assays-v1"
        or assays["split"] != split
        or assays["scientific_config_sha256"] != scientific_config_sha256()
        or assays["prompt_sha256"] != _prompt_sha256()
    ):
        raise ContractError("Experiment A assay scientific binding differs")
    row_freezes = {row["freeze_id"] for row in rows}
    if row_freezes != {assays["freeze_id"]}:
        raise ContractError("Experiment A rows and assays use different freeze identities")
    confirmation_receipt: dict[str, Any] | None = None
    if split == "confirmation":
        if not args.freeze_manifest or not args.adapter_root:
            raise ContractError(
                "confirmation scoring requires --freeze-manifest and --adapter-root"
            )
        freeze_path = Path(args.freeze_manifest)
        base_identities = {str(row["base_model_identity"]) for row in rows}
        if len(base_identities) != 1:
            raise ContractError("confirmation rows mix base-model identities")
        freeze = _validate_freeze_manifest(
            freeze_path,
            adapter_root=Path(args.adapter_root),
            base_model_identity=next(iter(base_identities)),
            allow_consumed=True,
        )
        if {freeze["freeze_id"]} != row_freezes:
            raise ContractError("confirmation rows differ from the supplied freeze")
        receipt_path = (
            Path(args.confirmation_receipt)
            if args.confirmation_receipt
            else freeze_path.with_suffix(".confirmation_receipt.json")
        )
        confirmation_receipt = _read_json(receipt_path)
        expected_receipt = {
            "schema": "switchdoor-ab-confirmation-receipt-v1",
            "status": "CONFIRMATION_COMPLETE",
            "freeze_id": freeze["freeze_id"],
            "rows_count": len(rows),
            "rows_sha256": _sha256(input_path),
            "assays_sha256": _sha256(assays_path),
        }
        for field, expected in expected_receipt.items():
            if confirmation_receipt.get(field) != expected:
                raise ContractError(f"confirmation receipt mismatch: {field}")
        expected_run_id = _canonical_json_sha256(
            {
                "freeze_id": freeze["freeze_id"],
                "rows_sha256": expected_receipt["rows_sha256"],
                "assays_sha256": expected_receipt["assays_sha256"],
            }
        )
        if confirmation_receipt.get("confirmation_run_id") != expected_run_id:
            raise ContractError("confirmation receipt run identity differs")
    elif any(
        value is not None
        for value in (args.freeze_manifest, args.adapter_root, args.confirmation_receipt)
    ):
        raise ContractError("development scoring must not consume confirmation bindings")
    root_ids = {root.root_id for root in registry(split)}
    seed_ids = {str(seed) for seed in load_config()["shared_scientific_contract"]["model_seeds"]}
    assay_d4_seed = int(
        load_config()["shared_scientific_contract"]["randomization"][
            "confirmation_d4_seed" if split == "confirmation" else "split_assignment_seed"
        ]
    )
    assay_materialized = {
        root.root_id: _materialized(split, root, assay_d4_seed) for root in registry(split)
    }
    assay_examples = {
        root_id: build_public_reader_examples_for_materialized(materialized)
        for root_id, materialized in assay_materialized.items()
    }
    prefixes = assays["reader_prefix_by_seed_root"]
    swaps = assays["history_swap_by_seed_root"]
    typed = assays["typed_rule_flip_by_root"]
    if not isinstance(prefixes, dict) or set(prefixes) != seed_ids:
        raise ContractError("Experiment A prefix assay seed denominator differs")
    if not isinstance(swaps, dict) or set(swaps) != seed_ids:
        raise ContractError("Experiment A History Swap seed denominator differs")
    if not isinstance(typed, dict) or set(typed) != root_ids:
        raise ContractError("Experiment A Typed Rule Flip root denominator differs")
    expected_views = {
        "pre_evidence_unknown",
        "noop_unknown",
        "same_color_informative",
        "cross_color_informative",
    }
    prefix_signature_observations: dict[str, dict[str, dict[str, list[bool]]]] = {
        view: {seed: defaultdict(list) for seed in seed_ids} for view in expected_views
    }
    history_signature_observations: dict[str, dict[str, list[bool]]] = {
        seed: defaultdict(list) for seed in seed_ids
    }
    for seed in seed_ids:
        if set(prefixes[seed]) != root_ids or set(swaps[seed]) != root_ids:
            raise ContractError("Experiment A learned assay root denominator differs")
        for root_id in root_ids:
            if set(prefixes[seed][root_id]) != expected_views:
                raise ContractError("Experiment A prefix assay views differ")
            examples_by_view = {example.view_id: example for example in assay_examples[root_id]}
            for view in expected_views:
                record = prefixes[seed][root_id][view]
                if not isinstance(record, Mapping):
                    raise ContractError("Experiment A prefix assay row must be an object")
                _validate_reader_assay_record(record, examples_by_view[view])
                signature = _reader_prompt_signature(examples_by_view[view].events)
                prefix_signature_observations[view][seed][signature].append(bool(record["exact"]))
            swap = swaps[seed][root_id]
            if not isinstance(swap, dict) or not isinstance(
                swap.get("fixed_l2_start_rgb_sha256"), str
            ):
                raise ContractError("Experiment A History Swap trace is malformed")
            if set(swap) != {
                "same_history",
                "cross_history",
                "directional_flip",
                "fixed_l2_start_rgb_sha256",
                "fixed_request_prompt_sha256",
            }:
                raise ContractError("Experiment A History Swap fields differ")
            expected_history_passes: list[bool] = []
            for name, view, expected_mapping in (
                ("same_history", "same_color_informative", TypedRule.SAME_COLOR),
                ("cross_history", "cross_color_informative", TypedRule.CROSS_COLOR),
            ):
                history_row = swap[name]
                if not isinstance(history_row, Mapping) or set(history_row) != {
                    "raw_output",
                    "parsed_mapping",
                    "verification",
                    "pass",
                }:
                    raise ContractError("Experiment A History Swap branch fields differ")
                raw = history_row["raw_output"]
                expected_pass = False
                if raw is not None:
                    if not isinstance(raw, str):
                        raise ContractError("History Swap raw output must be string or null")
                    try:
                        proposal = parse_reader_output(raw)
                        belief = RuleBelief()
                        verification = belief.apply(
                            proposal,
                            examples_by_view[view].events,
                        )
                        expected_pass = verification.accepted and belief.mapping is expected_mapping
                        if (
                            history_row["parsed_mapping"] != proposal.mapping.value
                            or history_row["verification"] != verification.reason
                        ):
                            raise ContractError("History Swap score differs from raw output")
                    except ContractError:
                        if history_row["parsed_mapping"] is not None:
                            raise
                        if history_row["verification"] != "reader_failure:ContractError":
                            raise ContractError(
                                "History Swap parse-failure reason differs from raw output"
                            )
                elif history_row["parsed_mapping"] is not None or not str(
                    history_row["verification"]
                ).startswith("reader_"):
                    raise ContractError("failed History Swap row is inconsistent")
                if history_row["pass"] is not expected_pass:
                    raise ContractError("History Swap pass flag differs from raw output")
                expected_history_passes.append(expected_pass)
            if swap["directional_flip"] is not all(expected_history_passes):
                raise ContractError("History Swap directional flag is inconsistent")
            pair_signature = _canonical_json_sha256(
                [
                    _reader_prompt_signature(examples_by_view["same_color_informative"].events),
                    _reader_prompt_signature(examples_by_view["cross_color_informative"].events),
                ]
            )
            history_signature_observations[seed][pair_signature].append(
                bool(swap["directional_flip"])
            )
            specs = tuple(level.spec for level in assay_materialized[root_id].levels)
            expected_l2_hash = hashlib.sha256(
                render_rgb(
                    specs[1],
                    initial_state(specs[1]),
                    load_environment_config()["render"],
                )
            ).hexdigest()
            if (
                swap["fixed_l2_start_rgb_sha256"] != expected_l2_hash
                or swap["fixed_request_prompt_sha256"] != _prompt_sha256()
            ):
                raise ContractError("History Swap did not hold the L2 query fixed")
    expected_signature_census = load_config()["protocols"]["A"]["reader_prompt_signature_census"]
    for view in expected_views:
        expected_count = int(expected_signature_census["unique_prompt_signatures_by_view"][view])
        if any(
            len(prefix_signature_observations[view][seed]) != expected_count for seed in seed_ids
        ):
            raise ContractError(f"Experiment A {view} prompt-signature census differs")
    if any(
        len(history_signature_observations[seed])
        != expected_signature_census["unique_history_swap_pairs"]
        for seed in seed_ids
    ):
        raise ContractError("Experiment A History Swap prompt-pair census differs")
    for root_id in root_ids:
        if set(typed[root_id]) != {"L2", "L3"}:
            raise ContractError("Experiment A Typed Rule Flip levels differ")
        specs = tuple(level.spec for level in assay_materialized[root_id].levels)
        expected_typed = {
            "L2": typed_rule_flip_assay(specs[1]),
            "L3": typed_rule_flip_assay(specs[2]),
        }
        if typed[root_id] != expected_typed:
            raise ContractError("Experiment A Typed Rule Flip differs on recomputation")

    differences = full_vs_reset_root_differences(rows)
    bootstrap_seed = int(
        load_config()["shared_scientific_contract"]["randomization"]["bootstrap_seed"]
    )
    primary = root_first_paired_bootstrap(
        differences,
        draws=int(load_config()["analysis"]["bootstrap_resamples"]),
        seed=bootstrap_seed,
    )
    arm_root_values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    arm_completion: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    arm_invalid: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    arm_timeout: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    arm_invalid_raw_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    arm_timeout_raw_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    recovery_by_root: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        arm = str(row["arm"])
        root_id = str(row["root_id"])
        arm_root_values[arm][root_id].append(float(row["primary_cost_l2_l3"]))
        arm_completion[arm][root_id].append(bool(row["completed_all_levels"]))
        calls = row["reader_calls"]
        if calls:
            timeout_flags = [
                str(call.get("reason", "")).startswith("reader_timeout")
                or "ReaderTimeoutError" in str(call.get("reason", ""))
                for call in calls
            ]
            invalid_flags = [
                not bool(call["accepted"]) and not timed_out
                for call, timed_out in zip(calls, timeout_flags, strict=True)
            ]
            # First aggregate technical queries inside one episode.  Each
            # mapping×seed episode then has equal weight inside its root.
            arm_timeout[arm][root_id].append(sum(timeout_flags) / len(calls))
            arm_invalid[arm][root_id].append(sum(invalid_flags) / len(calls))
            arm_timeout_raw_counts[arm][0] += sum(timeout_flags)
            arm_timeout_raw_counts[arm][1] += len(calls)
            arm_invalid_raw_counts[arm][0] += sum(invalid_flags)
            arm_invalid_raw_counts[arm][1] += len(calls)
        if arm != ExperimentAArm.ORACLE_RULE.value:
            first_rejection = next(
                (index for index, call in enumerate(calls) if not bool(call["accepted"])),
                None,
            )
            if first_rejection is not None:
                recovery_by_root[root_id].append(
                    any(
                        bool(call["accepted"])
                        and call.get("parsed_mapping")
                        in {TypedRule.SAME_COLOR.value, TypedRule.CROSS_COLOR.value}
                        for call in calls[first_rejection + 1 :]
                    )
                )

    def root_rate(
        observations: Mapping[str, Sequence[float | bool]],
        *,
        raw_query_counts: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        for values in observations.values():
            if any(
                not isinstance(value, (bool, int, float))
                or not math.isfinite(float(value))
                or not 0 <= float(value) <= 1
                for value in values
            ):
                raise ContractError("Experiment A episode rate is malformed")
        root_rates = {
            root_id: sum(float(value) for value in values) / len(values)
            for root_id, values in observations.items()
            if values
        }
        episode_cells = sum(len(values) for values in observations.values())
        episode_rate_sum = sum(
            sum(float(value) for value in values) for values in observations.values()
        )
        raw_queries = None
        if raw_query_counts is not None:
            if (
                len(raw_query_counts) != 2
                or raw_query_counts[1] <= 0
                or not 0 <= raw_query_counts[0] <= raw_query_counts[1]
            ):
                raise ContractError("Experiment A raw query counts are malformed")
            raw_queries = {
                "events": int(raw_query_counts[0]),
                "queries": int(raw_query_counts[1]),
                "rate": raw_query_counts[0] / raw_query_counts[1],
            }
        if not root_rates:
            return {
                "analysis_unit": "episode_cell_then_canonical_base_root",
                "episode_cells": episode_cells,
                "mean_episode_cell_rate": None,
                "independent_roots_n": 0,
                "root_mean_rate": None,
                "root_bootstrap_ci95": None,
                "raw_query_events": raw_queries,
            }
        interval = root_first_paired_bootstrap(
            root_rates,
            draws=int(load_config()["analysis"]["bootstrap_resamples"]),
            seed=bootstrap_seed,
        )
        return {
            "analysis_unit": "episode_cell_then_canonical_base_root",
            "episode_cells": episode_cells,
            "mean_episode_cell_rate": episode_rate_sum / episode_cells,
            "independent_roots_n": interval["independent_roots_n"],
            "root_mean_rate": interval["mean_paired_difference"],
            "root_bootstrap_ci95": interval["ci95"],
            "raw_query_events": raw_queries,
        }

    arms: dict[str, Any] = {}
    for arm in (arm.value for arm in ExperimentAArm):
        root_means = {
            root: sum(values) / len(values) for root, values in arm_root_values[arm].items()
        }
        root_interval = root_first_paired_bootstrap(
            root_means,
            draws=int(load_config()["analysis"]["bootstrap_resamples"]),
            seed=bootstrap_seed,
        )
        arms[arm] = {
            "root_level_cost_mean": root_interval["mean_paired_difference"],
            "root_bootstrap_ci95": root_interval["ci95"],
            "completion": root_rate(arm_completion[arm]),
            "invalid_reader_output": root_rate(
                arm_invalid[arm],
                raw_query_counts=(
                    arm_invalid_raw_counts[arm] if arm != ExperimentAArm.ORACLE_RULE.value else None
                ),
            ),
            "reader_timeout": root_rate(
                arm_timeout[arm],
                raw_query_counts=(
                    arm_timeout_raw_counts[arm] if arm != ExperimentAArm.ORACLE_RULE.value else None
                ),
            ),
        }

    informative_by_seed: dict[str, dict[str, list[bool]]] = {}
    for seed in seed_ids:
        same = prefix_signature_observations["same_color_informative"][seed]
        cross = prefix_signature_observations["cross_color_informative"][seed]
        if set(same) & set(cross):
            raise ContractError("informative Reader views share a model-visible signature")
        informative_by_seed[seed] = {**same, **cross}
    typed_effect_queries = {
        f"{root_id}:{level}": bool(typed[root_id][level].get("prediction_flip"))
        for root_id in root_ids
        for level in ("L2", "L3")
    }
    typed_action_queries = {
        f"{root_id}:{level}": bool(typed[root_id][level].get("action_branch_flip"))
        for root_id in root_ids
        for level in ("L2", "L3")
    }
    mechanisms = {
        "informative_prefix_rule_exact": finite_function_census(informative_by_seed),
        "pre_evidence_unknown_exact": finite_function_census(
            prefix_signature_observations["pre_evidence_unknown"]
        ),
        "noop_unknown_exact": finite_function_census(prefix_signature_observations["noop_unknown"]),
        "history_swap_aligned_belief_flip": finite_function_census(history_signature_observations),
        "typed_rule_flip_aligned_door_effect_flip": deterministic_query_census(
            typed_effect_queries
        ),
        "typed_rule_flip_aligned_first_functional_switch_flip": (
            deterministic_query_census(typed_action_queries)
        ),
        "recovery_after_rejected_reader_proposal": root_rate(recovery_by_root),
    }
    history_census = mechanisms["history_swap_aligned_belief_flip"]
    confirmation_claim_supported = bool(
        primary["ci95"][0] > 0
        and history_census["unique_model_visible_signatures"]
        == expected_signature_census["unique_history_swap_pairs"]
        and all(
            seed_result["exact_signatures"] == seed_result["registered_signatures"]
            for seed_result in history_census["per_model_seed"].values()
        )
        and all(typed_effect_queries.values())
        and all(typed_action_queries.values())
    )
    primary_by_seed = {
        str(seed): root_first_paired_bootstrap(
            full_vs_reset_root_differences(
                [row for row in rows if int(row["model_seed"]) == int(seed)]
            ),
            draws=int(load_config()["analysis"]["bootstrap_resamples"]),
            seed=bootstrap_seed,
        )
        for seed in load_config()["shared_scientific_contract"]["model_seeds"]
    }
    report = {
        "status": "EXPERIMENT_A_SCORED",
        "split": split,
        "input_sha256": _sha256(input_path),
        "assays_sha256": _sha256(assays_path),
        "contrast": "level_reset_minus_full_carry",
        "primary": primary,
        "primary_by_model_seed": primary_by_seed,
        "arms": arms,
        "mechanisms": mechanisms,
        "reader_assay_scope": load_config()["protocols"]["A"]["reader_evaluation_scope"],
        "recovery_denominator_note": (
            "episodes_with_at_least_one_rejected_reader_call; success requires a later "
            "accepted grounded non-UNKNOWN proposal"
        ),
        "primary_claim_supported_under_preregistered_rule": (
            confirmation_claim_supported if split == "confirmation" else None
        ),
        "claim_evaluation": (
            "formal_confirmation_interpretation"
            if split == "confirmation"
            else "not_applicable_development_qualification_only"
        ),
        "confirmation_run_id": (
            None if confirmation_receipt is None else confirmation_receipt["confirmation_run_id"]
        ),
    }
    if args.output:
        destination = Path(args.output)
        if destination.exists():
            raise ContractError("Experiment A score output already exists")
        _write_json(destination, report)
    _emit(report)


def command_train_b(args: argparse.Namespace) -> None:
    # Lazy import keeps topology/A qualification independent of the optional
    # PyTorch dependency.
    from .experiment_b import (
        ExactNextControl,
        ModelConfig,
        TrainingConfig,
        enumerate_semantic_space,
        finite_table_prediction_rows,
        paired_rule_flip_assay,
        rule_insensitive_pair_assay,
        save_checkpoint,
        semantic_space_sha256,
        train_mlp,
    )

    config = load_config()
    protocol = config["protocols"]["B"]
    recipe = protocol["training_recipe"]
    output = Path(args.output)
    manifest_path = output / "experiment_b_manifest.json"
    predictions_path = output / "finite_table_predictions.jsonl"
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ContractError("Experiment B output must be a new or empty directory")
    config_identity = scientific_config_sha256()
    implementation_identity = _scientific_implementation_sha256()
    semantic_identity = semantic_space_sha256()
    rows: dict[str, Any] = {}
    prediction_rows: list[dict[str, Any]] = []
    all_capacity_matched = True
    for seed in config["shared_scientific_contract"]["model_seeds"]:
        training = TrainingConfig(
            seed=int(seed),
            epochs=int(recipe["epochs"]),
            learning_rate=float(recipe["learning_rate"]),
            weight_decay=float(recipe["weight_decay"]),
            class_balanced_loss=bool(recipe["class_balanced_cross_entropy"]),
        )
        seed_rows: dict[str, Any] = {}
        parameter_counts: dict[str, int] = {}
        for arm, conditioned in (("rule_conditioned", True), ("rule_blind", False)):
            result = train_mlp(
                ModelConfig(
                    rule_conditioned=conditioned,
                    hidden_dim=int(recipe["hidden_width"]),
                ),
                training,
            )
            checkpoint = output / f"seed_{seed}" / f"{arm}.pt"
            info = save_checkpoint(
                checkpoint,
                result,
                metadata={
                    "protocol_id": protocol["protocol_id"],
                    "arm": arm,
                    "scientific_config_sha256": config_identity,
                    "scientific_implementation_sha256": implementation_identity,
                    "semantic_space_sha256": semantic_identity,
                    "training_recipe": recipe,
                },
            )
            parameter_counts[arm] = sum(
                parameter.numel() for parameter in result.model.parameters()
            )
            assay = paired_rule_flip_assay(result.model)
            insensitive = rule_insensitive_pair_assay(result.model)
            cell_rows = finite_table_prediction_rows(result.model)
            correct_cells = sum(bool(row["correct"]) for row in cell_rows)
            measured_accuracy = correct_cells / len(cell_rows)
            if round(result.train_accuracy * len(cell_rows)) != correct_cells:
                raise ContractError("Experiment B result accuracy differs from raw prediction rows")
            prediction_rows.extend(
                {
                    **row,
                    "arm": arm,
                    "model_seed": int(seed),
                    "scientific_config_sha256": config_identity,
                    "scientific_implementation_sha256": implementation_identity,
                    "semantic_space_sha256": semantic_identity,
                    "checkpoint_sha256": info.checkpoint_sha256,
                }
                for row in cell_rows
            )
            seed_rows[arm] = {
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": info.checkpoint_sha256,
                "complete_table_correct": correct_cells,
                "complete_table_exact": measured_accuracy,
                "final_loss": result.final_loss,
                "parameter_count": parameter_counts[arm],
                "rule_flip_assay": {
                    "informative_pairs": assay.informative_pairs,
                    "predicted_flips": assay.predicted_flips,
                    "exact_directional_pairs": assay.exact_directional_pairs,
                    "passed": assay.passed,
                },
                "rule_insensitive_pair_assay": {
                    "paired_cells": insensitive.paired_cells,
                    "prediction_consistent_pairs": insensitive.prediction_consistent_pairs,
                    "exact_pairs": insensitive.exact_pairs,
                    "passed": insensitive.passed,
                },
            }
        if parameter_counts["rule_conditioned"] != parameter_counts["rule_blind"]:
            raise ContractError(
                "Experiment B capacity-matched arms have different parameter counts"
            )
        all_capacity_matched = all_capacity_matched and (
            parameter_counts["rule_conditioned"] == parameter_counts["rule_blind"]
        )
        seed_rows["primary_contrast_rule_conditioned_minus_rule_blind"] = (
            seed_rows["rule_conditioned"]["complete_table_exact"]
            - seed_rows["rule_blind"]["complete_table_exact"]
        )
        rows[str(seed)] = seed_rows
    exact_control = ExactNextControl()
    exact_assay = paired_rule_flip_assay(exact_control)
    exact_insensitive = rule_insensitive_pair_assay(exact_control)
    exact_rows = finite_table_prediction_rows(exact_control)
    prediction_rows.extend(
        {
            **row,
            "arm": "exact_next",
            "model_seed": None,
            "scientific_config_sha256": config_identity,
            "scientific_implementation_sha256": implementation_identity,
            "semantic_space_sha256": semantic_identity,
            "checkpoint_sha256": None,
        }
        for row in exact_rows
    )
    expected_prediction_rows = (
        len(config["shared_scientific_contract"]["model_seeds"]) * 2 * 120 + 120
    )
    if len(prediction_rows) != expected_prediction_rows:
        raise ContractError("Experiment B raw prediction denominator did not close")
    identities = {(row["arm"], row["model_seed"], row["cell_id"]) for row in prediction_rows}
    if len(identities) != expected_prediction_rows:
        raise ContractError("Experiment B raw prediction identities are not unique")
    _write_jsonl(predictions_path, prediction_rows)
    claim_supported = bool(
        all_capacity_matched
        and exact_assay.exact_directional_pairs == 6
        and all(row["correct"] for row in exact_rows)
        and all(
            seed_rows["primary_contrast_rule_conditioned_minus_rule_blind"] > 0
            and seed_rows["rule_conditioned"]["rule_flip_assay"]["exact_directional_pairs"] == 6
            for seed_rows in rows.values()
        )
    )
    manifest = {
        "status": "EXPERIMENT_B_FINITE_TABLE_COMPLETE",
        "formal_scope": "finite_semantic_table_functional_fit_not_held_out_generalization",
        "scientific_config_sha256": config_identity,
        "scientific_implementation_sha256": implementation_identity,
        "finite_semantic_cells": len(enumerate_semantic_space()),
        "semantic_space_sha256": semantic_identity,
        "raw_prediction_rows": str(predictions_path),
        "raw_prediction_rows_count": len(prediction_rows),
        "raw_prediction_rows_sha256": _sha256(predictions_path),
        "capacity_matched": all_capacity_matched,
        "seeds": rows,
        "exact_next": {
            "complete_table_exact": 1.0,
            "informative_pairs": exact_assay.informative_pairs,
            "exact_directional_pairs": exact_assay.exact_directional_pairs,
            "rule_insensitive_pairs": exact_insensitive.paired_cells,
            "rule_insensitive_consistent_pairs": (exact_insensitive.prediction_consistent_pairs),
        },
        "primary_claim_supported_under_preregistered_rule": claim_supported,
    }
    _write_json(manifest_path, manifest)
    _emit(manifest)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="switchdoor-ab")
    commands = parser.add_subparsers(dest="command", required=True)

    audit_config = commands.add_parser("audit-config")
    audit_config.set_defaults(function=command_audit_config)

    audit_topology = commands.add_parser("audit-topology")
    audit_topology.add_argument("--exhaustive-d4", action="store_true")
    audit_topology.set_defaults(function=command_audit_topology)

    audit_reader = commands.add_parser("audit-reader-signatures")
    audit_reader.set_defaults(function=command_audit_reader_signatures)

    prepare_a = commands.add_parser("prepare-a-data")
    prepare_a.add_argument("--split", choices=("train", "development"), required=True)
    prepare_a.add_argument("--output", required=True)
    prepare_a.set_defaults(function=command_prepare_a)

    train_a = commands.add_parser("train-a")
    train_a.add_argument("--train-jsonl", required=True)
    train_a.add_argument("--output", required=True)
    train_a.add_argument("--model-source")
    train_a.add_argument("--base-model-identity")
    train_a.add_argument("--device")
    train_a.set_defaults(function=command_train_a)

    freeze_a = commands.add_parser("freeze-a")
    freeze_a.add_argument("--adapter-root", required=True)
    freeze_a.add_argument("--train-jsonl", required=True)
    freeze_a.add_argument("--output", required=True)
    freeze_a.add_argument("--base-model-identity")
    freeze_a.set_defaults(function=command_freeze_a)

    smoke_a = commands.add_parser("smoke-a")
    smoke_a.add_argument("--roots", type=int, default=1)
    smoke_a.add_argument("--output")
    smoke_a.set_defaults(function=command_smoke_a)

    run_a = commands.add_parser("run-a")
    run_a.add_argument("--split", choices=("development", "confirmation"), required=True)
    run_a.add_argument("--adapter-root", required=True)
    run_a.add_argument("--output", required=True)
    run_a.add_argument("--model-source")
    run_a.add_argument("--base-model-identity")
    run_a.add_argument("--freeze-manifest")
    run_a.add_argument("--device")
    run_a.set_defaults(function=command_run_a)

    score_a = commands.add_parser("score-a")
    score_a.add_argument("--input", required=True)
    score_a.add_argument("--assays")
    score_a.add_argument("--freeze-manifest")
    score_a.add_argument("--confirmation-receipt")
    score_a.add_argument("--adapter-root")
    score_a.add_argument("--output")
    score_a.set_defaults(function=command_score_a)

    train_b = commands.add_parser("train-b")
    train_b.add_argument("--output", required=True)
    train_b.set_defaults(function=command_train_b)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.function(args)
    except (ContractError, ValueError, OSError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    return 0
