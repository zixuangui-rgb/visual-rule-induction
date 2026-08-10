from __future__ import annotations

import importlib
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .common import (
    ContractError,
    package_root,
    read_json,
    sha256_file,
    sha256_tree,
    write_json,
    write_jsonl,
)
from .config import ARMS, PROTOCOL_ID, RULE_IDS, load_config, scientific_config_sha256
from .data import verify_data_receipt
from .latent import LatentStore
from .modeling import (
    PrefixSample,
    SoftPrefixCausalLM,
    language_hidden_size,
    language_input_device,
    load_base_model,
    load_prompt,
)
from .projector import (
    build_projector,
    load_projector_checkpoint,
    projector_artifact_path,
)
from .training import _join_rows

try:
    from visual_rule_baseline.core import RULE_BY_ID, canonical_rule_completion
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("visual_rule_baseline must be installed") from exc


RULE_CANDIDATES = {
    rule_id: canonical_rule_completion(RULE_BY_ID[rule_id]) for rule_id in RULE_IDS
}
RULE_BY_TEXT = {value: key for key, value in RULE_CANDIDATES.items()}


def _prediction(scores: Mapping[str, float]) -> str:
    if not scores:
        raise ContractError("candidate scores are empty")
    return max(sorted(scores), key=lambda candidate: scores[candidate])


def _load_inference_model(
    *,
    config: Mapping[str, Any],
    runtime: Mapping[str, Any],
    aligned_projector_path: str | Path,
    lora_dir: str | Path | None,
) -> tuple[SoftPrefixCausalLM, dict[str, Any]]:
    base, tokenizer = load_base_model(config, runtime)
    projector = build_projector(config, language_hidden_size(base)).to(
        language_input_device(base)
    )
    projector_meta = load_projector_checkpoint(
        projector, aligned_projector_path, expected_stage="alignment"
    )
    if lora_dir is not None:
        try:
            peft = importlib.import_module("peft")
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("rule evaluation requires peft") from exc
        base = peft.PeftModel.from_pretrained(base, str(lora_dir), is_trainable=False)
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    for parameter in projector.parameters():
        parameter.requires_grad_(False)
    base.eval()
    projector.eval()
    return (
        SoftPrefixCausalLM(
            base_model=base,
            tokenizer=tokenizer,
            projector=projector,
            enable_thinking=bool(config["language_model"]["thinking"]),
        ),
        projector_meta,
    )


def evaluate_alignment(
    *,
    config_path: str | Path,
    runtime_path: str | Path,
    upstream_data: str | Path,
    data_dir: str | Path,
    latent_dir: str | Path,
    aligned_projector_path: str | Path,
    arm: str,
    seed: int,
    split: str,
    output_dir: str | Path,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    if arm not in ARMS or split not in {"dev", "confirmation"}:
        raise ContractError("alignment evaluation arm/split differs")
    verify_data_receipt(data_dir, cfg)
    data_receipt_sha256 = sha256_file(Path(data_dir) / "data_receipt.json")
    store = LatentStore(upstream_data, data_dir, latent_dir, cfg)
    runtime = read_json(runtime_path)
    soft_model, projector_meta = _load_inference_model(
        config=cfg,
        runtime=runtime,
        aligned_projector_path=aligned_projector_path,
        lora_dir=None,
    )
    if (
        projector_meta.get("arm") != arm
        or projector_meta.get("seed") != seed
        or projector_meta.get("scientific_config_sha256")
        != scientific_config_sha256(cfg)
        or projector_meta.get("data_receipt_sha256") != data_receipt_sha256
        or projector_meta.get("latent_identity") != store.identity
        or projector_meta.get("system_prompt_sha256")
        != sha256_file(package_root() / "prompts" / "alignment_system.txt")
    ):
        raise ContractError("aligned projector arm/seed differs")
    root = Path(data_dir)
    joined = _join_rows(
        root / "public" / f"alignment_{split}.jsonl",
        root / "private" / f"alignment_targets_{split}.jsonl",
        key="pair_id",
    )
    system = load_prompt(package_root() / "prompts" / "alignment_system.txt")
    records: list[dict[str, Any]] = []
    for task, private in joined:
        evidence = task["evidence"]
        sample = PrefixSample(
            sample_id=str(task["pair_id"]),
            system_prompt=system,
            question=str(task["questions"][arm]),
            frames=tuple(store.load(str(value)) for value in evidence["frame_ids"]),
            actions=tuple(str(value) for value in evidence["actions"]),
            frame_indices=tuple(int(value) for value in evidence["frame_indices"]),
            incoming_actions=tuple(
                str(value) for value in evidence["incoming_actions"]
            ),
        )
        candidates = tuple(str(value) for value in private["candidates"][arm])
        scores = soft_model.candidate_scores(sample, candidates)
        predicted = _prediction(scores)
        gold = str(private["targets"][arm])
        records.append(
            {
                "schema_version": 1,
                "protocol_id": PROTOCOL_ID,
                "stage": "alignment_eval",
                "arm": arm,
                "seed": seed,
                "split": split,
                "pair_id": task["pair_id"],
                "root_id": private["root_id"],
                "gold_rule_id": private["gold_rule_id"],
                "family": task["family"],
                "candidate_scores": scores,
                "predicted": predicted,
                "gold": gold,
                "exact": predicted == gold,
            }
        )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records_path = output / "records.jsonl"
    write_jsonl(records_path, records)
    family: dict[str, list[bool]] = defaultdict(list)
    transition_pairs: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for row in records:
        family[str(row["family"])].append(bool(row["exact"]))
        if row["family"] == "transition":
            transition_pairs[(str(row["root_id"]), str(row["gold_rule_id"]))].append(
                bool(row["exact"])
            )
    if any(len(values) != 2 for values in transition_pairs.values()):
        raise ContractError("transition minimal-pair denominator differs")
    family_exact = {
        key: sum(values) / len(values) for key, values in sorted(family.items())
    }
    per_root_transition: dict[str, list[float]] = defaultdict(list)
    for (root_id, _), values in transition_pairs.items():
        per_root_transition[root_id].append(float(all(values)))
    report = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "stage": "alignment_eval",
        "arm": arm,
        "seed": seed,
        "split": split,
        "scientific_config_sha256": scientific_config_sha256(cfg),
        "data_receipt_sha256": data_receipt_sha256,
        "system_prompt_sha256": sha256_file(
            package_root() / "prompts" / "alignment_system.txt"
        ),
        "projector_artifact_sha256": sha256_file(
            projector_artifact_path(aligned_projector_path)
        ),
        "latent_identity": store.identity,
        "records": len(records),
        "records_sha256": sha256_file(records_path),
        "exact": sum(bool(row["exact"]) for row in records) / len(records),
        "family_exact": family_exact,
        "broad_family_macro_exact": sum(family_exact.values()) / len(family_exact),
        "minimal_pair_consistency": sum(
            sum(values) / len(values) for values in per_root_transition.values()
        )
        / len(per_root_transition),
    }
    write_json(output / "report.json", report)
    return report


def evaluate_rules(
    *,
    config_path: str | Path,
    runtime_path: str | Path,
    upstream_data: str | Path,
    data_dir: str | Path,
    latent_dir: str | Path,
    aligned_projector_path: str | Path,
    rule_checkpoint_dir: str | Path,
    arm: str,
    seed: int,
    split: str,
    output_dir: str | Path,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    if arm not in ARMS or split not in {"dev", "confirmation"}:
        raise ContractError("rule evaluation arm/split differs")
    receipt = verify_data_receipt(data_dir, cfg)
    data_receipt_sha256 = sha256_file(Path(data_dir) / "data_receipt.json")
    store = LatentStore(upstream_data, data_dir, latent_dir, cfg)
    checkpoint = Path(rule_checkpoint_dir)
    training_meta = read_json(checkpoint / "training_meta.json")
    if (
        training_meta.get("protocol_id") != PROTOCOL_ID
        or training_meta.get("stage") != "rule_sft"
        or training_meta.get("arm") != arm
        or training_meta.get("seed") != seed
        or training_meta.get("scientific_config_sha256")
        != scientific_config_sha256(cfg)
        or training_meta.get("data_receipt_sha256") != data_receipt_sha256
        or training_meta.get("latent_identity") != store.identity
        or training_meta.get("system_prompt_sha256")
        != sha256_file(package_root() / "prompts" / "rule_inference.txt")
        or training_meta.get("aligned_projector_sha256")
        != sha256_file(projector_artifact_path(aligned_projector_path))
        or training_meta.get("lora_artifact_sha256") != sha256_tree(checkpoint / "lora")
    ):
        raise ContractError("rule checkpoint identity differs")
    runtime = read_json(runtime_path)
    soft_model, projector_meta = _load_inference_model(
        config=cfg,
        runtime=runtime,
        aligned_projector_path=aligned_projector_path,
        lora_dir=checkpoint / "lora",
    )
    if (
        projector_meta.get("arm") != arm
        or projector_meta.get("seed") != seed
        or projector_meta.get("scientific_config_sha256")
        != scientific_config_sha256(cfg)
        or projector_meta.get("data_receipt_sha256") != data_receipt_sha256
        or projector_meta.get("latent_identity") != store.identity
        or projector_meta.get("system_prompt_sha256")
        != sha256_file(package_root() / "prompts" / "alignment_system.txt")
    ):
        raise ContractError("projector identity differs from rule checkpoint")
    root = Path(data_dir)
    joined = _join_rows(
        root / "public" / f"rule_{split}.jsonl",
        root / "private" / f"rule_targets_{split}.jsonl",
        key="sample_id",
    )
    system = load_prompt(package_root() / "prompts" / "rule_inference.txt")
    candidates = tuple(RULE_CANDIDATES[rule_id] for rule_id in RULE_IDS)
    records: list[dict[str, Any]] = []
    for task, private in joined:
        history = task["history"]
        sample = PrefixSample(
            sample_id=str(task["sample_id"]),
            system_prompt=system,
            question="Infer the two-field hidden switch-door rule.",
            frames=tuple(store.load(str(value)) for value in history["frame_ids"]),
            actions=tuple(str(value) for value in history["actions"]),
        )
        scores = soft_model.candidate_scores(sample, candidates)
        predicted_text = _prediction(scores)
        predicted_rule = RULE_BY_TEXT[predicted_text]
        gold_rule = str(private["gold_rule_id"])
        predicted = RULE_BY_ID[predicted_rule]
        gold = RULE_BY_ID[gold_rule]
        records.append(
            {
                "schema_version": 1,
                "protocol_id": PROTOCOL_ID,
                "stage": "rule_eval",
                "arm": arm,
                "seed": seed,
                "split": split,
                "sample_id": task["sample_id"],
                "root_id": private["root_id"],
                "stratum": private["stratum"],
                "gold_rule_id": gold_rule,
                "candidate_scores": {
                    RULE_BY_TEXT[text]: score for text, score in scores.items()
                },
                "predicted_rule_id": predicted_rule,
                "full_rule_exact": predicted_rule == gold_rule,
                "switch_mapping_exact": predicted.switch_mapping == gold.switch_mapping,
                "door_response_exact": predicted.door_response == gold.door_response,
            }
        )
    expected_roots = int(cfg["data"]["root_counts"][split])
    if receipt.get("formal") is True and len(records) != expected_roots * 4:
        raise ContractError("formal rule evaluation has an incomplete denominator")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records_path = output / "records.jsonl"
    write_jsonl(records_path, records)
    report = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "stage": "rule_eval",
        "arm": arm,
        "seed": seed,
        "split": split,
        "scientific_config_sha256": scientific_config_sha256(cfg),
        "data_receipt_sha256": data_receipt_sha256,
        "projector_artifact_sha256": sha256_file(
            projector_artifact_path(aligned_projector_path)
        ),
        "rule_checkpoint_meta_sha256": sha256_file(checkpoint / "training_meta.json"),
        "initial_projector_sha256": training_meta["aligned_initial_projector_sha256"],
        "alignment_schedule_sha256": projector_meta["training"]["schedule_sha256"],
        "rule_schedule_sha256": training_meta["training"]["schedule_sha256"],
        "alignment_examples": projector_meta["training"]["examples"],
        "alignment_optimizer_steps": projector_meta["training"]["optimizer_steps"],
        "alignment_target_token_presentations": projector_meta["training"][
            "target_token_presentations"
        ],
        "rule_examples": training_meta["training"]["examples"],
        "rule_optimizer_steps": training_meta["training"]["optimizer_steps"],
        "rule_target_token_presentations": training_meta["training"][
            "target_token_presentations"
        ],
        "alignment_prompt_sha256": projector_meta["system_prompt_sha256"],
        "rule_prompt_sha256": training_meta["system_prompt_sha256"],
        "latent_identity": store.identity,
        "roots": expected_roots,
        "records": len(records),
        "records_sha256": sha256_file(records_path),
        "prediction_distribution": dict(
            sorted(Counter(row["predicted_rule_id"] for row in records).items())
        ),
        "full_rule_exact": sum(row["full_rule_exact"] for row in records)
        / len(records),
        "switch_mapping_exact": sum(row["switch_mapping_exact"] for row in records)
        / len(records),
        "door_response_exact": sum(row["door_response_exact"] for row in records)
        / len(records),
        "performance_gate": None,
    }
    write_json(output / "report.json", report)
    return report
