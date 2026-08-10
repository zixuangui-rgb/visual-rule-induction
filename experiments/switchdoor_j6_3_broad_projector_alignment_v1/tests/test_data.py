from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from visual_rule_baseline.core import ALL_RULES, execute
from visual_rule_baseline.dataset import build_shell

from j63_broad_alignment.common import (
    read_jsonl,
    sha256_file,
    sha256_json,
    write_json,
    write_jsonl,
)
from j63_broad_alignment.config import FAMILIES, load_config
from j63_broad_alignment.data import audit_data, prepare_data
from j63_broad_alignment.latent import LatentStore, expected_feature_contract


def _generator_config() -> dict:
    return {
        "data": {
            "splits": {
                split: {"layout_family": "near", "action_family": "paired"}
                for split in ("train", "dev", "confirmation")
            },
            "layout_families": {"near": {"switch_manhattan_distance": 1}},
            "action_families": {"paired": [[2, 2]]},
            "history_contract": {"minimum_actions": 7, "maximum_actions": 10},
            "seeds": {
                "train": 101,
                "dev": 202,
                "confirmation": 303,
                "opaque_ids": 404,
            },
        }
    }


def _upstream(tmp_path: Path) -> Path:
    root = tmp_path / "upstream"
    roots = []
    frames = {}
    for split_index, split in enumerate(("train", "dev", "confirmation")):
        shell = build_shell(_generator_config(), split, split_index)
        root_id = f"root_{split}"
        sequences = {}
        public = []
        labels = []
        for rule in ALL_RULES:
            states = execute(shell.spec, shell.actions, rule)
            frame_ids = []
            for state in states:
                frame_id = sha256_json(
                    {
                        "split": split,
                        "spec": shell.spec.to_dict(),
                        "state": state.to_dict(),
                    }
                )
                frames[frame_id] = {
                    "schema_version": "switchdoor-j62-encoder-frame-v1",
                    "frame_id": frame_id,
                    "split": split,
                    "image_path": f"unused/{frame_id}.png",
                    "png_sha256": frame_id,
                }
                frame_ids.append(frame_id)
            rule_id = rule.config_id.value
            sequences[rule_id] = frame_ids
            sample_id = f"sample_{split}_{rule_id}"
            public.append(
                {
                    "schema_version": "switchdoor-j62-public-latent-history-v1",
                    "sample_id": sample_id,
                    "history": {
                        "frame_ids": frame_ids,
                        "actions": [value.value for value in shell.actions],
                    },
                }
            )
            labels.append(
                {
                    "schema_version": "switchdoor-j62-private-rule-label-v1",
                    "sample_id": sample_id,
                    "root_id": root_id,
                    "split": split,
                    "stratum": "iid",
                    "gold_rule_id": rule_id,
                    "target": rule.public_dict(),
                    "target_text": "unused",
                    "frame_ids": frame_ids,
                }
            )
        roots.append(
            {
                "schema_version": "switchdoor-j62-private-root-v1",
                "root_id": root_id,
                "split": split,
                "stratum": "iid",
                "source_split": split,
                "generation_index": split_index,
                "generation_seed": 100 + split_index,
                "visual_orbit_hash": "a" * 64,
                "layout_sha256": shell.layout_sha256,
                "shell_sha256": shell.shell_sha256,
                "template_name": shell.template_name,
                "world_spec": shell.spec.to_dict(),
                "actions": [value.value for value in shell.actions],
                "frame_sequences": sequences,
                "stage_a_only_frames": [],
            }
        )
        write_jsonl(root / "public" / f"{split}.jsonl", public)
        write_jsonl(root / "private" / f"labels_{split}.jsonl", labels)
    write_jsonl(root / "private" / "roots.jsonl", roots)
    write_jsonl(root / "private" / "state_targets.jsonl", [{"unused": True}])
    write_jsonl(root / "encoder_only" / "frames.jsonl", frames.values())
    write_json(
        root / "data_receipt.json",
        {
            "schema_version": 1,
            "protocol_id": "switchdoor-j6-2-factor-balanced-no-anchor-v1",
        },
    )
    return root


def test_prepare_smoke_produces_nine_paired_examples_per_episode(
    tmp_path: Path,
) -> None:
    output = tmp_path / "derived"
    receipt = prepare_data(
        _upstream(tmp_path), output, config=load_config(), roots_per_split=1
    )
    assert receipt["formal"] is False
    audit = audit_data(output, load_config(), formal=False)
    for split in ("train", "dev", "confirmation"):
        assert audit["counts"][split]["roots"] == 1
        assert audit["counts"][split]["alignment_pairs"] == 36
        assert set(audit["counts"][split]["family_counts"]) == set(FAMILIES)


def test_derived_data_joins_to_complete_upstream_latents(tmp_path: Path) -> None:
    upstream = _upstream(tmp_path)
    output = tmp_path / "derived"
    prepare_data(upstream, output, config=load_config(), roots_per_split=1)
    frame_ids = set()
    for split in ("train", "dev", "confirmation"):
        for row in read_jsonl(output / "public" / f"rule_{split}.jsonl"):
            frame_ids.update(row["history"]["frame_ids"])
    latent_dir = tmp_path / "latents"
    latent_dir.mkdir()
    index = {}
    for ordinal, frame_id in enumerate(sorted(frame_ids)):
        path = latent_dir / f"{frame_id}.npy"
        np.save(path, np.full((49, 768), ordinal / 100.0, dtype=np.float16))
        index[frame_id] = sha256_file(path)
    write_json(
        latent_dir / "FEATURE_CONTRACT.json", expected_feature_contract(load_config())
    )
    write_json(
        latent_dir / "FEATURE_INDEX.json",
        {
            "schema_version": 1,
            "feature_shape": [49, 768],
            "dtype": "float16",
            "frame_feature_sha256": index,
        },
    )
    store = LatentStore(upstream, output, latent_dir, load_config())
    assert store.load(next(iter(frame_ids))).shape == (49, 768)


def test_audit_rejects_rule_correlated_time_schedule(tmp_path: Path) -> None:
    output = tmp_path / "derived"
    prepare_data(_upstream(tmp_path), output, config=load_config(), roots_per_split=1)
    path = output / "public" / "alignment_train.jsonl"
    rows = read_jsonl(path)
    rows[0]["evidence"]["frame_indices"][0] = (
        rows[0]["evidence"]["frame_indices"][0] + 1
    ) % 8
    write_jsonl(path, rows)
    with pytest.raises(ValueError, match="schedule differs"):
        audit_data(output, load_config(), formal=False)
