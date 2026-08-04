from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import types

import pytest

from visual_rule_baseline.core import (
    ALL_RULES,
    Episode,
    execute,
    spec_from_mapping,
    state_from_mapping,
)
from visual_rule_baseline.dataset import build_shell
from visual_rule_baseline.evaluation import parse_next_state_completion
from visual_rule_baseline.renderer import render_png

from rgb_model_confirmation.cli import _mock_responses
from rgb_model_confirmation.backend import load_backend
from rgb_model_confirmation.common import (
    ContractError,
    load_json,
    read_jsonl,
    sha256_file,
    sha256_value,
    write_json,
    write_jsonl,
)
from rgb_model_confirmation.config import load_config, validate_config
from rgb_model_confirmation.data import (
    _generator_config,
    _input_sha,
    audit_confirmation_data,
    build_confirmation_data,
)
from rgb_model_confirmation.identity import (
    bind_runtime,
    geometry_orbit_sha256,
    index_source_datasets,
)
from rgb_model_confirmation.inference import (
    _json_compatible_metadata,
    request_shard,
    run_inference,
)
from rgb_model_confirmation.rule_use import audit_rule_use_panel, build_rule_use_panel
from rgb_model_confirmation.scoring import (
    _validate_response_identity,
    score_experiment,
)


def _transform_spec(spec: dict, *, rotate: bool, swap: bool) -> dict:
    def point(value: dict) -> dict:
        row, col = value["row"], value["col"]
        if rotate:
            row, col = col, 6 - row
        return {"row": row, "col": col}

    colors = {"red": "blue", "blue": "red"} if swap else {
        "red": "red",
        "blue": "blue",
    }
    return {
        "grid_size": 7,
        "walls": [point(item) for item in spec["walls"]],
        "switches": {colors[key]: point(value) for key, value in spec["switches"].items()},
        "doors": {colors[key]: point(value) for key, value in spec["doors"].items()},
        "goal": point(spec["goal"]),
        "agent_start": point(spec["agent_start"]),
    }


def _source_dataset(tmp_path: Path) -> Path:
    root = tmp_path / "source"
    shell = build_shell(_generator_config(load_config()), "train", 0)
    rule = ALL_RULES[0]
    episode = Episode(
        episode_id="source_ep",
        scenario_group_id="source_group",
        root_family_id="source_root",
        split="train",
        rule=rule,
        spec=shell.spec,
        actions=shell.actions,
        states=execute(shell.spec, shell.actions, rule),
        template_name="source_template",
    )
    frame_paths = []
    for state in episode.states:
        _, png = render_png(shell.spec, state, renderer="salient", resolution=896)
        import hashlib

        digest = hashlib.sha256(png).hexdigest()
        path = root / "images" / f"{digest}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png)
        frame_paths.append(f"images/{digest}.png")
    write_jsonl(
        root / "public" / "source.jsonl",
        [
            {
                "episode_id": episode.episode_id,
                "input": {
                    "frame_paths": frame_paths,
                    "actions": [action.value for action in episode.actions],
                },
            }
        ],
    )
    write_jsonl(
        root / "scorer_only" / "source.jsonl",
        [
            {
                "episode_id": episode.episode_id,
                "world_spec": shell.spec.to_dict(),
            }
        ],
    )
    return root


def _runtime_value(
    source: Path,
    *,
    candidate_identity: dict | None = None,
    reference_identity: dict | None = None,
) -> dict:
    """Return arbitrary server-declared identities, not package model choices."""

    candidate_identity = candidate_identity or {
        "display_name": "fixture candidate",
        "provider_or_family": "fixture family A",
        "checkpoint_or_revision": "fixture-candidate-revision-001",
        "training_form": "opaque server candidate",
    }
    reference_identity = reference_identity or {
        "display_name": "fixture reference",
        "provider_or_family": "fixture family B",
        "checkpoint_or_revision": "fixture-reference-revision-001",
        "training_form": "opaque server reference",
    }

    def condition(role: str, identity: dict) -> dict:
        return {
            "identity": identity,
            "inference_interface": {
                "visual_preprocessing": "fixture chronological RGB processor",
                "prompt_integration": "fixture-json-contract",
                "answer_extraction": "backend returns answer_text",
                "output_budget_semantics": "total backend completion budget",
                "request_context_management": "stateless fixture generate calls",
            },
            "backend": {
                "id": f"fixture-backend-{role}",
                "entrypoint": "fixture_server_backend:create_backend",
                "config": {
                    "deployment_slot": role,
                    "eos_token": "<eos>",
                    "pad_token": "<pad>",
                },
            },
            "identity_receipt_path": None,
        }

    return {
        "required_selection_before_data": True,
        "conditions": {
            "candidate_model": condition("candidate", candidate_identity),
            "reference_model": condition("reference", reference_identity),
        },
        "generation_profile": {
            "decoding": "fixture deterministic single completion",
            "reasoning_mode": "server-selected and shared",
            "sampling_seed": 1729,
            "answer_extraction": "backend-declared",
            "completion_count": 1,
            "response_repair": "none",
            "request_context": "fresh_per_request",
        },
        "source_training_receipt": None,
        "source_dataset_roots": [str(source)],
        "source_data_attestation": (
            "Test attestation: this synthetic source root is the complete set "
            "used by both synthetic runtime fixtures."
        ),
        "source_data_complete_attested": True,
    }


class _FixtureBackend:
    def __init__(
        self,
        *,
        binding: dict,
        condition_role: str,
        wrong_identity: bool = False,
        image_count_offset: int = 0,
    ) -> None:
        condition = binding["conditions"][condition_role]
        self._description = {
            "backend_id": condition["backend"]["id"],
            "backend_sha256": condition["backend_sha256"],
            "model_identity_sha256": condition["identity_sha256"],
            "inference_interface_sha256": condition[
                "inference_interface_sha256"
            ],
            "generation_profile_sha256": binding[
                "generation_profile_sha256"
            ],
        }
        if wrong_identity:
            self._description["model_identity_sha256"] = "f" * 64
        self._image_count_offset = image_count_offset
        self.requests: list[dict] = []

    def describe(self) -> dict:
        return dict(self._description)

    def generate(self, request: dict) -> dict:
        self.requests.append(copy.deepcopy(request))
        answer = json.dumps(
            {"switch_mapping": "same_color", "door_response": "open_only"},
            sort_keys=True,
            separators=(",", ":"),
        )
        return {
            "raw_text": "fixture reasoning\n" + answer,
            "answer_text": answer,
            "observed_image_count": (
                len(request["frame_paths"]) + self._image_count_offset
            ),
            "metadata": {"fixture": True},
        }


def _smoke_dataset(tmp_path: Path) -> Path:
    source = _source_dataset(tmp_path)
    source_index = tmp_path / "source_index.json"
    index_source_datasets([source], source_index)
    runtime = tmp_path / "runtime.json"
    write_json(runtime, _runtime_value(source))
    binding = tmp_path / "binding.json"
    bind_runtime(
        runtime_config_path=runtime,
        source_index_path=source_index,
        output_path=binding,
    )
    output = tmp_path / "data"
    build_confirmation_data(
        runtime_binding_path=binding,
        source_index_path=source_index,
        output_dir=output,
        smoke_roots=4,
    )
    return output


def test_config_has_no_training_or_performance_gate() -> None:
    config = load_config()
    assert config["training"]["performed_in_this_protocol"] is False
    assert config["analysis"]["performance_gate"] is None
    assert config["visual_interface"]["condition_id"] == "r896__salient__operational"

    # The scientific config may name abstract condition roles but must not pick
    # a model family, parameter scale, or tuning implementation for the server.
    forbidden_model_selection_keys = {
        "model_id",
        "model_name",
        "model_family",
        "checkpoint_id",
        "checkpoint_path",
        "parameter_count",
        "training_method",
    }

    def keys(value: object) -> set[str]:
        if isinstance(value, dict):
            found = {str(child_key) for child_key in value}
            for child_key, child in value.items():
                found.update(keys(child))
            return found
        if isinstance(value, list):
            return {key for child in value for key in keys(child)}
        return set()

    assert keys(config).isdisjoint(forbidden_model_selection_keys)
    assert config["inference_contract"]["model_specific_settings_source"] == (
        "runtime_binding"
    )
    contaminated = copy.deepcopy(config)
    contaminated["model_id"] = "must-live-in-runtime-only"
    with pytest.raises(ContractError, match="concrete model selector"):
        validate_config(contaminated)


def test_runtime_binds_arbitrary_candidate_and_reference_metadata(
    tmp_path: Path,
) -> None:
    source = _source_dataset(tmp_path)
    source_index = tmp_path / "source_index.json"
    index_source_datasets([source], source_index)
    runtime = tmp_path / "runtime.json"
    candidate = {
        "display_name": "server choice A",
        "provider_or_family": "server family A",
        "checkpoint_or_revision": "server-revision-A-001",
        "training_form": "delta checkpoint",
        "base_reference": "server://base/A",
        "artifact_reference": "server://delta/A",
        "arbitrary_server_metadata": {"experiment_line": 17},
    }
    reference = {
        "display_name": "server choice B",
        "provider_or_family": "server family B",
        "checkpoint_or_revision": "server-revision-B-001",
        "training_form": "full checkpoint",
        "artifact_reference": "server://checkpoint/B",
        "arbitrary_server_metadata": {"experiment_line": 23},
    }
    write_json(
        runtime,
        _runtime_value(
            source,
            candidate_identity=candidate,
            reference_identity=reference,
        ),
    )
    binding_path = tmp_path / "binding.json"
    binding = bind_runtime(
        runtime_config_path=runtime,
        source_index_path=source_index,
        output_path=binding_path,
    )
    assert binding["conditions"]["candidate_model"]["identity"] == candidate
    assert binding["conditions"]["reference_model"]["identity"] == reference
    assert binding["conditions"]["candidate_model"]["identity_sha256"] == (
        sha256_value(candidate)
    )
    assert binding["conditions"]["reference_model"]["identity_sha256"] == (
        sha256_value(reference)
    )


def test_runtime_recursively_rejects_persisted_secrets(tmp_path: Path) -> None:
    source = _source_dataset(tmp_path)
    source_index = tmp_path / "source_index.json"
    index_source_datasets([source], source_index)
    credential_paths = (
        ("conditions", "candidate_model", "backend", "config", "api_key"),
        ("conditions", "reference_model", "identity", "nested", "auth-token"),
        ("generation_profile", "provider", "password"),
        ("conditions", "candidate_model", "backend", "config", "client_secret"),
        ("conditions", "candidate_model", "backend", "config", "refresh_token"),
        ("conditions", "candidate_model", "backend", "config", "openai_api_key"),
        ("conditions", "candidate_model", "backend", "config", "private_key"),
        ("conditions", "candidate_model", "backend", "config", "aws_secret_access_key"),
        ("conditions", "candidate_model", "backend", "config", "hf_token"),
        ("conditions", "candidate_model", "backend", "config", "huggingface_token"),
        ("conditions", "candidate_model", "backend", "config", "openai_token"),
        ("conditions", "candidate_model", "backend", "config", "github_token"),
        ("conditions", "candidate_model", "backend", "config", "gitlab_token"),
        ("conditions", "candidate_model", "backend", "config", "wandb_token"),
    )
    for index, credential_path in enumerate(credential_paths):
        value = _runtime_value(source)
        cursor: dict = value
        for key in credential_path[:-1]:
            child = cursor.get(key)
            if not isinstance(child, dict):
                child = {}
                cursor[key] = child
            cursor = child
        cursor[credential_path[-1]] = "must-not-be-persisted"
        runtime = tmp_path / f"runtime-{index}.json"
        write_json(runtime, value)
        with pytest.raises(ContractError, match="credentials must come from"):
            bind_runtime(
                runtime_config_path=runtime,
                source_index_path=source_index,
                output_path=tmp_path / f"must_not_bind-{index}.json",
            )
        with pytest.raises(ContractError, match="credentials must come from"):
            _json_compatible_metadata(
                {credential_path[-1]: "must-not-be-persisted"}
            )
    assert _json_compatible_metadata({"output_token_count": 12}) == {
        "output_token_count": 12
    }
    assert _json_compatible_metadata(
        {
            "eos_token": "<eos>",
            "pad_token": "<pad>",
            "bos_token": "<bos>",
            "image_token": "<image>",
            "stop_token": "<stop>",
        }
    )["image_token"] == "<image>"


def test_runtime_requires_auditable_generic_identity_and_interface(
    tmp_path: Path,
) -> None:
    source = _source_dataset(tmp_path)
    source_index = tmp_path / "source_index.json"
    index_source_datasets([source], source_index)
    omissions = (
        ("conditions", "candidate_model", "identity", "checkpoint_or_revision"),
        ("conditions", "candidate_model", "inference_interface", "visual_preprocessing"),
        ("conditions", "reference_model", "inference_interface", "answer_extraction"),
        ("conditions", "reference_model", "inference_interface", "request_context_management"),
        ("generation_profile", "reasoning_mode"),
        ("generation_profile", "decoding"),
        ("generation_profile", "sampling_seed"),
        ("source_data_attestation",),
    )
    for index, path in enumerate(omissions):
        value = _runtime_value(source)
        cursor: dict = value
        for key in path[:-1]:
            cursor = cursor[key]
        del cursor[path[-1]]
        runtime = tmp_path / f"incomplete-{index}.json"
        write_json(runtime, value)
        with pytest.raises(ContractError):
            bind_runtime(
                runtime_config_path=runtime,
                source_index_path=source_index,
                output_path=tmp_path / f"must_not_bind-incomplete-{index}.json",
            )

    value = _runtime_value(source)
    value["generation_profile"]["completion_count"] = True
    runtime = tmp_path / "bool-completion-count.json"
    write_json(runtime, value)
    with pytest.raises(ContractError, match="one unrepaired completion"):
        bind_runtime(
            runtime_config_path=runtime,
            source_index_path=source_index,
            output_path=tmp_path / "must_not_bind-bool-count.json",
        )

    value = _runtime_value(source)
    value["conditions"]["candidate_model"]["identity"][
        "checkpoint_or_revision"
    ] = "record-an-immutable-or-auditable-identity"
    runtime = tmp_path / "placeholder-identity.json"
    write_json(runtime, value)
    with pytest.raises(ContractError, match="template placeholder"):
        bind_runtime(
            runtime_config_path=runtime,
            source_index_path=source_index,
            output_path=tmp_path / "must_not_bind-placeholder.json",
        )

    value = _runtime_value(source)
    value["source_data_attestation"] = (
        "Explain how candidate-visible training and selection data were covered."
    )
    runtime = tmp_path / "placeholder-attestation.json"
    write_json(runtime, value)
    with pytest.raises(ContractError, match="actual explanation"):
        bind_runtime(
            runtime_config_path=runtime,
            source_index_path=source_index,
            output_path=tmp_path / "must_not_bind-placeholder-attestation.json",
        )

    example_runtime = load_json(
        Path(__file__).resolve().parents[1] / "config" / "runtime.example.json"
    )
    example_runtime["source_dataset_roots"] = [str(source)]
    example_runtime["source_data_complete_attested"] = True
    example_path = tmp_path / "unfilled-runtime-example.json"
    write_json(example_path, example_runtime)
    with pytest.raises(ContractError, match="must be non-empty text"):
        bind_runtime(
            runtime_config_path=example_path,
            source_index_path=source_index,
            output_path=tmp_path / "must_not_bind-unfilled-example.json",
        )


def test_jsonl_rejects_duplicate_keys_and_non_finite(tmp_path: Path) -> None:
    duplicate = tmp_path / "duplicate.jsonl"
    duplicate.write_text('{"x":1,"x":2}\n', encoding="utf-8")
    with pytest.raises(ContractError, match="duplicate JSON key"):
        read_jsonl(duplicate)
    non_finite = tmp_path / "nan.jsonl"
    non_finite.write_text('{"x":NaN}\n', encoding="utf-8")
    with pytest.raises(ContractError, match="non-finite"):
        read_jsonl(non_finite)


def test_dynamic_backend_entrypoint_is_model_neutral(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict = {}

    class Backend:
        def describe(self) -> dict:
            return {}

        def generate(self, request: dict) -> dict:
            return request

    def create_backend(**kwargs: object) -> Backend:
        observed.update(kwargs)
        return Backend()

    module = types.ModuleType("fixture_dynamic_backend")
    module.create_backend = create_backend
    monkeypatch.setitem(sys.modules, module.__name__, module)
    condition_binding = {
        "backend": {
            "id": "fixture",
            "entrypoint": "fixture_dynamic_backend:create_backend",
            "config": {},
        }
    }
    instance = load_backend(
        condition_role="candidate_model",
        condition_binding=condition_binding,
        generation_profile={"completion_count": 1},
    )
    assert isinstance(instance, Backend)
    assert observed["condition_role"] == "candidate_model"
    assert observed["condition_binding"] == condition_binding
    assert observed["generation_profile"] == {"completion_count": 1}


def test_examples_use_valid_symbolic_schema() -> None:
    root = Path(__file__).resolve().parents[1]
    request = json.loads(
        (root / "examples" / "rule_use_request.example.json").read_text(
            encoding="utf-8"
        )
    )
    spec_from_mapping(request["input"]["world_spec"])
    state_from_mapping(request["input"]["state"])


def test_geometry_orbit_is_d4_and_color_swap_invariant() -> None:
    shell = build_shell(_generator_config(load_config()), "train", 7)
    original = shell.spec.to_dict()
    transformed = _transform_spec(original, rotate=True, swap=True)
    assert geometry_orbit_sha256(original) == geometry_orbit_sha256(transformed)


def test_generator_does_not_load_legacy_model_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import visual_rule_baseline.config as legacy_config

    def forbidden_legacy_load(*_: object, **__: object) -> None:
        raise AssertionError("model-neutral generator loaded the legacy model config")

    monkeypatch.setattr(legacy_config, "load_config", forbidden_legacy_load)
    generator = _generator_config(load_config())
    assert set(generator) == {"data"}
    assert build_shell(generator, "train", 11).split == "train"


def test_audit_rejects_skipping_an_earlier_acceptable_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A self-consistent later root may not replace an earlier eligible root."""

    source = _source_dataset(tmp_path)
    source_index = tmp_path / "source_index.json"
    index_source_datasets([source], source_index)
    runtime = tmp_path / "runtime.json"
    write_json(runtime, _runtime_value(source))
    binding = tmp_path / "binding.json"
    bind_runtime(
        runtime_config_path=runtime,
        source_index_path=source_index,
        output_path=binding,
    )

    import rgb_model_confirmation.data as data_module

    canonical_build_shell = data_module.build_shell
    canonical_audit = data_module.audit_confirmation_data

    def build_with_candidate_one_hidden(
        config: dict, split: str, candidate_index: int
    ) -> object:
        # The source root is canonical candidate 0.  During generation only,
        # pretend candidate 1 is also candidate 0, forcing selection of 2.
        observed_index = 0 if candidate_index == 1 else candidate_index
        return canonical_build_shell(config, split, observed_index)

    monkeypatch.setattr(data_module, "build_shell", build_with_candidate_one_hidden)
    monkeypatch.setattr(
        data_module,
        "audit_confirmation_data",
        lambda *_args, **_kwargs: {"pass": True},
    )
    output = tmp_path / "skipped-first-acceptable"
    data_module.build_confirmation_data(
        runtime_binding_path=binding,
        source_index_path=source_index,
        output_dir=output,
        smoke_roots=1,
    )
    assert read_jsonl(output / "scorer_only" / "selection.jsonl")[0][
        "candidate_index"
    ] == 2

    monkeypatch.setattr(data_module, "build_shell", canonical_build_shell)
    monkeypatch.setattr(data_module, "audit_confirmation_data", canonical_audit)
    with pytest.raises(ContractError, match="first-acceptable sequence"):
        canonical_audit(output)


def test_request_hash_sharding_does_not_follow_condition_cycle() -> None:
    seed = load_config()["data"]["shard_assignment_seed"]
    rule_conditions = {index: set() for index in range(4)}
    request_ids: list[str] = []
    for root in range(16):
        for config_id in range(4):
            request_id = f"ep-{root}-C{config_id}"
            request_ids.append(request_id)
            shard = request_shard(request_id, num_shards=4, seed=seed)
            rule_conditions[shard].add(f"C{config_id}")
    assert all(len(values) == 4 for values in rule_conditions.values())
    assert {
        request_id: request_shard(request_id, num_shards=4, seed=seed)
        for request_id in request_ids
    } == {
        request_id: request_shard(request_id, num_shards=4, seed=seed)
        for request_id in reversed(request_ids)
    }

    contexts = {index: set() for index in range(5)}
    for root in range(16):
        for context in range(5):
            request_id = f"rule-{root}-ctx{context}"
            shard = request_shard(request_id, num_shards=5, seed=seed)
            contexts[shard].add(f"ctx{context}")
    assert all(len(values) == 5 for values in contexts.values())


def test_source_index_and_model_free_data_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = _smoke_dataset(tmp_path)
    report = audit_confirmation_data(output)
    assert report["pass"] is True
    assert report["counts"] == {
        "fresh_main": 16,
        "visual_ood": 8,
        "final_frame_only": 4,
        "empty_visual_evidence": 4,
    }
    summary_path = output / "dataset_summary.json"
    original_summary = load_json(summary_path)
    stale_summary = copy.deepcopy(original_summary)
    stale_summary["experiment_config_sha256"] = "0" * 64
    write_json(summary_path, stale_summary)
    with pytest.raises(ContractError, match="active scientific config"):
        audit_confirmation_data(output)
    write_json(summary_path, original_summary)

    source_index = load_json(tmp_path / "source_index.json")
    assert {row["role"] for row in source_index["manifests"]} == {
        "public",
        "scorer_only",
    }
    forged_index = copy.deepcopy(source_index)
    forged_index["records"][0]["layout_sha256"] = "0" * 64
    forged_payload = {
        key: value for key, value in forged_index.items() if key != "content_sha256"
    }
    forged_index["content_sha256"] = sha256_value(forged_payload)
    forged_path = tmp_path / "forged_source_index.json"
    write_json(forged_path, forged_index)
    with pytest.raises(ContractError, match="live rebuild"):
        bind_runtime(
            runtime_config_path=tmp_path / "runtime.json",
            source_index_path=forged_path,
            output_path=tmp_path / "forged_binding.json",
        )
    for row in read_jsonl(output / "public" / "fresh_main.jsonl"):
        serialized = json.dumps(row)
        assert "switch_mapping" not in serialized
        assert "door_response" not in serialized
    public_path = output / "public" / "fresh_main.jsonl"
    private_path = output / "scorer_only" / "fresh_main.jsonl"
    public_rows = read_jsonl(public_path)
    private_rows = read_jsonl(private_path)

    original_private = copy.deepcopy(private_rows)
    private_rows[0]["expected_image_count"] = 1
    write_jsonl(private_path, private_rows)
    with pytest.raises(ContractError, match="private/public input identity"):
        audit_confirmation_data(output)
    write_jsonl(private_path, original_private)

    private_rows = copy.deepcopy(original_private)
    affected_root = private_rows[0]["root_family_id"]
    for row in private_rows:
        if row["root_family_id"] == affected_root:
            row["scenario_group_id"] = "forged_group"
    write_jsonl(private_path, private_rows)
    with pytest.raises(ContractError, match="fixed-seed selection"):
        audit_confirmation_data(output)
    write_jsonl(private_path, original_private)

    private_rows = copy.deepcopy(original_private)
    initial_red = private_rows[0]["states"][0]["doors"]["red"]
    private_rows[0]["states"][0]["doors"]["red"] = (
        "open" if initial_red == "closed" else "closed"
    )
    write_jsonl(private_path, private_rows)
    with pytest.raises(ContractError, match="canonical executor replay"):
        audit_confirmation_data(output)
    write_jsonl(private_path, original_private)

    subsets_path = output / "scorer_only" / "subsets.json"
    original_subsets = load_json(subsets_path)
    tampered_subsets = copy.deepcopy(original_subsets)
    tampered_subsets["ranked_roots"].reverse()
    write_json(subsets_path, tampered_subsets)
    with pytest.raises(ContractError, match="fixed seeded prefixes"):
        audit_confirmation_data(output)
    write_json(subsets_path, original_subsets)

    selection_path = output / "scorer_only" / "selection.jsonl"
    original_selection = read_jsonl(selection_path)
    tampered_selection = copy.deepcopy(original_selection)
    tampered_selection[0]["world_spec_sha256"] = "0" * 64
    tampered_summary = copy.deepcopy(original_summary)
    tampered_summary["selection_sha256"] = sha256_value(tampered_selection)
    write_jsonl(selection_path, tampered_selection)
    write_json(summary_path, tampered_summary)
    with pytest.raises(ContractError, match="fixed-seed generator"):
        audit_confirmation_data(output)
    write_jsonl(selection_path, original_selection)
    write_json(summary_path, original_summary)

    request_path = tmp_path / "one_request.jsonl"
    write_jsonl(request_path, [public_rows[0]])
    first_image = output / public_rows[0]["input"]["frame_paths"][0]
    original_png = first_image.read_bytes()
    first_image.write_bytes(original_png + b"substituted")
    import rgb_model_confirmation.inference as inference_module

    binding_value = load_json(tmp_path / "binding.json")
    fixture_backend = _FixtureBackend(
        binding=binding_value, condition_role="candidate_model"
    )
    monkeypatch.setattr(
        inference_module,
        "load_backend",
        lambda **_: fixture_backend,
    )
    try:
        with pytest.raises(ContractError, match="model-visible RGB input"):
            run_inference(
                request_path=request_path,
                dataset_root=output,
                runtime_binding_path=tmp_path / "binding.json",
                output_path=tmp_path / "must_not_exist.jsonl",
                condition_role="candidate_model",
            )
    finally:
        first_image.write_bytes(original_png)

    private_rows = copy.deepcopy(original_private)
    public_rows[0]["input"]["actions"][0] = "MOVE_UP"
    hashes = [
        sha256_file(output / relative)
        for relative in public_rows[0]["input"]["frame_paths"]
    ]
    public_rows[0]["input_sha256"] = _input_sha(
        "fresh_main", public_rows[0]["input"]["actions"], hashes
    )
    for row in private_rows:
        if row["episode_id"] == public_rows[0]["episode_id"]:
            row["input_sha256"] = public_rows[0]["input_sha256"]
    write_jsonl(public_path, public_rows)
    write_jsonl(private_path, private_rows)
    with pytest.raises(ContractError, match="public actions"):
        audit_confirmation_data(output)


def test_model_neutral_backend_is_bound_and_image_count_is_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _smoke_dataset(tmp_path)
    request = read_jsonl(data / "public" / "fresh_main.jsonl")[0]
    request_path = tmp_path / "one_request.jsonl"
    write_jsonl(request_path, [request])
    binding = load_json(tmp_path / "binding.json")

    import rgb_model_confirmation.inference as inference_module

    backend = _FixtureBackend(
        binding=binding, condition_role="candidate_model"
    )
    monkeypatch.setattr(inference_module, "load_backend", lambda **_: backend)
    output_path = tmp_path / "generic_backend_response.jsonl"
    summary = run_inference(
        request_path=request_path,
        dataset_root=data,
        runtime_binding_path=tmp_path / "binding.json",
        output_path=output_path,
        condition_role="candidate_model",
    )
    rows = read_jsonl(output_path)
    assert summary["shard_count"] == 1
    assert len(backend.requests) == 1
    assert rows[0]["condition_role"] == "candidate_model"
    assert rows[0]["observed_image_count"] == len(
        request["input"]["frame_paths"]
    )
    assert rows[0]["model_identity_sha256"] == binding["conditions"][
        "candidate_model"
    ]["identity_sha256"]
    assert rows[0]["backend_sha256"] == binding["conditions"][
        "candidate_model"
    ]["backend_sha256"]
    assert rows[0]["raw_text"] != rows[0]["answer_text"]

    extra_field_rows = copy.deepcopy(rows)
    extra_field_rows[0]["api_key"] = "must-not-be-persisted"
    with pytest.raises(ContractError, match="exact schema"):
        _validate_response_identity(
            extra_field_rows,
            labels=read_jsonl(data / "scorer_only" / "fresh_main.jsonl")[:1],
            panel="fresh_main",
            condition_role="candidate_model",
            binding=binding,
            config=load_config(),
            allow_mock=False,
        )

    polluted_checkpoint = tmp_path / "polluted_checkpoint.jsonl"
    write_jsonl(polluted_checkpoint, extra_field_rows)
    before_polluted_resume = len(backend.requests)
    with pytest.raises(ContractError, match="fields differ from schema"):
        run_inference(
            request_path=request_path,
            dataset_root=data,
            runtime_binding_path=tmp_path / "binding.json",
            output_path=polluted_checkpoint,
            condition_role="candidate_model",
        )
    assert len(backend.requests) == before_polluted_resume

    resumed = run_inference(
        request_path=request_path,
        dataset_root=data,
        runtime_binding_path=tmp_path / "binding.json",
        output_path=output_path,
        condition_role="candidate_model",
    )
    assert resumed["generated_count"] == 0
    assert resumed["resumed_count"] == 1
    assert len(backend.requests) == 1

    wrong_identity = _FixtureBackend(
        binding=binding,
        condition_role="candidate_model",
        wrong_identity=True,
    )
    monkeypatch.setattr(
        inference_module, "load_backend", lambda **_: wrong_identity
    )
    with pytest.raises(ContractError, match="backend identity differs"):
        run_inference(
            request_path=request_path,
            dataset_root=data,
            runtime_binding_path=tmp_path / "binding.json",
            output_path=tmp_path / "wrong_identity.jsonl",
            condition_role="candidate_model",
        )

    wrong_count = _FixtureBackend(
        binding=binding,
        condition_role="candidate_model",
        image_count_offset=-1,
    )
    monkeypatch.setattr(inference_module, "load_backend", lambda **_: wrong_count)
    with pytest.raises(ContractError, match="observe every registered image"):
        run_inference(
            request_path=request_path,
            dataset_root=data,
            runtime_binding_path=tmp_path / "binding.json",
            output_path=tmp_path / "wrong_count.jsonl",
            condition_role="candidate_model",
        )

    leaked_request = copy.deepcopy(request)
    leaked_request["input"]["hidden_hint"] = "must never enter a model request"
    leaked_path = tmp_path / "request_with_extra_field.jsonl"
    write_jsonl(leaked_path, [leaked_request])
    schema_backend = _FixtureBackend(
        binding=binding, condition_role="candidate_model"
    )
    monkeypatch.setattr(
        inference_module, "load_backend", lambda **_: schema_backend
    )
    with pytest.raises(ContractError, match="exact schema"):
        run_inference(
            request_path=leaked_path,
            dataset_root=data,
            runtime_binding_path=tmp_path / "binding.json",
            output_path=tmp_path / "must_not_run_extra_field.jsonl",
            condition_role="candidate_model",
        )
    assert schema_backend.requests == []


def test_resume_preflights_every_existing_row_before_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A corrupt later row must not permit regeneration of an earlier gap."""

    data = _smoke_dataset(tmp_path)
    # final_frame_only has exactly one visible image, which makes this an
    # adversarial check for Python's True == 1 behaviour as well as bool fields.
    requests = read_jsonl(data / "public" / "final_frame_only.jsonl")[:2]
    assert len(requests) == 2
    request_path = tmp_path / "two_requests.jsonl"
    write_jsonl(request_path, requests)
    binding = load_json(tmp_path / "binding.json")

    import rgb_model_confirmation.inference as inference_module

    initial_backend = _FixtureBackend(
        binding=binding, condition_role="candidate_model"
    )
    monkeypatch.setattr(
        inference_module, "load_backend", lambda **_: initial_backend
    )
    output_path = tmp_path / "resume_checkpoint.jsonl"
    run_inference(
        request_path=request_path,
        dataset_root=data,
        runtime_binding_path=tmp_path / "binding.json",
        output_path=output_path,
        condition_role="candidate_model",
    )

    complete_rows = {row["request_id"]: row for row in read_jsonl(output_path)}
    corruptions = (
        ("model_identity_sha256", "f" * 64),
        ("expected_image_count", True),
        ("observed_image_count", True),
        ("mock", 0),
        ("evidence_eligible", 1),
    )
    for field, value in corruptions:
        rows_by_id = copy.deepcopy(complete_rows)
        rows_by_id.pop(requests[0]["request_id"])
        rows_by_id[requests[1]["request_id"]][field] = value
        write_jsonl(output_path, list(rows_by_id.values()))
        corrupt_checkpoint = output_path.read_bytes()

        resumed_backend = _FixtureBackend(
            binding=binding, condition_role="candidate_model"
        )
        monkeypatch.setattr(
            inference_module, "load_backend", lambda **_: resumed_backend
        )
        with pytest.raises(ContractError, match="checkpoint differs"):
            run_inference(
                request_path=request_path,
                dataset_root=data,
                runtime_binding_path=tmp_path / "binding.json",
                output_path=output_path,
                condition_role="candidate_model",
            )
        assert resumed_backend.requests == []
        assert output_path.read_bytes() == corrupt_checkpoint


def test_fixed_scoring_and_rule_use_end_to_end(tmp_path: Path) -> None:
    data = _smoke_dataset(tmp_path)
    responses = tmp_path / "responses"
    responses.mkdir()
    for panel in (
        "fresh_main",
        "visual_ood",
        "final_frame_only",
        "empty_visual_evidence",
    ):
        labels = data / "scorer_only" / f"{panel}.jsonl"
        for condition_role in ("candidate_model", "reference_model"):
            _mock_responses(
                label_path=labels,
                output_path=responses / f"{panel}__{condition_role}.jsonl",
                task="rule",
                mode="gold",
                condition_role=condition_role,
                runtime_binding_path=tmp_path / "binding.json",
            )
    build_rule_use_panel(
        source_labels_path=data / "scorer_only" / "rule_use_sources.jsonl",
        main_candidate_responses_path=(
            responses / "fresh_main__candidate_model.jsonl"
        ),
        public_output_path=data / "public" / "rule_use.jsonl",
        private_output_path=data / "scorer_only" / "rule_use.jsonl",
    )
    for label in read_jsonl(data / "scorer_only" / "rule_use.jsonl"):
        assert parse_next_state_completion(
            json.dumps(label["expected_under_true_rule"])
        )
        if label["expected_under_supplied_rule"] is not None:
            assert parse_next_state_completion(
                json.dumps(label["expected_under_supplied_rule"])
            )
    _mock_responses(
        label_path=data / "scorer_only" / "rule_use.jsonl",
        output_path=responses / "rule_use__candidate_model.jsonl",
        task="rule_use",
        mode="true",
        condition_role="candidate_model",
    )
    results = score_experiment(
        dataset_root=data,
        responses_root=responses,
        runtime_binding_path=tmp_path / "binding.json",
        output_json=tmp_path / "results.json",
        output_markdown=tmp_path / "report.md",
        allow_smoke=True,
        allow_mock=True,
    )
    assert results["primary"]["estimate"] == 1.0
    assert results["performance_gate"] is None
    assert results["formal"] is False
    assert results["evidence_eligible"] is False
    assert results["provenance"]["source_index_episode_count"] == 1
    assert results["provenance"]["source_index_manifest_count"] == 2
    assert results["provenance"]["machine_verified_training_lineage"] is False
    assert results["rule_use"]["fixed_total_requests"] == 40
    assert "intervention_consistency" in results["rule_use"]
    report_text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "仅限链路自检" in report_text
    assert "完整性声明为条件" in report_text
    with pytest.raises(ContractError, match="refuses a smoke"):
        score_experiment(
            dataset_root=data,
            responses_root=responses,
            runtime_binding_path=tmp_path / "binding.json",
            output_json=tmp_path / "should_not_exist.json",
            output_markdown=tmp_path / "should_not_exist.md",
        )
    labels = read_jsonl(data / "scorer_only" / "fresh_main.jsonl")
    mock_rows = read_jsonl(responses / "fresh_main__candidate_model.jsonl")
    binding = json.loads((tmp_path / "binding.json").read_text(encoding="utf-8"))
    with pytest.raises(ContractError, match="mock"):
        _validate_response_identity(
            mock_rows,
            labels=labels,
            panel="fresh_main",
            condition_role="candidate_model",
            binding=binding,
            config=load_config(),
            allow_mock=False,
        )
    for invalid_mock_value in (None, "true", 1):
        formally_claimed = copy.deepcopy(mock_rows)
        formally_claimed[0]["mock"] = invalid_mock_value
        formally_claimed[0]["evidence_eligible"] = True
        with pytest.raises(ContractError, match="formal response"):
            _validate_response_identity(
                formally_claimed,
                labels=labels,
                panel="fresh_main",
                condition_role="candidate_model",
                binding=binding,
                config=load_config(),
                allow_mock=False,
            )
    empty_labels = read_jsonl(data / "scorer_only" / "empty_visual_evidence.jsonl")
    empty_rows = read_jsonl(
        responses / "empty_visual_evidence__candidate_model.jsonl"
    )
    empty_rows[0]["expected_image_count"] = True
    empty_rows[0]["observed_image_count"] = True
    with pytest.raises(ContractError, match="image count"):
        _validate_response_identity(
            empty_rows,
            labels=empty_labels,
            panel="empty_visual_evidence",
            condition_role="candidate_model",
            binding=binding,
            config=load_config(),
            allow_mock=True,
        )
    tampered_identity = copy.deepcopy(mock_rows)
    tampered_identity[0]["model_identity_sha256"] = "f" * 64
    with pytest.raises(ContractError, match="runtime identity differs"):
        _validate_response_identity(
            tampered_identity,
            labels=labels,
            panel="fresh_main",
            condition_role="candidate_model",
            binding=binding,
            config=load_config(),
            allow_mock=True,
        )
    private_rule_use = data / "scorer_only" / "rule_use.jsonl"
    tampered = read_jsonl(private_rule_use)
    old = tampered[0]["expected_under_true_rule"]["red_door"]
    tampered[0]["expected_under_true_rule"]["red_door"] = (
        "open" if old == "closed" else "closed"
    )
    write_jsonl(private_rule_use, tampered)
    with pytest.raises(ContractError, match="private label differs"):
        audit_rule_use_panel(
            source_labels_path=data / "scorer_only" / "rule_use_sources.jsonl",
            main_candidate_responses_path=(
                responses / "fresh_main__candidate_model.jsonl"
            ),
            public_path=data / "public" / "rule_use.jsonl",
            private_path=private_rule_use,
            formal=False,
        )


def test_incomplete_inference_is_validity_failure(tmp_path: Path) -> None:
    data = _smoke_dataset(tmp_path)
    labels = data / "scorer_only" / "fresh_main.jsonl"
    responses = tmp_path / "incomplete.jsonl"
    _mock_responses(
        label_path=labels,
        output_path=responses,
        task="rule",
        mode="gold",
    )
    rows = read_jsonl(responses)
    write_jsonl(responses, rows[:-1])
    from rgb_model_confirmation.scoring import _score_panel

    with pytest.raises(ContractError, match="incomplete"):
        _score_panel(read_jsonl(labels), read_jsonl(responses))
