"""Generate fresh paired Switch-Door panels and audit their semantics."""

from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from visual_rule_baseline.core import (
    ALL_RULES,
    Action,
    Color,
    Episode,
    RuleConfig,
    WorldState,
    compatible_rules,
    execute,
    spec_from_mapping,
    state_from_mapping,
    step,
)
from visual_rule_baseline.dataset import ScenarioShell, build_shell
from visual_rule_baseline.renderer import (
    audit_rendered_state,
    decode_own_png_rgb,
    default_renderer_config,
    encode_png_rgb,
    render_png,
)

from .common import (
    ContractError,
    load_json,
    read_jsonl,
    sha256_file,
    sha256_value,
    write_json,
    write_jsonl,
)
from .config import config_sha256, load_config
from .identity import (
    geometry_orbit_sha256,
    layout_sha256,
    public_history_sha256,
    validate_runtime_binding,
)


def _generator_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Build only the model-free shell-generator input from this protocol.

    The shared ``build_shell`` implementation needs a small data mapping.  It
    must not load the legacy parent experiment config, whose model/training
    fields are irrelevant to this confirmation protocol.
    """

    data = config["data"]
    family = data["generation_family"]
    contract = data["generator_contract"]
    return {
        "data": {
            "splits": {
                "train": {
                    "layout_family": family["layout_family"],
                    "action_family": family["action_family"],
                }
            },
            "layout_families": contract["layout_families"],
            "action_families": contract["action_families"],
            "seeds": {
                "train": int(data["generation_seed"]),
                "opaque_ids": int(data["opaque_id_seed"]),
            },
            "history_contract": contract["history_length"],
        }
    }


def _token(prefix: str, *parts: object) -> str:
    payload = "|".join(str(item) for item in parts).encode("utf-8")
    return f"{prefix}_{hashlib.sha256(payload).hexdigest()[:20]}"


def _episodes_for_shell(
    shell: ScenarioShell, *, opaque_seed: int
) -> tuple[Episode, Episode, Episode, Episode]:
    episodes: list[Episode] = []
    for rule in ALL_RULES:
        episodes.append(
            Episode(
                episode_id=_token(
                    "ep", opaque_seed, shell.scenario_group_id, rule.config_id.value
                ),
                scenario_group_id=shell.scenario_group_id,
                root_family_id=shell.root_family_id,
                split=shell.split,
                rule=rule,
                spec=shell.spec,
                actions=shell.actions,
                states=execute(shell.spec, shell.actions, rule),
                template_name=shell.template_name,
            )
        )
    return tuple(episodes)  # type: ignore[return-value]


def _audit_symbolic_group(episodes: Sequence[Episode]) -> None:
    if {item.rule.config_id.value for item in episodes} != {"C0", "C1", "C2", "C3"}:
        raise ContractError("a root does not contain C0-C3 exactly once")
    terminal = {sha256_value(item.states[-1].to_dict()) for item in episodes}
    if len(terminal) != 1:
        raise ContractError("paired C0-C3 histories do not share the terminal state")
    for episode in episodes:
        if compatible_rules(episode.spec, episode.actions, episode.states) != (
            episode.rule,
        ):
            raise ContractError("a generated history does not uniquely identify its rule")
        if any(state.terminated for state in episode.states):
            raise ContractError("diagnostic history reached the goal")
    final = episodes[0].states[-1]
    if not final.red_door_open or not final.blue_door_open:
        raise ContractError("paired history does not end with both doors open")


def _source_sets(source_index: Mapping[str, Any]) -> dict[str, set[str]]:
    records = source_index.get("records")
    if not isinstance(records, list) or not records:
        raise ContractError("source overlap index has no records")
    result = {
        "layout_sha256": set(),
        "geometry_orbit_sha256": set(),
        "public_history_sha256": set(),
        "png_sha256": set(),
    }
    for row in records:
        if not isinstance(row, Mapping):
            raise ContractError("source overlap record is not an object")
        for key in ("layout_sha256", "geometry_orbit_sha256", "public_history_sha256"):
            value = row.get(key)
            if not isinstance(value, str):
                raise ContractError(f"source overlap record lacks {key}")
            result[key].add(value)
        images = row.get("png_sha256")
        if not isinstance(images, list) or any(not isinstance(item, str) for item in images):
            raise ContractError("source overlap record has invalid png hashes")
        result["png_sha256"].update(images)
    return result


def _store_png(output: Path, png: bytes) -> tuple[str, str]:
    digest = hashlib.sha256(png).hexdigest()
    relative = f"images/{digest}.png"
    destination = output / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.read_bytes() != png:
            raise ContractError("content-addressed PNG collision")
    else:
        destination.write_bytes(png)
    return relative, digest


def _render_episode(
    episode: Episode,
    *,
    renderer_config: Mapping[str, Any] | None = None,
) -> tuple[list[bytes], list[bytes], list[str]]:
    rgbs: list[bytes] = []
    pngs: list[bytes] = []
    hashes: list[str] = []
    for state in episode.states:
        rgb, png = render_png(
            episode.spec,
            state,
            renderer="salient",
            resolution=896,
            config=renderer_config,
        )
        audit_rendered_state(
            episode.spec,
            state,
            rgb,
            renderer="salient",
            resolution=896,
            config=renderer_config,
        )
        rgbs.append(rgb)
        pngs.append(png)
        hashes.append(hashlib.sha256(png).hexdigest())
    return rgbs, pngs, hashes


def _ood_renderer_config(config: Mapping[str, Any]) -> dict[str, Any]:
    renderer = default_renderer_config()
    registered = config["data"]["visual_ood"]["neutral_color_map"]
    reverse = {
        tuple(value): key for key, value in renderer["palette"].items()
    }
    for source_text, target in registered.items():
        source = tuple(int(item) for item in source_text.split(","))
        palette_key = reverse.get(source)
        if palette_key is None:
            raise ContractError(f"OOD source color is not registered: {source_text}")
        renderer["palette"][palette_key] = list(target)
    protected = {"red", "blue", "agent", "goal"}
    base = default_renderer_config()["palette"]
    if any(renderer["palette"][key] != base[key] for key in protected):
        raise ContractError("OOD transform changed a protected semantic color")
    return renderer


def _input_sha(panel: str, actions: Sequence[str], png_hashes: Sequence[str]) -> str:
    return sha256_value(
        {"panel": panel, "actions": list(actions), "png_sha256": list(png_hashes)}
    )


def _public_row(
    *,
    panel: str,
    episode: Episode,
    frame_paths: Sequence[str],
    actions: Sequence[str],
    png_hashes: Sequence[str],
) -> dict[str, Any]:
    if len(frame_paths) != len(actions) + 1 or len(frame_paths) != len(png_hashes):
        raise ContractError("public history is misaligned")
    request_id = f"{panel}:{episode.episode_id}"
    return {
        "schema_version": "rgb-model-confirmation-request-v1",
        "request_id": request_id,
        "episode_id": episode.episode_id,
        "panel": panel,
        "input_sha256": _input_sha(panel, actions, png_hashes),
        "input": {"frame_paths": list(frame_paths), "actions": list(actions)},
    }


def _private_row(
    *, panel: str, episode: Episode, public: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "schema_version": "rgb-model-confirmation-label-v1",
        "request_id": public["request_id"],
        "episode_id": episode.episode_id,
        "scenario_group_id": episode.scenario_group_id,
        "root_family_id": episode.root_family_id,
        "panel": panel,
        "input_sha256": public["input_sha256"],
        "expected_image_count": len(public["input"]["frame_paths"]),
        "config_id": episode.rule.config_id.value,
        "target": episode.rule.public_dict(),
        "world_spec": episode.spec.to_dict(),
        "actions": [action.value for action in episode.actions],
        "states": [state.to_dict() for state in episode.states],
        "template_name": episode.template_name,
    }


def _ranked_roots(roots: Iterable[str], seed: int) -> list[str]:
    return sorted(roots, key=lambda root: hashlib.sha256(f"{seed}|{root}".encode()).hexdigest())


def _evaluate_fresh_candidate(
    shell: ScenarioShell,
    *,
    seen: Mapping[str, set[str]],
    opaque_seed: int,
) -> tuple[dict[str, Any] | None, str | None]:
    """Apply the one canonical first-acceptable predicate to a shell.

    Generation and audit both call this function.  Keeping one predicate is
    important: an auditor that validates only the roots that were eventually
    selected cannot detect that an earlier eligible root was skipped.
    """

    layout = layout_sha256(shell.spec.to_dict())
    orbit = geometry_orbit_sha256(shell.spec.to_dict())
    static_rejection = _static_fresh_rejection(layout, orbit, seen)
    if static_rejection is not None:
        return None, static_rejection

    episodes = _episodes_for_shell(shell, opaque_seed=opaque_seed)
    _audit_symbolic_group(episodes)
    rendered: list[tuple[list[bytes], list[str]]] = []
    histories: set[str] = set()
    png_hashes: set[str] = set()
    visible_sequences: set[tuple[str, ...]] = set()
    for episode in episodes:
        _, pngs, episode_hashes = _render_episode(episode)
        history = public_history_sha256(
            [action.value for action in episode.actions], episode_hashes
        )
        histories.add(history)
        png_hashes.update(episode_hashes)
        visible_sequences.add(tuple(episode_hashes))
        rendered.append((pngs, episode_hashes))
    visible_rejection = _visible_fresh_rejection(
        histories, png_hashes, visible_sequences, seen
    )
    if visible_rejection is not None:
        return None, visible_rejection
    return {
        "layout_sha256": layout,
        "geometry_orbit_sha256": orbit,
        "public_history_sha256": histories,
        "png_sha256": png_hashes,
        "episodes": episodes,
        "rendered": rendered,
    }, None


def _static_fresh_rejection(
    layout: str, orbit: str, seen: Mapping[str, set[str]]
) -> str | None:
    if layout in seen["layout_sha256"]:
        return "layout_sha256"
    if orbit in seen["geometry_orbit_sha256"]:
        return "geometry_orbit_sha256"
    return None


def _visible_fresh_rejection(
    histories: set[str],
    png_hashes: set[str],
    visible_sequences: set[tuple[str, ...]],
    seen: Mapping[str, set[str]],
) -> str | None:
    if histories & seen["public_history_sha256"]:
        return "public_history_sha256"
    if png_hashes & seen["png_sha256"]:
        return "png_sha256"
    if len(visible_sequences) != 4:
        return "non_unique_rendered_history"
    return None


def _register_fresh_candidate(
    seen: dict[str, set[str]], evidence: Mapping[str, Any]
) -> None:
    seen["layout_sha256"].add(str(evidence["layout_sha256"]))
    seen["geometry_orbit_sha256"].add(
        str(evidence["geometry_orbit_sha256"])
    )
    seen["public_history_sha256"].update(evidence["public_history_sha256"])
    seen["png_sha256"].update(evidence["png_sha256"])


def _replay_first_acceptable_indices(
    config: Mapping[str, Any],
    source_sets: Mapping[str, set[str]],
    *,
    candidate_indices: Sequence[int],
    main_public: Mapping[str, Mapping[str, Any]],
    main_private: Mapping[str, Mapping[str, Any]],
    input_hashes: Mapping[str, Sequence[str]],
) -> list[int]:
    """Replay skipped candidates and bind selected ones to audited output.

    Selected candidates reuse their registered frame hashes; the later exact
    renderer audit proves those bytes are the deterministic render.  Only
    skipped candidates need fresh rendering here.  This preserves the full
    first-acceptable guarantee without doubling formal audit cost.
    """

    generator = _generator_config(config)
    seen = {key: set(values) for key, values in source_sets.items()}
    accepted: list[int] = []
    declared = set(candidate_indices)
    target_roots = len(candidate_indices)
    for candidate_index in range(int(config["data"]["candidate_pool"])):
        shell = build_shell(generator, "train", candidate_index)
        layout = layout_sha256(shell.spec.to_dict())
        orbit = geometry_orbit_sha256(shell.spec.to_dict())
        static_rejection = _static_fresh_rejection(layout, orbit, seen)
        if static_rejection is not None:
            if candidate_index in declared:
                raise ContractError(
                    "selection manifest includes a non-fresh candidate"
                )
            continue

        if candidate_index in declared:
            rows = [
                row
                for row in main_private.values()
                if row.get("root_family_id") == shell.root_family_id
            ]
            if len(rows) != 4:
                raise ContractError(
                    "selected candidate does not map to one complete output root"
                )
            histories: set[str] = set()
            png_hashes: set[str] = set()
            visible_sequences: set[tuple[str, ...]] = set()
            for row in rows:
                episode_id = str(row["episode_id"])
                public = main_public.get(episode_id)
                hashes = input_hashes.get(episode_id)
                if public is None or hashes is None:
                    raise ContractError(
                        "selected candidate lacks registered public evidence"
                    )
                sequence = tuple(hashes)
                histories.add(
                    public_history_sha256(public["input"]["actions"], sequence)
                )
                png_hashes.update(sequence)
                visible_sequences.add(sequence)
            visible_rejection = _visible_fresh_rejection(
                histories, png_hashes, visible_sequences, seen
            )
            evidence: dict[str, Any] | None = (
                None
                if visible_rejection is not None
                else {
                    "layout_sha256": layout,
                    "geometry_orbit_sha256": orbit,
                    "public_history_sha256": histories,
                    "png_sha256": png_hashes,
                }
            )
        else:
            evidence, _ = _evaluate_fresh_candidate(
                shell,
                seen=seen,
                opaque_seed=int(config["data"]["opaque_id_seed"]),
            )
        if evidence is None:
            if candidate_index in declared:
                raise ContractError(
                    "selection manifest includes an ineligible candidate"
                )
            continue
        if candidate_index not in declared:
            raise ContractError(
                "selection manifest is not the fixed-seed first-acceptable sequence"
            )
        accepted.append(candidate_index)
        _register_fresh_candidate(seen, evidence)
        if len(accepted) == target_roots:
            return accepted
    raise ContractError(
        f"only {len(accepted)} fresh roots survived while replaying selection"
    )


def build_confirmation_data(
    *,
    runtime_binding_path: str | Path,
    source_index_path: str | Path,
    output_dir: str | Path,
    smoke_roots: int | None = None,
) -> dict[str, Any]:
    """Build all rule-inference panels; never loads or queries the model."""

    config = load_config()
    binding = load_json(runtime_binding_path)
    source_index = load_json(source_index_path)
    if not isinstance(binding, Mapping) or not isinstance(source_index, Mapping):
        raise ContractError("runtime binding/source index is malformed")
    validate_runtime_binding(binding)
    if binding.get("protocol_id") != config["protocol_id"]:
        raise ContractError("runtime binding belongs to another protocol")
    if binding.get("experiment_config_sha256") != config_sha256(config):
        raise ContractError("runtime binding predates the current experiment config")
    source_path = Path(source_index_path).expanduser().resolve()
    if binding.get("source_index_sha256") != sha256_file(source_path):
        raise ContractError("source index differs from the frozen runtime binding")
    if binding.get("source_index_content_sha256") != source_index.get(
        "content_sha256"
    ):
        raise ContractError("source index content differs from runtime binding")
    source_sets = _source_sets(source_index)
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    formal_roots = int(config["data"]["fresh_main_roots"])
    target_roots = formal_roots if smoke_roots is None else int(smoke_roots)
    if target_roots <= 0 or target_roots > formal_roots:
        raise ContractError("smoke_roots must lie between 1 and the formal root count")

    generator = _generator_config(config)
    accepted: list[
        tuple[
            int,
            ScenarioShell,
            tuple[Episode, ...],
            list[tuple[list[bytes], list[str]]],
        ]
    ] = []
    seen = {key: set(values) for key, values in source_sets.items()}
    candidate_pool = int(config["data"]["candidate_pool"])
    rejection_counts: Counter[str] = Counter()
    for candidate_index in range(candidate_pool):
        if len(accepted) >= target_roots:
            break
        shell = build_shell(generator, "train", candidate_index)
        evidence, rejection = _evaluate_fresh_candidate(
            shell,
            seen=seen,
            opaque_seed=int(config["data"]["opaque_id_seed"]),
        )
        if evidence is None:
            if rejection is None:  # pragma: no cover - defensive contract
                raise AssertionError("rejected candidate has no reason")
            rejection_counts[rejection] += 1
            continue
        accepted.append(
            (
                candidate_index,
                shell,
                evidence["episodes"],
                evidence["rendered"],
            )
        )
        _register_fresh_candidate(seen, evidence)
    if len(accepted) != target_roots:
        raise ContractError(
            f"only {len(accepted)} fresh roots survived from {candidate_pool} candidates"
        )

    main_public: list[dict[str, Any]] = []
    main_private: list[dict[str, Any]] = []
    episode_objects: dict[str, Episode] = {}
    main_paths: dict[str, list[str]] = {}
    main_hashes: dict[str, list[str]] = {}
    selection_rows: list[dict[str, Any]] = []
    for candidate_index, shell, episodes, rendered in accepted:
        selection_rows.append(
            {
                "candidate_index": candidate_index,
                "scenario_group_id": shell.scenario_group_id,
                "root_family_id": shell.root_family_id,
                "split": shell.split,
                "template_name": shell.template_name,
                "world_spec_sha256": sha256_value(shell.spec.to_dict()),
                "actions_sha256": sha256_value(
                    [action.value for action in shell.actions]
                ),
                "layout_sha256": layout_sha256(shell.spec.to_dict()),
                "geometry_orbit_sha256": geometry_orbit_sha256(
                    shell.spec.to_dict()
                ),
            }
        )
        for episode, (pngs, png_hashes) in zip(episodes, rendered, strict=True):
            paths = [_store_png(output, png)[0] for png in pngs]
            public = _public_row(
                panel="fresh_main",
                episode=episode,
                frame_paths=paths,
                actions=[action.value for action in episode.actions],
                png_hashes=png_hashes,
            )
            main_public.append(public)
            main_private.append(_private_row(panel="fresh_main", episode=episode, public=public))
            episode_objects[episode.episode_id] = episode
            main_paths[episode.episode_id] = paths
            main_hashes[episode.episode_id] = png_hashes

    roots = _ranked_roots(
        {row["root_family_id"] for row in main_private},
        int(config["data"]["subset_seed"]),
    )
    scale = target_roots / formal_roots
    ood_count = min(target_roots, max(1, round(config["data"]["visual_ood_roots"] * scale)))
    history_count = min(target_roots, max(1, round(config["data"]["history_diagnostic_roots"] * scale)))
    rule_use_count = min(history_count, max(1, round(config["data"]["rule_use_roots"] * scale)))
    ood_roots = set(roots[:ood_count])
    history_roots = set(roots[:history_count])
    rule_use_roots = set(roots[:rule_use_count])

    ood_public: list[dict[str, Any]] = []
    ood_private: list[dict[str, Any]] = []
    ood_renderer = _ood_renderer_config(config)
    for row in main_private:
        if row["root_family_id"] not in ood_roots:
            continue
        episode = episode_objects[row["episode_id"]]
        _, pngs, hashes = _render_episode(episode, renderer_config=ood_renderer)
        paths = [_store_png(output, png)[0] for png in pngs]
        public = _public_row(
            panel="visual_ood",
            episode=episode,
            frame_paths=paths,
            actions=[action.value for action in episode.actions],
            png_hashes=hashes,
        )
        ood_public.append(public)
        ood_private.append(_private_row(panel="visual_ood", episode=episode, public=public))

    blank_rgb = bytes((224, 228, 232)) * (896 * 896)
    blank_png = encode_png_rgb(blank_rgb, 896)
    blank_path, blank_hash = _store_png(output, blank_png)
    final_public: list[dict[str, Any]] = []
    final_private: list[dict[str, Any]] = []
    empty_public: list[dict[str, Any]] = []
    empty_private: list[dict[str, Any]] = []
    for row in main_private:
        if row["root_family_id"] not in history_roots:
            continue
        episode = episode_objects[row["episode_id"]]
        final = _public_row(
            panel="final_frame_only",
            episode=episode,
            frame_paths=[main_paths[episode.episode_id][-1]],
            actions=[],
            png_hashes=[main_hashes[episode.episode_id][-1]],
        )
        empty = _public_row(
            panel="empty_visual_evidence",
            episode=episode,
            frame_paths=[blank_path],
            actions=[],
            png_hashes=[blank_hash],
        )
        final_public.append(final)
        final_private.append(_private_row(panel="final_frame_only", episode=episode, public=final))
        empty_public.append(empty)
        empty_private.append(_private_row(panel="empty_visual_evidence", episode=episode, public=empty))

    rule_use_sources = [
        row for row in main_private if row["root_family_id"] in rule_use_roots
    ]
    for panel, public_rows, private_rows in (
        ("fresh_main", main_public, main_private),
        ("visual_ood", ood_public, ood_private),
        ("final_frame_only", final_public, final_private),
        ("empty_visual_evidence", empty_public, empty_private),
    ):
        write_jsonl(output / "public" / f"{panel}.jsonl", public_rows)
        write_jsonl(output / "scorer_only" / f"{panel}.jsonl", private_rows)
    write_jsonl(output / "scorer_only" / "rule_use_sources.jsonl", rule_use_sources)
    write_jsonl(output / "scorer_only" / "selection.jsonl", selection_rows)
    write_json(
        output / "scorer_only" / "source_overlap_index.snapshot.json",
        source_index,
    )
    write_json(
        output / "scorer_only" / "subsets.json",
        {
            "ranked_roots": roots,
            "visual_ood_roots": sorted(ood_roots),
            "history_diagnostic_roots": sorted(history_roots),
            "rule_use_roots": sorted(rule_use_roots),
        },
    )
    summary = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "formal": smoke_roots is None,
        "runtime_binding_sha256": binding.get("binding_sha256"),
        "source_index_sha256": sha256_file(source_path),
        "source_index_content_sha256": source_index.get("content_sha256"),
        "selection_sha256": sha256_value(selection_rows),
        "experiment_config_sha256": config_sha256(config),
        "panels": {
            "fresh_main": {"roots": target_roots, "requests": len(main_public)},
            "visual_ood": {"roots": ood_count, "requests": len(ood_public)},
            "final_frame_only": {"roots": history_count, "requests": len(final_public)},
            "empty_visual_evidence": {"roots": history_count, "requests": len(empty_public)},
            "rule_use_sources": {"roots": rule_use_count, "episodes": len(rule_use_sources)},
        },
        "rejection_counts": dict(sorted(rejection_counts.items())),
        "freshness_audit": {
            "required_keys": config["data"]["required_source_overlap_keys"],
            "selected_overlap_count": 0,
        },
        "performance_gate": None,
    }
    write_json(output / "dataset_summary.json", summary)
    audit_confirmation_data(output, config=config, expected_formal=smoke_roots is None)
    return summary


def _assert_public_safe(row: Mapping[str, Any]) -> None:
    if set(row) != {
        "schema_version",
        "request_id",
        "episode_id",
        "panel",
        "input_sha256",
        "input",
    }:
        raise ContractError("public RGB request fields differ from the exact schema")
    source = row.get("input")
    if not isinstance(source, Mapping) or set(source) != {
        "frame_paths",
        "actions",
    }:
        raise ContractError("public RGB input fields differ from the exact schema")
    serialized = str(row)
    forbidden = (
        "switch_mapping",
        "door_response",
        "config_id",
        "world_spec",
        "states",
        "root_family_id",
    )
    if any(item in serialized for item in forbidden):
        raise ContractError("public request contains scorer-only semantics")


def audit_confirmation_data(
    output_dir: str | Path,
    *,
    config: Mapping[str, Any] | None = None,
    expected_formal: bool | None = None,
) -> dict[str, Any]:
    """Fail closed only for evidence-corrupting problems, never low accuracy."""

    active = dict(config or load_config())
    output = Path(output_dir).expanduser().resolve()
    summary = load_json(output / "dataset_summary.json")
    if (
        not isinstance(summary, Mapping)
        or summary.get("protocol_id") != active["protocol_id"]
        or summary.get("experiment_config_sha256") != config_sha256(active)
    ):
        raise ContractError("dataset summary differs from the active scientific config")
    if expected_formal is not None and summary.get("formal") is not expected_formal:
        raise ContractError("dataset formal/smoke identity differs")
    source_index = load_json(
        output / "scorer_only" / "source_overlap_index.snapshot.json"
    )
    if not isinstance(source_index, Mapping):
        raise ContractError("source-index snapshot is malformed")
    source_payload = {
        key: value for key, value in source_index.items() if key != "content_sha256"
    }
    if source_index.get("content_sha256") != sha256_value(source_payload):
        raise ContractError("source-index snapshot self-hash differs")
    if summary.get("source_index_content_sha256") != source_index.get(
        "content_sha256"
    ):
        raise ContractError("dataset summary and source-index snapshot differ")
    source_sets = _source_sets(source_index)
    counts: dict[str, int] = {}
    public_by_panel: dict[str, dict[str, Mapping[str, Any]]] = {}
    private_by_panel: dict[str, dict[str, Mapping[str, Any]]] = {}
    input_hashes: dict[str, dict[str, list[str]]] = {}
    for panel in (
        "fresh_main",
        "visual_ood",
        "final_frame_only",
        "empty_visual_evidence",
    ):
        public = read_jsonl(output / "public" / f"{panel}.jsonl")
        private = read_jsonl(output / "scorer_only" / f"{panel}.jsonl")
        public_ids = {row.get("request_id") for row in public}
        private_ids = {row.get("request_id") for row in private}
        if len(public_ids) != len(public) or len(private_ids) != len(private):
            raise ContractError(f"duplicate request ID in {panel}")
        if public_ids != private_ids:
            raise ContractError(f"public/private denominators differ in {panel}")
        class_counts = Counter(row.get("config_id") for row in private)
        if set(class_counts) != {"C0", "C1", "C2", "C3"} or len(set(class_counts.values())) != 1:
            raise ContractError(f"{panel} is not exactly C0-C3 balanced")
        panel_public: dict[str, Mapping[str, Any]] = {}
        panel_private: dict[str, Mapping[str, Any]] = {}
        panel_hashes: dict[str, list[str]] = {}
        for row in public:
            _assert_public_safe(row)
            episode_id = row.get("episode_id")
            if not isinstance(episode_id, str) or episode_id in panel_public:
                raise ContractError(f"invalid/duplicate episode in public {panel}")
            if (
                row.get("schema_version")
                != "rgb-model-confirmation-request-v1"
                or row.get("panel") != panel
                or row.get("request_id") != f"{panel}:{episode_id}"
            ):
                raise ContractError(f"public row identity differs in {panel}")
            source = row.get("input")
            if not isinstance(source, Mapping):
                raise ContractError("public input is malformed")
            frames = source.get("frame_paths")
            actions = source.get("actions")
            if not isinstance(frames, list) or not isinstance(actions, list):
                raise ContractError("public frame/action list is malformed")
            if len(frames) != len(actions) + 1:
                raise ContractError("public history is misaligned")
            hashes: list[str] = []
            for relative in frames:
                image = (output / str(relative)).resolve()
                try:
                    image.relative_to(output)
                except ValueError as exc:
                    raise ContractError("frame path escapes dataset root") from exc
                if not image.is_file():
                    raise ContractError(f"missing public frame: {image}")
                hashes.append(sha256_file(image))
            if row.get("input_sha256") != _input_sha(panel, actions, hashes):
                raise ContractError(f"public input fingerprint differs in {panel}")
            panel_public[episode_id] = row
            panel_hashes[episode_id] = hashes
        for row in private:
            episode_id = row.get("episode_id")
            if not isinstance(episode_id, str) or episode_id in panel_private:
                raise ContractError(f"invalid/duplicate episode in private {panel}")
            public_row = panel_public.get(episode_id)
            if public_row is None:
                raise ContractError(f"private episode has no public row in {panel}")
            if (
                row.get("schema_version")
                != "rgb-model-confirmation-label-v1"
                or row.get("request_id") != public_row.get("request_id")
                or row.get("panel") != panel
                or row.get("input_sha256") != public_row.get("input_sha256")
                or row.get("expected_image_count")
                != len(public_row["input"]["frame_paths"])
            ):
                raise ContractError(f"private/public input identity differs in {panel}")
            try:
                row_rule = RuleConfig.from_public_mapping(row["target"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ContractError(f"private target is malformed in {panel}") from exc
            if row.get("config_id") != row_rule.config_id.value:
                raise ContractError(f"private config_id/target differ in {panel}")
            panel_private[episode_id] = row
        public_by_panel[panel] = panel_public
        private_by_panel[panel] = panel_private
        input_hashes[panel] = panel_hashes
        counts[panel] = len(public)
    expected = active["panels"]
    if summary.get("formal") is True:
        for panel in counts:
            if counts[panel] != int(expected[panel]["episodes"]):
                raise ContractError(f"formal denominator differs for {panel}")

    main_public = public_by_panel["fresh_main"]
    main_private = private_by_panel["fresh_main"]
    roots: dict[str, list[Mapping[str, Any]]] = {}
    root_orbits: dict[str, str] = {}
    for episode_id, private in main_private.items():
        public = main_public[episode_id]
        spec_value = private.get("world_spec")
        if not isinstance(spec_value, Mapping):
            raise ContractError("main private row lacks world_spec")
        layout = layout_sha256(spec_value)
        orbit = geometry_orbit_sha256(spec_value)
        actions = public["input"]["actions"]
        if actions != private.get("actions"):
            raise ContractError("fresh-main public actions differ from private replay")
        hashes = input_hashes["fresh_main"][episode_id]
        history = public_history_sha256(actions, hashes)
        overlaps = {
            "layout_sha256": layout in source_sets["layout_sha256"],
            "geometry_orbit_sha256": orbit
            in source_sets["geometry_orbit_sha256"],
            "public_history_sha256": history
            in source_sets["public_history_sha256"],
            "png_sha256": bool(set(hashes) & source_sets["png_sha256"]),
        }
        if any(overlaps.values()):
            raise ContractError(
                f"fresh-main source overlap at {episode_id}: "
                f"{sorted(key for key, value in overlaps.items() if value)}"
            )
        root = str(private["root_family_id"])
        roots.setdefault(root, []).append(private)
        previous = root_orbits.setdefault(root, orbit)
        if previous != orbit:
            raise ContractError("one root contains multiple geometry orbits")
    if len(set(root_orbits.values())) != len(root_orbits):
        raise ContractError("fresh-main roots share a D4/color-swap geometry orbit")

    selection_rows = read_jsonl(output / "scorer_only" / "selection.jsonl")
    if (
        len(selection_rows) != len(roots)
        or summary.get("selection_sha256") != sha256_value(selection_rows)
    ):
        raise ContractError("selection manifest count or fingerprint differs")
    candidate_indices = [row.get("candidate_index") for row in selection_rows]
    if (
        any(
            not isinstance(index, int) or isinstance(index, bool) or index < 0
            for index in candidate_indices
        )
        or candidate_indices != sorted(set(candidate_indices))
    ):
        raise ContractError("selection candidate indices are not unique and increasing")
    replayed_indices = _replay_first_acceptable_indices(
        active,
        source_sets,
        candidate_indices=candidate_indices,
        main_public=main_public,
        main_private=main_private,
        input_hashes=input_hashes["fresh_main"],
    )
    if candidate_indices != replayed_indices:
        raise ContractError(
            "selection manifest is not the fixed-seed first-acceptable sequence"
        )
    generator = _generator_config(active)
    expected_selection_roots: set[str] = set()
    for row, candidate_index in zip(
        selection_rows, candidate_indices, strict=True
    ):
        shell = build_shell(generator, "train", candidate_index)
        expected_row = {
            "candidate_index": candidate_index,
            "scenario_group_id": shell.scenario_group_id,
            "root_family_id": shell.root_family_id,
            "split": shell.split,
            "template_name": shell.template_name,
            "world_spec_sha256": sha256_value(shell.spec.to_dict()),
            "actions_sha256": sha256_value(
                [action.value for action in shell.actions]
            ),
            "layout_sha256": layout_sha256(shell.spec.to_dict()),
            "geometry_orbit_sha256": geometry_orbit_sha256(
                shell.spec.to_dict()
            ),
        }
        if row != expected_row:
            raise ContractError("selection manifest differs from fixed-seed generator")
        expected_selection_roots.add(shell.root_family_id)
    if expected_selection_roots != set(roots):
        raise ContractError("selected fixed-seed roots differ from fresh-main roots")
    selection_by_root = {
        str(row["root_family_id"]): row for row in selection_rows
    }
    if len(selection_by_root) != len(selection_rows):
        raise ContractError("selection manifest contains duplicate roots")

    for root, rows in roots.items():
        if len(rows) != 4 or {row["config_id"] for row in rows} != {
            "C0",
            "C1",
            "C2",
            "C3",
        }:
            raise ContractError(f"main root is not a complete C0-C3 block: {root}")
        specs = {sha256_value(row["world_spec"]) for row in rows}
        actions = {sha256_value(row["actions"]) for row in rows}
        terminal = {sha256_value(row["states"][-1]) for row in rows}
        if len(specs) != 1 or len(actions) != 1 or len(terminal) != 1:
            raise ContractError("paired main root changed spec/actions/terminal state")
        registered = selection_by_root[root]
        representative = rows[0]
        if (
            sha256_value(representative["world_spec"])
            != registered["world_spec_sha256"]
            or sha256_value(representative["actions"])
            != registered["actions_sha256"]
            or layout_sha256(representative["world_spec"])
            != registered["layout_sha256"]
            or geometry_orbit_sha256(representative["world_spec"])
            != registered["geometry_orbit_sha256"]
            or any(
                row.get("scenario_group_id")
                != registered["scenario_group_id"]
                or row.get("template_name") != registered["template_name"]
                for row in rows
            )
        ):
            raise ContractError(
                "fresh-main root content differs from its fixed-seed selection"
            )
        for row in rows:
            spec = spec_from_mapping(row["world_spec"])
            states = tuple(state_from_mapping(value) for value in row["states"])
            episode_actions = tuple(Action(value) for value in row["actions"])
            rule = RuleConfig.from_public_mapping(row["target"])
            if row.get("config_id") != rule.config_id.value:
                raise ContractError("main config_id differs from target rule")
            if states != execute(spec, episode_actions, rule):
                raise ContractError(
                    "persisted main trajectory is not the canonical executor replay"
                )
            if any(state.terminated for state in states):
                raise ContractError("persisted main trajectory terminates early")
            if not states[-1].red_door_open or not states[-1].blue_door_open:
                raise ContractError("persisted main trajectory does not end with both doors open")
            if compatible_rules(spec, episode_actions, states) != (rule,):
                raise ContractError("persisted main history is not uniquely solvable")

    ood_renderer = _ood_renderer_config(active)
    for panel, renderer_config in (
        ("fresh_main", None),
        ("visual_ood", ood_renderer),
    ):
        for episode_id, private in private_by_panel[panel].items():
            spec = spec_from_mapping(private["world_spec"])
            states = [state_from_mapping(value) for value in private["states"]]
            frame_paths = public_by_panel[panel][episode_id]["input"]["frame_paths"]
            if public_by_panel[panel][episode_id]["input"]["actions"] != private[
                "actions"
            ]:
                raise ContractError(f"public/private actions differ in {panel}")
            if len(states) != len(frame_paths):
                raise ContractError(f"symbolic/frame count differs in {panel}")
            for state, relative in zip(states, frame_paths, strict=True):
                payload = (output / relative).read_bytes()
                rgb, width, height = decode_own_png_rgb(payload)
                if (width, height) != (896, 896):
                    raise ContractError("registered frame resolution differs")
                audit_rendered_state(
                    spec,
                    state,
                    rgb,
                    renderer="salient",
                    resolution=896,
                    config=renderer_config,
                )
                expected_rgb, expected_png = render_png(
                    spec,
                    state,
                    renderer="salient",
                    resolution=896,
                    config=renderer_config,
                )
                if rgb != expected_rgb or payload != expected_png:
                    raise ContractError(
                        f"frame is not the exact deterministic symbolic render: {panel}"
                    )

    for panel in ("visual_ood", "final_frame_only", "empty_visual_evidence"):
        for episode_id, private in private_by_panel[panel].items():
            main = main_private.get(episode_id)
            if main is None:
                raise ContractError(f"derived panel episode has no main source: {panel}")
            for key in (
                "scenario_group_id",
                "root_family_id",
                "config_id",
                "target",
                "world_spec",
                "actions",
                "states",
            ):
                if private.get(key) != main.get(key):
                    raise ContractError(f"derived panel changed {key}: {panel}")
            derived_input = public_by_panel[panel][episode_id]["input"]
            main_input = main_public[episode_id]["input"]
            if panel == "visual_ood":
                if derived_input["actions"] != main_input["actions"]:
                    raise ContractError("visual OOD changed actions")
                if derived_input["frame_paths"] == main_input["frame_paths"]:
                    raise ContractError("visual OOD did not change rendered frames")
            elif panel == "final_frame_only":
                if derived_input != {
                    "frame_paths": [main_input["frame_paths"][-1]],
                    "actions": [],
                }:
                    raise ContractError("final-frame control differs from main terminal frame")
            elif derived_input["actions"] != [] or len(derived_input["frame_paths"]) != 1:
                raise ContractError("empty-evidence control is not one frame/zero actions")
    empty_paths = {
        tuple(row["input"]["frame_paths"])
        for row in public_by_panel["empty_visual_evidence"].values()
    }
    if len(empty_paths) != 1:
        raise ContractError("empty-evidence requests do not share one neutral image")
    empty_relative = next(iter(empty_paths))[0]
    empty_rgb, empty_width, empty_height = decode_own_png_rgb(
        (output / empty_relative).read_bytes()
    )
    if (
        (empty_width, empty_height) != (896, 896)
        or empty_rgb != bytes((224, 228, 232)) * (896 * 896)
    ):
        raise ContractError("empty-evidence image is not the registered neutral frame")

    subsets = load_json(output / "scorer_only" / "subsets.json")
    if not isinstance(subsets, Mapping):
        raise ContractError("subset registry is malformed")
    ranked_roots = _ranked_roots(
        roots, int(active["data"]["subset_seed"])
    )
    target_roots = len(roots)
    formal_roots = int(active["data"]["fresh_main_roots"])
    scale = target_roots / formal_roots
    ood_count = min(
        target_roots,
        max(1, round(int(active["data"]["visual_ood_roots"]) * scale)),
    )
    history_count = min(
        target_roots,
        max(
            1,
            round(int(active["data"]["history_diagnostic_roots"]) * scale),
        ),
    )
    rule_count = min(
        history_count,
        max(1, round(int(active["data"]["rule_use_roots"]) * scale)),
    )
    expected_subsets = {
        "ranked_roots": ranked_roots,
        "visual_ood_roots": sorted(ranked_roots[:ood_count]),
        "history_diagnostic_roots": sorted(ranked_roots[:history_count]),
        "rule_use_roots": sorted(ranked_roots[:rule_count]),
    }
    if dict(subsets) != expected_subsets:
        raise ContractError("registered subsets differ from the fixed seeded prefixes")
    actual_ood_roots = {
        str(row["root_family_id"])
        for row in private_by_panel["visual_ood"].values()
    }
    actual_final_roots = {
        str(row["root_family_id"])
        for row in private_by_panel["final_frame_only"].values()
    }
    actual_empty_roots = {
        str(row["root_family_id"])
        for row in private_by_panel["empty_visual_evidence"].values()
    }
    if actual_ood_roots != set(expected_subsets["visual_ood_roots"]):
        raise ContractError("visual-OOD rows differ from the registered subset")
    if (
        actual_final_roots != set(expected_subsets["history_diagnostic_roots"])
        or actual_empty_roots != set(expected_subsets["history_diagnostic_roots"])
    ):
        raise ContractError("history controls differ from the registered subset")

    rule_use_sources = read_jsonl(
        output / "scorer_only" / "rule_use_sources.jsonl"
    )
    registered_rule_roots = set(expected_subsets["rule_use_roots"])
    main_source_rows = {
        row["episode_id"]: row
        for row in main_private.values()
        if row["root_family_id"] in registered_rule_roots
    }
    observed_rule_sources = {
        row["episode_id"]: row for row in rule_use_sources
    }
    if (
        len(observed_rule_sources) != len(rule_use_sources)
        or observed_rule_sources != main_source_rows
        or {str(row["root_family_id"]) for row in rule_use_sources}
        != registered_rule_roots
    ):
        raise ContractError("rule-use sources differ from the preregistered main subset")
    result = {
        "pass": True,
        "formal": bool(summary.get("formal")),
        "counts": counts,
        "independent_main_roots": len(roots),
        "selected_source_overlap_count": 0,
        "renderer_semantic_audit": "all fresh-main and visual-OOD frames passed",
        "performance_gate_checked": False,
    }
    write_json(output / "audit_report.json", result)
    return result


def rule_use_probe_states(
    private_row: Mapping[str, Any], *, switch_color: Color | None = None
) -> list[WorldState]:
    """Two probes jointly expose mapping and open-only/toggle semantics."""

    from visual_rule_baseline.core import spec_from_mapping

    spec = spec_from_mapping(private_row["world_spec"])
    if switch_color is None:
        selector = int(
            hashlib.sha256(str(private_row["root_family_id"]).encode()).hexdigest(),
            16,
        )
        switch_color = Color.RED if selector % 2 == 0 else Color.BLUE
    position = spec.switch_map[Color(switch_color)]
    return [
        WorldState(agent=position, red_door_open=False, blue_door_open=False),
        WorldState(agent=position, red_door_open=True, blue_door_open=True),
    ]


def expected_after(
    private_row: Mapping[str, Any], state: WorldState, rule: RuleConfig
) -> dict[str, Any]:
    from visual_rule_baseline.core import spec_from_mapping

    spec = spec_from_mapping(private_row["world_spec"])
    result = step(spec, state, Action.INTERACT, rule)
    return {
        "agent": result.agent.to_dict(),
        "red_door": "open" if result.red_door_open else "closed",
        "blue_door": "open" if result.blue_door_open else "closed",
        "terminated": result.terminated,
    }
