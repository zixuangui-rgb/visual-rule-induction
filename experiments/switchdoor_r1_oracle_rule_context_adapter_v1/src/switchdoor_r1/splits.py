from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import SPLITS, registered_stratum_count, root_count
from .contracts import ContractError, read_json, read_jsonl


@dataclass(frozen=True, slots=True)
class Stratum:
    topology_family: str
    d4_orientation: str
    palette_slot_permutation: str

    @property
    def stratum_id(self) -> str:
        return (
            f"topology={self.topology_family}|d4={self.d4_orientation}|"
            f"palette={self.palette_slot_permutation}"
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "topology_family": self.topology_family,
            "d4_orientation": self.d4_orientation,
            "palette_slot_permutation": self.palette_slot_permutation,
        }


def _domain_seed(seed: int, domain: str) -> int:
    payload = f"switchdoor-r1:{domain}:{seed}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def registered_strata(config: Mapping[str, Any]) -> tuple[Stratum, ...]:
    values = config["data"]["strata"]
    result = tuple(
        Stratum(str(topology), str(orientation), str(palette))
        for topology in values["topology_family"]
        for orientation in values["d4_orientation"]
        for palette in values["palette_slot_permutation"]
    )
    if len(result) != registered_stratum_count(config) or len(
        {stratum.stratum_id for stratum in result}
    ) != len(result):
        raise ContractError("registered public strata are not a unique Cartesian product")
    return result


def stratum_by_id(config: Mapping[str, Any]) -> dict[str, Stratum]:
    return {stratum.stratum_id: stratum for stratum in registered_strata(config)}


def allocate_strata(config: Mapping[str, Any], split: str) -> list[Stratum]:
    """Return the frozen exactly balanced root-level stratum schedule."""

    if split not in SPLITS:
        raise ContractError(f"unregistered split: {split}")
    strata = registered_strata(config)
    count = root_count(config, split)
    quotient, remainder = divmod(count, len(strata))
    if remainder:
        raise ContractError(f"{split} root count is not divisible by the stratum count")
    schedule = list(strata) * quotient
    generation_seed = int(config["data"]["splits"][split]["generation_seed"])
    rng = random.Random(_domain_seed(generation_seed, "stratum-schedule"))
    rng.shuffle(schedule)
    counts = Counter(stratum.stratum_id for stratum in schedule)
    if set(counts.values()) != {quotient}:
        raise ContractError(f"{split} stratum schedule is not exactly balanced")
    return schedule


def root_to_stratum_map(rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    result: dict[str, str] = {}
    for row in rows:
        root_id = row.get("root_id")
        stratum_id = row.get("stratum_id")
        if not isinstance(root_id, str) or not root_id:
            raise ContractError("root manifest row lacks root_id")
        if not isinstance(stratum_id, str) or not stratum_id:
            raise ContractError(f"root {root_id} lacks stratum_id")
        if root_id in result and result[root_id] != stratum_id:
            raise ContractError(f"root {root_id} maps to multiple strata")
        result[root_id] = stratum_id
    return result


def _require_orbit(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ContractError(f"{label} must be a 64-character SHA-256 identity")
    try:
        int(value, 16)
    except ValueError as error:
        raise ContractError(f"{label} is not hexadecimal") from error
    return value


def _orbits_from_json(value: Any, *, source: Path) -> set[str]:
    if isinstance(value, list):
        return {_require_orbit(item, label=f"orbit in {source}") for item in value}
    if isinstance(value, dict) and isinstance(value.get("orbit_ids"), list):
        return {_require_orbit(item, label=f"orbit in {source}") for item in value["orbit_ids"]}
    raise ContractError(f"prior orbit JSON must be a list or an object with orbit_ids: {source}")


def load_prior_orbit_commitments(runtime: Mapping[str, Any]) -> set[str]:
    """Load only explicitly configured prior identities; never guess sibling paths."""

    declaration = runtime.get("prior_overlap_declaration")
    if declaration not in {"manifests_complete", "fresh_generator_namespace_verified"}:
        raise ContractError("runtime lacks an auditable prior-overlap declaration")
    manifests = runtime.get("prior_orbit_manifests")
    if not isinstance(manifests, list):
        raise ContractError("prior_orbit_manifests must be a list")
    if declaration == "manifests_complete" and not manifests:
        raise ContractError("manifests_complete requires explicit manifests")
    result: set[str] = set()
    for item in manifests:
        source = Path(str(item)).expanduser()
        if not source.is_file():
            raise ContractError(f"prior orbit manifest is missing: {source}")
        if source.suffix == ".jsonl":
            for row in read_jsonl(source):
                orbit = row.get("orbit_id", row.get("visual_orbit_hash"))
                if orbit is None:
                    raise ContractError(f"prior JSONL row lacks an orbit identity: {source}")
                result.add(_require_orbit(orbit, label=f"orbit in {source}"))
        else:
            result.update(_orbits_from_json(read_json(source), source=source))
    return result


def audit_split_isolation(
    manifests: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    config: Mapping[str, Any],
    prior_orbits: set[str] | None = None,
    formal_counts: bool = True,
) -> dict[str, Any]:
    """Fail closed on root/orbit leakage and registered stratum imbalance."""

    if set(manifests) != set(SPLITS):
        raise ContractError("split manifest set differs from train/validation/confirmation")
    allowed_strata = stratum_by_id(config)
    all_roots: set[str] = set()
    all_orbits: set[str] = set()
    prior = set() if prior_orbits is None else set(prior_orbits)
    summary: dict[str, Any] = {}
    expected_per_stratum: dict[str, int] = {}
    for split in SPLITS:
        rows = manifests[split]
        if formal_counts and len(rows) != root_count(config, split):
            raise ContractError(f"{split} root count differs from the registered denominator")
        seen_roots: set[str] = set()
        seen_orbits: set[str] = set()
        counts: Counter[str] = Counter()
        for row in rows:
            if row.get("split") != split:
                raise ContractError(f"{split} manifest contains a cross-split row")
            root_id = row.get("root_id")
            if not isinstance(root_id, str) or not root_id:
                raise ContractError(f"{split} row lacks root_id")
            orbit_id = _require_orbit(row.get("orbit_id"), label=f"orbit for {root_id}")
            stratum_id = row.get("stratum_id")
            if stratum_id not in allowed_strata:
                raise ContractError(f"root {root_id} has an unregistered stratum")
            if root_id in seen_roots or root_id in all_roots:
                raise ContractError(f"duplicate root across manifests: {root_id}")
            if orbit_id in seen_orbits or orbit_id in all_orbits:
                raise ContractError(f"D4 orbit overlaps within/across splits: {orbit_id}")
            if orbit_id in prior:
                raise ContractError(
                    f"D4 orbit overlaps an explicit predecessor commitment: {orbit_id}"
                )
            seen_roots.add(root_id)
            seen_orbits.add(orbit_id)
            counts[str(stratum_id)] += 1
        if formal_counts:
            per_stratum = root_count(config, split) // len(allowed_strata)
            if set(counts) != set(allowed_strata) or set(counts.values()) != {per_stratum}:
                raise ContractError(f"{split} public strata are not exactly balanced")
            expected_per_stratum[split] = per_stratum
        all_roots.update(seen_roots)
        all_orbits.update(seen_orbits)
        summary[split] = {
            "roots": len(seen_roots),
            "orbits": len(seen_orbits),
            "stratum_counts": dict(sorted(counts.items())),
        }
    return {
        "pass": True,
        "split_orbit_disjoint": True,
        "prior_overlap_count": 0,
        "formal_counts": formal_counts,
        "expected_roots_per_stratum": expected_per_stratum,
        "splits": summary,
    }


def parse_stratum_id(value: str) -> Stratum:
    try:
        fields = dict(part.split("=", 1) for part in value.split("|"))
    except ValueError as error:
        raise ContractError(f"invalid stratum ID: {value}") from error
    if set(fields) != {"topology", "d4", "palette"}:
        raise ContractError(f"invalid stratum ID: {value}")
    return Stratum(fields["topology"], fields["d4"], fields["palette"])


def schedule_receipt(config: Mapping[str, Any], split: str) -> dict[str, Any]:
    schedule = allocate_strata(config, split)
    encoded = json.dumps(
        [stratum.stratum_id for stratum in schedule], separators=(",", ":")
    ).encode("utf-8")
    return {
        "split": split,
        "root_count": len(schedule),
        "stratum_count": len({item.stratum_id for item in schedule}),
        "schedule_sha256": hashlib.sha256(encoded).hexdigest(),
    }
