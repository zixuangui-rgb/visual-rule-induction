"""Dependency-free contract tests for the J0.5 visual observer."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest


OBSERVER_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "switchdoor_bridge"
    / "observer.py"
)
HEAVY_MODULES = ("torch", "numpy", "torchvision", "PIL")
HEAVY_BEFORE_IMPORT = {
    name for name in HEAVY_MODULES if name in sys.modules
}
SPEC = importlib.util.spec_from_file_location("j05_observer_for_test", OBSERVER_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("could not load observer module")
OBSERVER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = OBSERVER
SPEC.loader.exec_module(OBSERVER)
HEAVY_AFTER_IMPORT = {
    name for name in HEAVY_MODULES if name in sys.modules
}


class DecodeProbeLogitsTests(unittest.TestCase):
    def test_joint_door_decode_and_all_fields(self) -> None:
        logits = [[-10.0] * 7 for _ in range(49)]
        logits[8][0] = 3.0
        logits[9][1] = 4.0
        logits[10][2] = 5.0
        logits[11][3] = 1.0
        logits[12][4] = 7.0  # red joint index 12*2+1
        logits[13][5] = 8.0  # blue joint index 13*2+0
        logits[14][6] = 1.0

        self.assertEqual(
            OBSERVER.decode_probe_logits(logits),
            {
                "agent_position": 8,
                "red_switch_position": 9,
                "blue_switch_position": 10,
                "red_door_position": 12,
                "red_door_state": 1,
                "blue_door_position": 13,
                "blue_door_state": 0,
            },
        )

    def test_ties_match_first_index_torch_argmax_semantics(self) -> None:
        logits = [[0.0] * 7 for _ in range(49)]
        self.assertEqual(
            OBSERVER.decode_probe_logits(logits),
            {
                "agent_position": 0,
                "red_switch_position": 0,
                "blue_switch_position": 0,
                "red_door_position": 0,
                "red_door_state": 0,
                "blue_door_position": 0,
                "blue_door_state": 0,
            },
        )

    def test_shape_and_finiteness_fail_closed(self) -> None:
        with self.assertRaises(OBSERVER.ObserverContractError):
            OBSERVER.decode_probe_logits([[0.0] * 7 for _ in range(48)])
        with self.assertRaises(OBSERVER.ObserverContractError):
            OBSERVER.decode_probe_logits([[0.0] * 6 for _ in range(49)])
        logits = [[0.0] * 7 for _ in range(49)]
        logits[0][0] = float("nan")
        with self.assertRaises(OBSERVER.ObserverContractError):
            OBSERVER.decode_probe_logits(logits)


class IdentityTests(unittest.TestCase):
    def test_frozen_identity_constants_are_well_formed(self) -> None:
        self.assertEqual(
            OBSERVER.PROBE_SEEDS,
            (2026072901, 2026072902, 2026072903),
        )
        self.assertFalse(hasattr(OBSERVER, "PROBE_HEAD_SHA256"))
        self.assertEqual(len(OBSERVER.VJEPA_SOURCE_COMMIT), 40)
        self.assertEqual(len(OBSERVER.VJEPA_CHECKPOINT_SHA256), 64)
        self.assertEqual(OBSERVER.EXPECTED_IMAGE_SIZE, (896, 896))
        self.assertEqual(OBSERVER.NATIVE_PATCH_GRID, (24, 24))
        self.assertEqual(OBSERVER.POOL_GRID, (7, 7))

    def test_observer_requires_config_supplied_probe_paths_and_hashes(self) -> None:
        common = {
            "source_root": "/nonexistent/source",
            "checkpoint_path": "/nonexistent/checkpoint",
            "cache_dir": "/tmp/cache",
        }
        with self.assertRaisesRegex(
            OBSERVER.ObserverContractError,
            "probe_paths.*config",
        ):
            OBSERVER.VJEPAProbeObserver(**common)
        with self.assertRaisesRegex(
            OBSERVER.ObserverContractError,
            "expected_probe_sha256.*config",
        ):
            OBSERVER.VJEPAProbeObserver(
                **common,
                probe_paths={
                    seed: f"/tmp/seed_{seed}.pt"
                    for seed in OBSERVER.PROBE_SEEDS
                },
            )

    def test_module_import_does_not_import_heavy_dependencies(self) -> None:
        # Other tests in a combined process may already have imported one of
        # these modules.  The relevant contract is that importing observer.py
        # introduces none of them.
        self.assertEqual(HEAVY_AFTER_IMPORT, HEAVY_BEFORE_IMPORT)


if __name__ == "__main__":
    unittest.main()
