"""Dependency-light tests for frozen model bytes and visual transport."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from support import protocol_copy

from switchdoor_mvp.model_backend import (
    BackendError,
    assert_visual_tensor_mapping,
    build_model_asset_manifest,
    local_image_content,
    validate_model_asset_manifest,
)


class _TensorLike:
    def __init__(self, count: int, *, shape: tuple[int, ...] | None = None) -> None:
        self.count = count
        self.shape = shape

    def numel(self) -> int:
        return self.count


class ModelAssetManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.protocol = protocol_copy()

    def make_cache(self, temporary: str) -> tuple[Path, Path]:
        cache = Path(temporary) / "hf-cache"
        revision = str(self.protocol["model"]["revision"])
        snapshot = (
            cache
            / "models--Qwen--Qwen3.5-9B"
            / "snapshots"
            / revision
        )
        snapshot.mkdir(parents=True)
        for name, payload in {
            "config.json": b"{}",
            "tokenizer.json": b"{}",
            "preprocessor_config.json": b"{}",
            "model-00001-of-00001.safetensors": b"weights",
        }.items():
            (snapshot / name).write_bytes(payload)
        return cache, snapshot

    def fake_hub(self, snapshot: Path) -> SimpleNamespace:
        def snapshot_download(**kwargs):
            self.assertEqual(
                kwargs["repo_id"],
                self.protocol["model"]["model_id"],
            )
            self.assertEqual(
                kwargs["revision"],
                self.protocol["model"]["revision"],
            )
            self.assertTrue(kwargs["local_files_only"])
            return str(snapshot)

        return SimpleNamespace(snapshot_download=snapshot_download)

    def test_fake_cache_is_hashed_and_any_asset_change_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            cache, snapshot = self.make_cache(temporary)
            with patch(
                "switchdoor_mvp.model_backend.importlib.import_module",
                return_value=self.fake_hub(snapshot),
            ):
                manifest = build_model_asset_manifest(
                    protocol=self.protocol,
                    cache_dir=cache,
                    local_files_only=True,
                )
            self.assertEqual(manifest["file_count"], 4)
            self.assertTrue(
                all(manifest["required_asset_classes"].values())
            )
            manifest_path = Path(temporary) / "model_asset_manifest.json"
            from switchdoor_mvp.artifacts import atomic_write_json

            atomic_write_json(manifest_path, manifest)
            self.assertEqual(
                validate_model_asset_manifest(
                    manifest_path,
                    cache_dir=cache,
                    protocol=self.protocol,
                ),
                manifest,
            )
            (snapshot / "config.json").write_text(
                '{"changed":true}',
                encoding="utf-8",
            )
            with self.assertRaises(BackendError):
                validate_model_asset_manifest(
                    manifest_path,
                    cache_dir=cache,
                    protocol=self.protocol,
                )

    def test_snapshot_symlink_may_not_escape_the_repo_cache(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            cache, snapshot = self.make_cache(temporary)
            outside = Path(temporary) / "outside.bin"
            outside.write_bytes(b"secret-or-mutable")
            (snapshot / "escape.safetensors").symlink_to(outside)
            with patch(
                "switchdoor_mvp.model_backend.importlib.import_module",
                return_value=self.fake_hub(snapshot),
            ):
                with self.assertRaises(BackendError):
                    build_model_asset_manifest(
                        protocol=self.protocol,
                        cache_dir=cache,
                        local_files_only=True,
                    )


class VisualTransportTests(unittest.TestCase):
    def test_local_image_uses_hugging_face_path_contract(self) -> None:
        self.assertEqual(
            local_image_content("/tmp/frame.png"),
            {"type": "image", "path": "/tmp/frame.png"},
        )
        self.assertEqual(
            assert_visual_tensor_mapping(
                {
                    "input_ids": _TensorLike(4),
                    "pixel_values": _TensorLike(128),
                    "image_grid_thw": _TensorLike(3, shape=(1, 3)),
                },
                expected_image_count=1,
            ),
            ("image_grid_thw", "pixel_values"),
        )
        self.assertEqual(
            assert_visual_tensor_mapping(
                {
                    "input_ids": _TensorLike(4),
                    "pixel_values": _TensorLike(1152),
                    "image_grid_thw": _TensorLike(27, shape=(9, 3)),
                },
                expected_image_count=9,
            ),
            ("image_grid_thw", "pixel_values"),
        )
        with self.assertRaisesRegex(BackendError, "every requested image"):
            assert_visual_tensor_mapping(
                {
                    "input_ids": _TensorLike(4),
                    "pixel_values": _TensorLike(128),
                    "image_grid_thw": _TensorLike(3, shape=(1, 3)),
                },
                expected_image_count=9,
            )
        with self.assertRaisesRegex(BackendError, "image_grid_thw"):
            assert_visual_tensor_mapping(
                {
                    "input_ids": _TensorLike(4),
                    "pixel_values": _TensorLike(128),
                },
                expected_image_count=1,
            )
        with self.assertRaises(BackendError):
            assert_visual_tensor_mapping({"input_ids": _TensorLike(4)})
        with self.assertRaises(BackendError):
            assert_visual_tensor_mapping(
                {
                    "input_ids": _TensorLike(4),
                    "pixel_values": _TensorLike(0),
                }
            )


if __name__ == "__main__":
    unittest.main()
