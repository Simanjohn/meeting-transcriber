"""Tests for bundled-model resolution used by the packaged Windows build."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core import paths as core_paths, transcriber  # noqa: E402


def _make_model(models_dir: Path, name: str) -> Path:
    folder = models_dir / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.bin").write_bytes(b"fake model")
    (folder / "config.json").write_text("{}", encoding="utf-8")
    return folder


class BundledModelPathTests(unittest.TestCase):
    def test_app_dir_is_project_root_when_running_from_source(self):
        self.assertEqual(transcriber.app_dir(), APP_ROOT)
        self.assertTrue((transcriber.app_dir() / "main.py").is_file())

    def test_frozen_app_dir_is_next_to_the_exe(self):
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "MeetingTranscriber.exe"
            exe.write_bytes(b"")
            with patch.object(sys, "frozen", True, create=True), patch.object(
                sys, "executable", str(exe)
            ):
                self.assertEqual(transcriber.app_dir(), Path(td))
                self.assertEqual(transcriber.models_directory(), Path(td) / "models")
                # The legacy prototype word list is never looked up outside the app.
                self.assertEqual(core_paths._project_root(), Path(td))

    def test_models_directory_env_override(self):
        with tempfile.TemporaryDirectory() as td:
            with patch.dict(os.environ, {transcriber.ENV_MODELS_DIR: td}):
                self.assertEqual(transcriber.models_directory(), Path(td))
            with patch.dict(os.environ, {transcriber.ENV_MODELS_DIR: "   "}):
                self.assertEqual(
                    transcriber.models_directory(), transcriber.app_dir() / "models"
                )

    def test_bundled_model_path_requires_model_bin(self):
        with tempfile.TemporaryDirectory() as td:
            models = Path(td)
            self.assertIsNone(transcriber.bundled_model_path("base.en", models))
            empty = models / "base.en"
            empty.mkdir()
            (empty / "config.json").write_text("{}", encoding="utf-8")
            self.assertIsNone(transcriber.bundled_model_path("base.en", models))
            _make_model(models, "base.en")
            self.assertEqual(
                transcriber.bundled_model_path("base.en", models), models / "base.en"
            )
            self.assertIsNone(transcriber.bundled_model_path("tiny.en", models))


class DefaultTranscriberTests(unittest.TestCase):
    def test_both_models_bundled_use_their_paths(self):
        with tempfile.TemporaryDirectory() as td:
            models = Path(td)
            base = _make_model(models, "base.en")
            tiny = _make_model(models, "tiny.en")
            tr = transcriber.default_transcriber(fast_live=False, models_dir=models)
            self.assertIsInstance(tr, transcriber.Transcriber)
            self.assertEqual(tr.model_path, base)
            self.assertEqual(tr.live_model_path, tiny)
            self.assertEqual(tr.model_size, "base.en")
            self.assertEqual(tr.live_model_size, "tiny.en")
            self.assertFalse(tr.fast_live)
            self.assertIsNone(tr._model)  # nothing is loaded until load() runs

    def test_only_base_bundled_still_uses_bundled_base(self):
        with tempfile.TemporaryDirectory() as td:
            models = Path(td)
            base = _make_model(models, "base.en")
            tr = transcriber.default_transcriber(fast_live=True, models_dir=models)
            self.assertEqual(tr.model_path, base)
            self.assertIsNone(tr.live_model_path)
            self.assertEqual(tr.live_model_size, "tiny.en")
            self.assertTrue(tr.fast_live)

    def test_no_bundled_models_falls_back_to_huggingface_cache_names(self):
        with tempfile.TemporaryDirectory() as td:
            tr = transcriber.default_transcriber(fast_live=True, models_dir=Path(td))
            self.assertIsNone(tr.model_path)
            self.assertIsNone(tr.live_model_path)
            self.assertEqual(tr.model_size, "base.en")
            self.assertEqual(tr.live_model_size, "tiny.en")
            self.assertTrue(tr.local_files_only)

    def test_env_override_is_used_without_explicit_models_dir(self):
        with tempfile.TemporaryDirectory() as td:
            models = Path(td)
            base = _make_model(models, "base.en")
            _make_model(models, "tiny.en")
            with patch.dict(os.environ, {transcriber.ENV_MODELS_DIR: str(models)}):
                tr = transcriber.default_transcriber()
            self.assertEqual(tr.model_path, base)
            self.assertEqual(tr.live_model_path, models / "tiny.en")


if __name__ == "__main__":
    unittest.main()
