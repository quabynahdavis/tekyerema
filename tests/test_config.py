"""Tests for Tekyerema configuration dataclasses."""

import dataclasses
import re
import unittest
from pathlib import Path

from tekyerema import __version__
from tekyerema.config import (
    ClassifierConfig,
    ConfidenceConfig,
    Config,
    DataConfig,
    LangConfig,
    LocalCorporaConfig,
    ONNXConfig,
    PathConfig,
    PidginConfig,
    QuantizationConfig,
    VectorizerConfig,
    config,
)


class VersionTests(unittest.TestCase):
    def test_version_is_release_string(self):
        self.assertEqual(__version__, "0.1.0")
        self.assertRegex(__version__, r"^\d+\.\d+\.\d+$")


class DataclassTests(unittest.TestCase):
    def test_all_config_dataclasses_are_frozen(self):
        classes = [
            DataConfig,
            LangConfig,
            PidginConfig,
            LocalCorporaConfig,
            VectorizerConfig,
            ClassifierConfig,
            ONNXConfig,
            QuantizationConfig,
            ConfidenceConfig,
            PathConfig,
            Config,
        ]
        for cls in classes:
            with self.subTest(cls=cls.__name__):
                self.assertTrue(dataclasses.is_dataclass(cls))
                self.assertTrue(cls.__dataclass_params__.frozen)

    def test_mutating_frozen_config_raises(self):
        confidence = ConfidenceConfig()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            confidence.threshold = 0.9  # type: ignore[misc]

    def test_default_config_is_aggregate_instance(self):
        self.assertIsInstance(config, Config)
        self.assertIsInstance(config.data, DataConfig)
        self.assertIsInstance(config.confidence, ConfidenceConfig)


class ConfidenceTests(unittest.TestCase):
    def test_default_threshold(self):
        self.assertEqual(ConfidenceConfig().threshold, 0.65)
        self.assertEqual(config.confidence.threshold, 0.65)

    def test_custom_threshold(self):
        confidence = ConfidenceConfig(threshold=0.8)
        self.assertEqual(confidence.threshold, 0.8)

    def test_config_accepts_custom_confidence(self):
        custom = Config(confidence=ConfidenceConfig(threshold=0.9))
        self.assertEqual(custom.confidence.threshold, 0.9)
        # Other sub-configs still fall back to their defaults.
        self.assertEqual(custom.vectorizer, VectorizerConfig())
        self.assertEqual(custom.paths, PathConfig())


class PathTests(unittest.TestCase):
    def test_default_model_paths(self):
        paths = PathConfig()
        self.assertEqual(paths.models_dir, "models")
        self.assertEqual(
            paths.fp32_path, Path("models") / "ghana_lang_router_fp32.onnx"
        )
        self.assertEqual(
            paths.int8_path, Path("models") / "ghana_lang_router_int8.onnx"
        )

    def test_custom_models_dir(self):
        paths = PathConfig(models_dir="artifacts")
        self.assertEqual(
            paths.int8_path, Path("artifacts") / "ghana_lang_router_int8.onnx"
        )


class DefaultsTests(unittest.TestCase):
    def test_language_defaults(self):
        langs = LangConfig()
        self.assertEqual(len(langs.codes), 6)
        self.assertEqual(langs.names, ["Twi", "Ewe", "Ga", "Dagbani", "Hausa", "English"])
        self.assertEqual(langs.langs["twi_Latn"], "Twi")

    def test_local_corpora_defaults(self):
        corpora = LocalCorporaConfig()
        self.assertIn("Ga", corpora.files)
        self.assertIn("Dagbani", corpora.files)
        self.assertIn("Pidgin", corpora.files)
        self.assertEqual(corpora.files["Ga"], ("data/ga.txt", 3200))

    def test_data_split_defaults(self):
        self.assertEqual(config.data.splits, ("dev", "devtest"))
        self.assertEqual(config.data.train_split_ratio, 0.85)


if __name__ == "__main__":
    unittest.main()
