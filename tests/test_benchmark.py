"""Tests for the Tekyerema benchmark helpers."""

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tekyerema.benchmark import CharWbVectorizer, format_results, parse_args
from tekyerema.config import ConfidenceConfig


class CharWbVectorizerTests(unittest.TestCase):
    def _write_vocab(self, *, vocab, idf, sublinear_tf=True, ngram_range=(2, 2)):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        path = Path(tmpdir.name) / "vocab.json"
        path.write_text(
            json.dumps(
                {
                    "ngram_range": list(ngram_range),
                    "sublinear_tf": sublinear_tf,
                    "vocab": vocab,
                    "idf": idf,
                }
            ),
            encoding="utf-8",
        )
        return path

    def test_transform_returns_normalized_row(self):
        path = self._write_vocab(
            vocab={" m": 0, "me": 1, "e ": 2}, idf=[1.0, 1.0, 1.0]
        )
        vectorizer = CharWbVectorizer(path)
        vec = vectorizer.transform("Me")

        self.assertEqual(vec.shape, (1, 3))
        self.assertEqual(vec.dtype, np.float32)
        np.testing.assert_allclose(vec, np.full((1, 3), 1 / math.sqrt(3)), rtol=1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=6)

    def test_transform_normalizes_open_vowels(self):
        path = self._write_vocab(
            vocab={" m": 0, "me": 1, "e ": 2}, idf=[1.0, 1.0, 1.0]
        )
        vectorizer = CharWbVectorizer(path)

        np.testing.assert_array_equal(
            vectorizer.transform("MƐ"), vectorizer.transform("Me")
        )
        np.testing.assert_array_equal(
            vectorizer.transform("MƆ"), vectorizer.transform("Mo")
        )

    def test_transform_lowercases_and_collapses_whitespace(self):
        path = self._write_vocab(
            vocab={" m": 0, "me": 1, "e ": 2}, idf=[1.0, 1.0, 1.0]
        )
        vectorizer = CharWbVectorizer(path)
        np.testing.assert_array_equal(
            vectorizer.transform("   ME   "), vectorizer.transform("me")
        )

    def test_transform_strips_urls(self):
        path = self._write_vocab(
            vocab={" m": 0, "me": 1, "e ": 2}, idf=[1.0, 1.0, 1.0]
        )
        vectorizer = CharWbVectorizer(path)
        vec = vectorizer.transform("https://example.com www.example.com")
        self.assertEqual(vec.shape, (1, 3))
        self.assertFalse(vec.any())

    def test_out_of_vocabulary_text_returns_zeros(self):
        path = self._write_vocab(
            vocab={" m": 0, "me": 1, "e ": 2}, idf=[1.0, 1.0, 1.0]
        )
        vectorizer = CharWbVectorizer(path)
        vec = vectorizer.transform("zzzz")
        self.assertEqual(vec.shape, (1, 3))
        self.assertFalse(vec.any())

    def test_sublinear_tf_and_idf_weighting(self):
        # " aaa " has the 2-gram "aa" twice.
        path = self._write_vocab(
            vocab={" a": 0, "aa": 1, "a ": 2},
            idf=[1.0, 2.0, 3.0],
            sublinear_tf=True,
        )
        vectorizer = CharWbVectorizer(path)
        vec = vectorizer.transform("aaa")[0]

        self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=6)
        expected_tf = 1.0 + math.log(2.0)
        self.assertAlmostEqual(vec[1] / vec[0], 2.0 * expected_tf, places=5)
        self.assertAlmostEqual(vec[2] / vec[0], 3.0, places=5)


class FormatResultsTests(unittest.TestCase):
    def _format(self, results, texts, confidence_cfg=None):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            format_results(results, texts, confidence_cfg)
        return output.getvalue().splitlines()

    def test_threshold_labels_and_boundary(self):
        results = [
            ("Twi", 0.80, 0.5),
            ("English", 0.649, 0.5),
            ("Ga", 0.65, 0.5),
        ]
        lines = self._format(results, ["a", "b", "c"], ConfidenceConfig(threshold=0.65))

        self.assertEqual(len(lines), 5)
        self.assertIn("CONFIDENT", lines[2])
        self.assertIn("UNCERTAIN / CODE-SWITCH", lines[3])
        self.assertIn("CONFIDENT", lines[4])
        self.assertIn("Twi", lines[2])
        self.assertIn("80.0%", lines[2])

    def test_custom_threshold_changes_labels(self):
        results = [("Twi", 0.85, 0.5), ("Ga", 0.90, 0.5)]
        lines = self._format(results, ["a", "b"], ConfidenceConfig(threshold=0.90))

        self.assertIn("UNCERTAIN / CODE-SWITCH", lines[2])
        self.assertIn("CONFIDENT", lines[3])

    def test_defaults_to_configured_threshold(self):
        results = [("Twi", 0.65, 0.5), ("Ga", 0.64, 0.5)]
        lines = self._format(results, ["a", "b"])

        self.assertIn("CONFIDENT", lines[2])
        self.assertIn("UNCERTAIN / CODE-SWITCH", lines[3])


class ParseArgsTests(unittest.TestCase):
    def test_defaults(self):
        with patch("sys.argv", ["benchmark"]):
            args = parse_args()
        self.assertEqual(args.texts, [])
        self.assertIsNone(args.model)
        self.assertEqual(args.warmup, 2)

    def test_short_options(self):
        with patch(
            "sys.argv",
            ["benchmark", "me ma wo akye", "good morning", "-m", "model.onnx", "-w", "5"],
        ):
            args = parse_args()
        self.assertEqual(args.texts, ["me ma wo akye", "good morning"])
        self.assertEqual(args.model, Path("model.onnx"))
        self.assertEqual(args.warmup, 5)

    def test_long_options(self):
        with patch(
            "sys.argv",
            ["benchmark", "hello", "--model", "custom.onnx", "--warmup", "0"],
        ):
            args = parse_args()
        self.assertEqual(args.texts, ["hello"])
        self.assertEqual(args.model, Path("custom.onnx"))
        self.assertEqual(args.warmup, 0)


if __name__ == "__main__":
    unittest.main()
