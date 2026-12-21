"""Tests for Tekyerema vectorizer artifact export."""

import json
import tempfile
import unittest
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from tekyerema.export import save_vectorizer_artifacts

SAMPLE_TEXTS = [
    "me ma wo akye",
    "me pɛ sika",
    "good morning friend",
    "abeg send the momo number",
    "chale make we go",
]


class SaveVectorizerArtifactsTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.root = Path(self.tmpdir.name)

        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 3), sublinear_tf=True
        )
        self.vectorizer.fit(SAMPLE_TEXTS)
        self.pipeline = Pipeline([("vectorizer", self.vectorizer)])

    def test_writes_expected_json_structure(self):
        output_path = self.root / "nested" / "vocab.json"
        returned = save_vectorizer_artifacts(self.pipeline, output_path)

        self.assertEqual(returned, output_path)
        self.assertTrue(output_path.is_file())

        payload = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(
            set(payload), {"ngram_range", "sublinear_tf", "vocab", "idf"}
        )
        self.assertEqual(payload["ngram_range"], [2, 3])
        self.assertIs(payload["sublinear_tf"], True)
        self.assertIsInstance(payload["vocab"], dict)
        self.assertIsInstance(payload["idf"], list)

    def test_vocabulary_matches_fitted_vectorizer(self):
        output_path = self.root / "vocab.json"
        save_vectorizer_artifacts(self.pipeline, output_path)
        payload = json.loads(output_path.read_text(encoding="utf-8"))

        expected = {key: int(value) for key, value in self.vectorizer.vocabulary_.items()}
        self.assertEqual(payload["vocab"], expected)
        self.assertTrue(all(isinstance(value, int) for value in payload["vocab"].values()))

    def test_idf_matches_fitted_vectorizer(self):
        output_path = self.root / "vocab.json"
        save_vectorizer_artifacts(self.pipeline, output_path)
        payload = json.loads(output_path.read_text(encoding="utf-8"))

        expected_idf = self.vectorizer.idf_.astype("float32").tolist()
        self.assertEqual(len(payload["idf"]), len(self.vectorizer.vocabulary_))
        self.assertEqual(len(payload["idf"]), len(expected_idf))
        for actual, expected in zip(payload["idf"], expected_idf):
            self.assertAlmostEqual(actual, expected, places=6)

    def test_overwrites_existing_artifact(self):
        output_path = self.root / "vocab.json"
        output_path.write_text("stale", encoding="utf-8")
        save_vectorizer_artifacts(self.pipeline, output_path)
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertIn("vocab", payload)


if __name__ == "__main__":
    unittest.main()
