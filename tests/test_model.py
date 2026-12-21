"""Tests for Tekyerema pipeline construction and training."""

import contextlib
import io
import unittest
import warnings

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline

from tekyerema.config import ClassifierConfig, VectorizerConfig, config
from tekyerema.model import create_pipeline, train_model

SAMPLE_TEXTS = [
    "me ma wo akye",
    "me pɛ sika",
    "good morning friend",
    "good evening friend",
    "abeg send the momo number",
    "chale make we go",
]
SAMPLE_LABELS = ["Twi", "Twi", "English", "English", "Pidgin", "Pidgin"]


class CreatePipelineTests(unittest.TestCase):
    def test_pipeline_structure_and_default_parameters(self):
        pipeline = create_pipeline()
        self.assertIsInstance(pipeline, Pipeline)
        self.assertEqual([name for name, _ in pipeline.steps], ["vectorizer", "clf"])

        vectorizer = pipeline.named_steps["vectorizer"]
        classifier = pipeline.named_steps["clf"]
        self.assertIsInstance(vectorizer, TfidfVectorizer)
        self.assertIsInstance(classifier, SGDClassifier)

        self.assertEqual(vectorizer.analyzer, config.vectorizer.analyzer)
        self.assertEqual(vectorizer.ngram_range, config.vectorizer.ngram_range)
        self.assertEqual(vectorizer.max_features, config.vectorizer.max_features)
        self.assertTrue(vectorizer.sublinear_tf)

        self.assertEqual(classifier.loss, config.classifier.loss)
        self.assertEqual(classifier.alpha, config.classifier.alpha)
        self.assertEqual(classifier.max_iter, config.classifier.max_iter)
        self.assertEqual(classifier.random_state, config.classifier.random_state)

    def test_pipeline_accepts_custom_configs(self):
        vectorizer_cfg = VectorizerConfig(
            ngram_range=(2, 3), max_features=500, sublinear_tf=False
        )
        classifier_cfg = ClassifierConfig(alpha=0.001, max_iter=50, random_state=7)
        pipeline = create_pipeline(vectorizer_cfg, classifier_cfg)

        vectorizer = pipeline.named_steps["vectorizer"]
        classifier = pipeline.named_steps["clf"]
        self.assertEqual(vectorizer.ngram_range, (2, 3))
        self.assertEqual(vectorizer.max_features, 500)
        self.assertFalse(vectorizer.sublinear_tf)
        self.assertEqual(classifier.alpha, 0.001)
        self.assertEqual(classifier.max_iter, 50)
        self.assertEqual(classifier.random_state, 7)

    def test_tiny_synthetic_fit(self):
        pipeline = create_pipeline(
            VectorizerConfig(max_features=500, ngram_range=(2, 3)),
            ClassifierConfig(max_iter=50),
        )
        with warnings.catch_warnings():
            # The config stores dtype as a string; sklearn emits a harmless warning.
            warnings.simplefilter("ignore", UserWarning)
            fitted = pipeline.fit(SAMPLE_TEXTS, SAMPLE_LABELS)

        self.assertIs(fitted, pipeline)
        self.assertEqual(list(pipeline.classes_), ["English", "Pidgin", "Twi"])
        predictions = pipeline.predict(SAMPLE_TEXTS)
        self.assertEqual(len(predictions), len(SAMPLE_TEXTS))
        self.assertTrue(set(predictions).issubset(set(SAMPLE_LABELS)))


class TrainModelTests(unittest.TestCase):
    def test_train_model_fits_and_returns_given_pipeline(self):
        pipeline = create_pipeline(
            VectorizerConfig(max_features=500, ngram_range=(2, 3)),
            ClassifierConfig(max_iter=50),
        )
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore", UserWarning)
            trained = train_model(SAMPLE_TEXTS, SAMPLE_LABELS, pipeline)

        self.assertIs(trained, pipeline)
        self.assertTrue(hasattr(trained.named_steps["clf"], "coef_"))
        self.assertEqual(len(trained.predict(["me ma wo akye"])), 1)

    def test_train_model_builds_default_pipeline_when_omitted(self):
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore", UserWarning)
            trained = train_model(SAMPLE_TEXTS, SAMPLE_LABELS)

        self.assertIsInstance(trained, Pipeline)
        self.assertIn("vectorizer", trained.named_steps)
        self.assertIn("clf", trained.named_steps)
        self.assertTrue(hasattr(trained.named_steps["clf"], "coef_"))


if __name__ == "__main__":
    unittest.main()
