"""Tests for Tekyerema text cleaning and augmentation."""

import tempfile
import unittest
from pathlib import Path

from tekyerema.data import augment_chunks, clean_text, load_local_corpus


class CleanTextTests(unittest.TestCase):
    def test_lowercases_and_collapses_whitespace(self):
        self.assertEqual(clean_text("  Hello \t  WORLD  "), "hello world")

    def test_normalizes_open_vowels(self):
        self.assertEqual(clean_text("Ɛyɛ sɛn?"), "eye sen?")
        self.assertEqual(clean_text("Ɔdɔ"), "odo")
        self.assertEqual(clean_text("mɔɔ"), "moo")

    def test_strips_inline_comments(self):
        self.assertEqual(clean_text("hello world # crowdsource note"), "hello world")

    def test_strips_urls(self):
        self.assertEqual(clean_text("check www.example.com now"), "check now")
        self.assertEqual(clean_text("https://example.com/a?b=1 test"), "test")

    def test_empty_and_whitespace_only(self):
        self.assertEqual(clean_text(""), "")
        self.assertEqual(clean_text("   \n\t "), "")

    def test_full_cleanup_example(self):
        self.assertEqual(
            clean_text("  Ɛyɛ  sɛn? # informal greeting "),
            "eye sen?",
        )


class AugmentChunksTests(unittest.TestCase):
    def test_long_text_gets_prefix_and_suffix_chunks(self):
        text = "one two three four five six seven"
        self.assertEqual(
            augment_chunks([text]),
            [text, "one two three four", "four five six seven"],
        )

    def test_exactly_six_words_is_augmented(self):
        text = "one two three four five six"
        self.assertEqual(
            augment_chunks([text]),
            [text, "one two three four", "three four five six"],
        )

    def test_short_text_is_left_unchanged(self):
        text = "one two three four five"
        self.assertEqual(augment_chunks([text]), [text])

    def test_multiple_texts_are_augmented_in_order(self):
        texts = [
            "alpha beta gamma delta epsilon zeta",
            "short phrase here",
        ]
        self.assertEqual(
            augment_chunks(texts),
            [
                texts[0],
                "alpha beta gamma delta",
                "gamma delta epsilon zeta",
                texts[1],
            ],
        )

    def test_empty_text_is_preserved(self):
        self.assertEqual(augment_chunks([""]), [""])


class LoadLocalCorpusTests(unittest.TestCase):
    def _write_corpus(self, lines):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        path = Path(tmpdir.name) / "corpus.txt"
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    def test_missing_file_returns_empty_list(self):
        self.assertEqual(load_local_corpus("does-not-exist.txt", 10), [])

    def test_filters_short_and_duplicate_lines(self):
        path = self._write_corpus(
            [
                "one two three four five six",
                "alpha beta gamma",
                "short line",
                "ONE TWO THREE FOUR FIVE SIX",
                "hello world again",
                "HELLO WORLD AGAIN",
            ]
        )
        chunks = load_local_corpus(path, target_chunks=3)
        self.assertEqual(len(chunks), 3)
        self.assertTrue(all(chunk in {
            "one two three four five six",
            "one two three four",
            "three four five six",
            "alpha beta gamma",
            "hello world again",
        } for chunk in chunks))

    def test_caps_augmented_chunks_to_target(self):
        path = self._write_corpus(
            [
                "one two three four five six",
                "alpha beta gamma delta epsilon zeta",
            ]
        )
        self.assertEqual(len(load_local_corpus(path, target_chunks=2)), 2)
        self.assertEqual(len(load_local_corpus(path, target_chunks=1)), 1)

    def test_repeats_chunks_when_below_target(self):
        path = self._write_corpus(["alpha beta gamma"])
        chunks = load_local_corpus(path, target_chunks=5)
        self.assertEqual(chunks, ["alpha beta gamma"] * 5)

    def test_loading_is_deterministic(self):
        path = self._write_corpus(
            [
                "one two three four five six",
                "alpha beta gamma",
                "delta epsilon zeta eta theta iota",
            ]
        )
        first = load_local_corpus(path, target_chunks=6)
        second = load_local_corpus(path, target_chunks=6)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
