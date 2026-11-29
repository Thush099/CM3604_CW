"""Unit tests for the core decision logic in ``factcheck.py``.

The full pipeline needs heavy ML dependencies (torch, transformers, spacy,
nltk, numpy). These tests exercise the pure prediction logic instead,
stubbing any heavy dependency that is not installed so the suite runs on a
bare Python install. The stub stemmer only lowercases; every test uses words
whose Porter stems are unchanged, so results match the real dependency.
"""

import random
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _ensure_module(name, **attrs):
    try:
        __import__(name)
    except ImportError:
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        sys.modules[name] = module


class _LowercaseStemmer(object):
    def stem(self, word):
        return word.lower()


_ensure_module("torch")
_ensure_module("spacy")
_ensure_module("numpy", random=types.SimpleNamespace(choice=random.choice))

try:
    from nltk.stem import PorterStemmer  # noqa: F401
except ImportError:
    nltk_pkg = types.ModuleType("nltk")
    nltk_stem = types.ModuleType("nltk.stem")
    nltk_stem.PorterStemmer = _LowercaseStemmer
    nltk_pkg.stem = nltk_stem
    sys.modules["nltk"] = nltk_pkg
    sys.modules["nltk.stem"] = nltk_stem

from factcheck import (  # noqa: E402
    AlwaysEntailedFactChecker,
    RandomGuessFactChecker,
    WordRecallThresholdFactChecker,
)

PARIS_PASSAGE = [{"title": "Paris", "text": "Paris is the capital of France. It is known for the Eiffel Tower."}]


class AlwaysEntailedFactCheckerTest(unittest.TestCase):
    def test_predicts_supported_for_any_input(self):
        checker = AlwaysEntailedFactChecker()
        self.assertEqual(checker.predict("anything at all", PARIS_PASSAGE), "S")
        self.assertEqual(checker.predict("anything at all", []), "S")


class RandomGuessFactCheckerTest(unittest.TestCase):
    def test_returns_a_valid_label(self):
        checker = RandomGuessFactChecker()
        for _ in range(20):
            self.assertIn(checker.predict("fact", PARIS_PASSAGE), ("S", "NS"))


class WordRecallThresholdFactCheckerTest(unittest.TestCase):
    def test_no_passages_is_not_supported(self):
        checker = WordRecallThresholdFactChecker()
        self.assertEqual(checker.predict("paris is a city", []), "NS")

    def test_full_recall_is_supported(self):
        checker = WordRecallThresholdFactChecker(threshold=0.5)
        self.assertEqual(checker.predict("Paris is the capital of France", PARIS_PASSAGE), "S")

    def test_no_overlap_is_not_supported(self):
        checker = WordRecallThresholdFactChecker(threshold=0.5)
        self.assertEqual(checker.predict("quantum computing research", PARIS_PASSAGE), "NS")

    def test_threshold_controls_decision(self):
        # Fact shares 2 of its 4 content words with the best sentence (recall 0.5).
        fact = "Paris is the capital of France, a great place"
        self.assertEqual(WordRecallThresholdFactChecker(threshold=0.5).predict(fact, PARIS_PASSAGE), "S")
        self.assertEqual(WordRecallThresholdFactChecker(threshold=0.51).predict(fact, PARIS_PASSAGE), "NS")

    def test_jaccard_metric_scores_union(self):
        full = WordRecallThresholdFactChecker(threshold=0.3, metric="jaccard")
        self.assertEqual(full.predict("alpha beta gamma", [{"title": "T", "text": "alpha beta gamma."}]), "S")
        low = WordRecallThresholdFactChecker(threshold=0.3, metric="jaccard")
        self.assertEqual(low.predict("alpha beta gamma delta", [{"title": "T", "text": "alpha zeta."}]), "NS")

    def test_title_only_fact_falls_back_to_full_fact(self):
        # "Paris" is dropped as a title token; the checker must fall back and
        # still match rather than give up.
        checker = WordRecallThresholdFactChecker(threshold=0.5)
        self.assertEqual(checker.predict("Paris", PARIS_PASSAGE), "S")

    def test_stopwords_only_fact_is_not_supported(self):
        checker = WordRecallThresholdFactChecker()
        self.assertEqual(checker.predict("the a is of", PARIS_PASSAGE), "NS")

    def test_preprocess_strips_markers_and_stopwords(self):
        checker = WordRecallThresholdFactChecker()
        self.assertEqual(checker.preprocess("<s> The Cat </s>"), {"cat"})
        self.assertEqual(checker.preprocess("cat dog", exclude_tokens={"cat"}), {"dog"})


class WordRecallSearchTest(unittest.TestCase):
    def test_finds_match_in_a_later_passage(self):
        checker = WordRecallThresholdFactChecker(threshold=0.5)
        passages = [
            {"title": "Other", "text": "Cooking involves heat and timing."},
            {"title": "T", "text": "Paris is the capital of France."},
        ]
        self.assertEqual(checker.predict("Paris is the capital of France", passages), "S")

    def test_finds_match_in_a_later_sentence(self):
        checker = WordRecallThresholdFactChecker(threshold=0.5)
        passage = [{"title": "T", "text": "Unrelated opening words here. Paris is the capital of France."}]
        self.assertEqual(checker.predict("Paris is the capital of France", passage), "S")

    def test_no_match_across_passages_is_not_supported(self):
        checker = WordRecallThresholdFactChecker(threshold=0.5)
        passages = [
            {"title": "A", "text": "Cooking involves heat."},
            {"title": "B", "text": "Gardening needs water and sun."},
        ]
        self.assertEqual(checker.predict("Paris is the capital of France", passages), "NS")


if __name__ == "__main__":
    unittest.main()
