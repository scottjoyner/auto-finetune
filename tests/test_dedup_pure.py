"""Hermetic stdlib tests for src.dedup pure helpers and fail-closed boundaries.

No filesystem, network, model or fleet access. Only pure text/signature math.
The fail-closed assertions pin the rule that an *unfilled* MinHash signature
(empty/whitespace-only input) must never report similarity or enter the LSH
index -- a false "near-duplicate" here would silently drop training data.
"""
from __future__ import annotations

import unittest

from src import dedup


class NormalizeTests(unittest.TestCase):
    def test_lowercases_collapses_whitespace_and_strips(self):
        self.assertEqual(
            dedup._normalize("  Hello   WORLD\n\tAGAIN  "),
            "hello world again",
        )

    def test_empty_stays_empty(self):
        self.assertEqual(dedup._normalize("   \t\n "), "")


class ShingleTests(unittest.TestCase):
    def test_empty_text_has_no_shingles(self):
        self.assertEqual(dedup._shingle(""), [])

    def test_short_text_is_single_shingle(self):
        self.assertEqual(dedup._shingle("abc", k=5), ["abc"])

    def test_exact_length_text_is_single_shingle(self):
        self.assertEqual(dedup._shingle("abcde", k=5), ["abcde"])

    def test_longer_text_slides_k_windows(self):
        self.assertEqual(dedup._shingle("abcde", k=3),
                         ["abc", "bcd", "cde"])

    def test_hash_shingle_is_deterministic_32bit(self):
        h1 = dedup._hash_shingle("abcde")
        h2 = dedup._hash_shingle("abcde")
        self.assertEqual(h1, h2)
        self.assertIsInstance(h1, int)
        self.assertGreaterEqual(h1, 0)
        self.assertLessEqual(h1, 0xFFFFFFFF)
        self.assertNotEqual(h1, dedup._hash_shingle("abcdf"))


class MinHashFailClosedTests(unittest.TestCase):
    def test_empty_text_yields_unfilled_signature(self):
        for text in ("", "   \t\n "):
            with self.subTest(text=text):
                self.assertFalse(dedup.MinHash.from_text(text)._filled)

    def test_unfilled_jaccard_is_zero_against_filled(self):
        filled = dedup.MinHash.from_text("a real session body")
        self.assertTrue(filled._filled)
        self.assertEqual(dedup.MinHash().jaccard(filled), 0.0)

    def test_unfilled_jaccard_is_zero_against_unfilled(self):
        self.assertEqual(dedup.MinHash().jaccard(dedup.MinHash()), 0.0)

    def test_filled_vs_unfilled_is_zero(self):
        filled = dedup.MinHash.from_text("a real session body")
        self.assertEqual(filled.jaccard(dedup.MinHash()), 0.0)

    def test_identical_text_jaccard_is_one(self):
        a = dedup.MinHash.from_text("the quick brown fox jumps")
        b = dedup.MinHash.from_text("the quick brown fox jumps")
        self.assertEqual(a.jaccard(b), 1.0)

    def test_jaccard_is_symmetric(self):
        a = dedup.MinHash.from_text("alpha beta gamma delta")
        b = dedup.MinHash.from_text("alpha beta gamma epsilon")
        self.assertEqual(a.jaccard(b), b.jaccard(a))

    def test_jaccard_bounded_zero_to_one(self):
        a = dedup.MinHash.from_text("alpha beta gamma delta")
        b = dedup.MinHash.from_text("completely different content here")
        self.assertLessEqual(a.jaccard(b), 1.0)
        self.assertGreaterEqual(a.jaccard(b), 0.0)


class LSHFailClosedTests(unittest.TestCase):
    def test_unfilled_signature_is_never_indexed(self):
        index = dedup.LSHIndex()
        index.add("empty-doc", dedup.MinHash())  # must be a no-op
        self.assertEqual(index.query(dedup.MinHash.from_text("anything")), [])

    def test_identical_signatures_share_a_candidate(self):
        index = dedup.LSHIndex()
        a = dedup.MinHash.from_text("the quick brown fox jumps over it")
        b = dedup.MinHash.from_text("the quick brown fox jumps over it")
        index.add("doc-a", a)
        candidates = index.query(b)
        self.assertIn("doc-a", candidates)
        self.assertNotIn("doc-b", candidates)


if __name__ == "__main__":
    unittest.main()
