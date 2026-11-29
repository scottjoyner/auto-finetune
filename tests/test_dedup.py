"""Hermetic tests for the pure helpers in :mod:`src.dedup`.

Every test here works on in-memory Python values only: no filesystem, sockets,
GPU, external services, clock, randomness, or process-global state.  The
MinHash/LSH implementation is deterministic (MD5-based), so all assertions are
stable across machines and Python versions.  ``main()`` is deliberately out of
scope because it reads and writes files.
"""
from __future__ import annotations

import copy
import hashlib

import pytest

from src.dedup import (
    LSHIndex,
    MinHash,
    _hash_shingle,
    _normalize,
    _session_text,
    _shingle,
    dedup_sessions,
    find_duplicates,
)


def _session(sid: str, text: str, **extra) -> dict:
    """Build a minimal opencode-shaped session record with one text part."""
    rec = {
        "session_id": sid,
        "source": "opencode",
        "messages": [{"parts": [{"type": "text", "text": text}]}],
    }
    rec.update(extra)
    return rec


# --------------------------------------------------------------------------- #
# _normalize
# --------------------------------------------------------------------------- #

def test_normalize_lowercases_collapses_whitespace_and_strips():
    assert _normalize("  Hello\tWorld\n\n  AGAIN  ") == "hello world again"


def test_normalize_idempotent_and_blank_strings():
    once = _normalize("  Mixed\tCASE \n text ")
    assert once == _normalize(once)
    assert _normalize("") == ""
    assert _normalize(" \t\n ") == ""


def test_normalize_preserves_unicode_lowercase():
    assert _normalize("ÉLÈVE  ÜBER") == "élève über"


# --------------------------------------------------------------------------- #
# _shingle
# --------------------------------------------------------------------------- #

def test_shingle_blank_text_returns_empty_list():
    assert _shingle("") == []


def test_shingle_shorter_than_k_returns_whole_text():
    assert _shingle("abc", k=5) == ["abc"]
    assert _shingle("a") == ["a"]


def test_shingle_exactly_k_returns_one_shingle():
    assert _shingle("abcde") == ["abcde"]


def test_shingle_default_k_is_five_sliding_window():
    assert _shingle("abcdefg") == ["abcde", "bcdef", "cdefg"]


def test_shingle_custom_k_window_count():
    assert _shingle("abcdef", k=3) == ["abc", "bcd", "cde", "def"]
    assert len(_shingle("abcdefghij", k=4)) == 10 - 4 + 1


# --------------------------------------------------------------------------- #
# _hash_shingle
# --------------------------------------------------------------------------- #

def test_hash_shingle_is_deterministic_32_bit_int():
    h = _hash_shingle("hello world")
    assert h == _hash_shingle("hello world")
    assert isinstance(h, int)
    assert 0 <= h < 2 ** 32


def test_hash_shingle_matches_md5_reference():
    for shingle in ("", "a", "abcde", "héllo"):
        expected = int(hashlib.md5(shingle.encode()).hexdigest()[:8], 16)
        assert _hash_shingle(shingle) == expected


def test_hash_shingle_distinguishes_nearby_shingles():
    assert _hash_shingle("abcde") != _hash_shingle("abcdf")


# --------------------------------------------------------------------------- #
# MinHash
# --------------------------------------------------------------------------- #

def test_minhash_default_state_is_unfilled():
    m = MinHash()
    assert m.num_perm == 128
    assert m.hashvalues == []
    assert m._filled is False


def test_minhash_from_text_deterministic_and_populated():
    a = MinHash.from_text("hello world", num_perm=32)
    b = MinHash.from_text("hello world", num_perm=32)
    assert a._filled is True
    assert len(a.hashvalues) == 32
    assert all(isinstance(v, int) for v in a.hashvalues)
    assert a.hashvalues == b.hashvalues


def test_minhash_from_blank_text_stays_unfilled():
    for text in ("", "   ", "\n\t "):
        m = MinHash.from_text(text)
        assert m._filled is False
        assert m.hashvalues == []


def test_minhash_normalizes_before_hashing():
    a = MinHash.from_text("The Quick  Brown\nFOX")
    b = MinHash.from_text("  the quick brown fox  ")
    assert a.hashvalues == b.hashvalues


def test_minhash_different_texts_have_different_signatures():
    a = MinHash.from_text("the quick brown fox jumps over the lazy dog")
    b = MinHash.from_text("an entirely different sentence about database indexes")
    assert a.hashvalues != b.hashvalues


def test_minhash_jaccard_identity_symmetry_and_bounds():
    a = MinHash.from_text("the quick brown fox jumps over the lazy dog")
    b = MinHash.from_text("THE  quick brown fox\njumps over the lazy dog.")
    assert a.jaccard(a) == pytest.approx(1.0)
    sim = a.jaccard(b)
    assert 0.0 <= sim <= 1.0
    assert sim >= 0.9  # near-duplicate: only case/whitespace/punctuation differ
    assert sim == b.jaccard(a)


def test_minhash_jaccard_zero_for_unfilled_or_mismatched_lengths():
    filled = MinHash.from_text("some text")
    assert MinHash().jaccard(filled) == 0.0
    assert filled.jaccard(MinHash()) == 0.0
    assert filled.jaccard(MinHash.from_text("some text", num_perm=16)) == 0.0


# --------------------------------------------------------------------------- #
# LSHIndex
# --------------------------------------------------------------------------- #

def test_lsh_index_parameters():
    idx = LSHIndex(threshold=0.7, num_perm=128)
    assert idx.threshold == 0.7
    assert idx.num_perm == 128
    assert idx.bands == 16
    assert idx.rows == 8
    assert idx.buckets == {}


def test_lsh_hash_band_returns_tuple_of_values():
    idx = LSHIndex(num_perm=32)
    assert idx._hash_band([7, 8, 9, 10]) == (7, 8, 9, 10)


def test_lsh_add_skips_unfilled_signature():
    idx = LSHIndex()
    idx.add("empty", MinHash())
    assert idx.buckets == {}


def test_lsh_query_finds_own_signature_without_duplicate_candidates():
    idx = LSHIndex()
    sig = MinHash.from_text("some stable text")
    idx.add("doc-1", sig)
    idx.add("doc-1", sig)  # duplicate insertion must not duplicate candidates
    assert idx.query(sig) == ["doc-1"]


def test_lsh_query_unrelated_signature_returns_no_candidates():
    idx = LSHIndex()
    idx.add("doc-1", MinHash.from_text("alpha beta gamma delta"))
    assert idx.query(MinHash.from_text("zeta omega kappa lambda")) == []


def test_lsh_query_finds_near_duplicate():
    idx = LSHIndex()
    idx.add("doc-1", MinHash.from_text("The quick brown fox jumps over the lazy dog"))
    near = MinHash.from_text("the quick brown fox jumps over the lazy dog.")
    assert "doc-1" in idx.query(near)


def test_lsh_isolates_multiple_documents():
    idx = LSHIndex(num_perm=64)
    idx.add("alpha", MinHash.from_text("alpha alpha alpha alpha"))
    idx.add("beta", MinHash.from_text("beta beta beta beta"))
    idx.add("gamma", MinHash.from_text("gamma gamma gamma gamma"))
    assert set(idx.query(MinHash.from_text("beta beta beta beta"))) == {"beta"}
    assert len(idx.buckets) > 0


# --------------------------------------------------------------------------- #
# _session_text
# --------------------------------------------------------------------------- #

def test_session_text_extracts_text_parts_in_order():
    rec = {"messages": [
        {"parts": [
            {"type": "text", "text": "first"},
            {"type": "reasoning", "text": "ignored reasoning"},
            {"type": "patch", "hash": "abc"},
            {"type": "text", "text": "second"},
        ]},
        {"parts": [{"type": "text", "text": "third"}]},
    ]}
    assert _session_text(rec) == "first\nsecond\nthird"


def test_session_text_extracts_tool_input_strings_and_output():
    rec = {"messages": [{"parts": [
        {"type": "tool", "input": {"file": "a.py", "line": 42, "nested": {"x": "y"}},
         "output": "edited"},
    ]}]}
    assert _session_text(rec) == "a.py\nedited"


def test_session_text_skips_empty_and_malformed_parts():
    rec = {"messages": [
        {"parts": [{"type": "text", "text": ""}, {"type": "text"}]},
        {"no_parts_here": True},
        {"parts": [{"type": "tool", "input": "not-a-dict", "output": 123}]},
    ]}
    assert _session_text(rec) == ""


def test_session_text_empty_record():
    assert _session_text({}) == ""
    assert _session_text({"messages": []}) == ""


# --------------------------------------------------------------------------- #
# find_duplicates
# --------------------------------------------------------------------------- #

def test_find_duplicates_empty_or_blank_records():
    assert find_duplicates([]) == []
    assert find_duplicates([{"source": "opencode"}, _session("s1", "  \t ")]) == []


def test_find_duplicates_identical_texts():
    dups = find_duplicates([_session("aaaa", "same text"), _session("bbbb", "same text")])
    assert len(dups) == 1
    sid_a, sid_b, sim = dups[0]
    assert (sid_a, sid_b) == ("aaaa", "bbbb")  # pair ids are sorted
    assert sim == pytest.approx(1.0)


def test_find_duplicates_near_duplicate_over_case_and_whitespace():
    base = "The quick brown fox jumps over the lazy dog"
    variant = " THE  QUICK\nBROWN FOX JUMPS OVER THE LAZY DOG "
    dups = find_duplicates([_session("aaaa", base), _session("bbbb", variant)])
    assert len(dups) == 1
    assert dups[0][2] >= 0.9


def test_find_duplicates_ignores_unrelated_sessions():
    sessions = [_session("aaaa", "alpha beta gamma"), _session("bbbb", "zeta omega kappa")]
    assert find_duplicates(sessions) == []


def test_find_duplicates_sorted_by_similarity_unique_pairs_no_self_pairs():
    base = "the quick brown fox jumps over the lazy dog and runs away"
    exact = base
    near = "  THE QUICK brown fox jumps over the lazy dog and runs away  "
    unrelated = "an entirely different discussion about database indexes"
    sessions = [
        _session("aaaa", base),
        _session("bbbb", exact),
        _session("cccc", near),
        _session("dddd", unrelated),
    ]
    dups = find_duplicates(sessions)
    pairs = [(a, b) for a, b, _ in dups]
    sims = [sim for _, _, sim in dups]
    assert len(pairs) == 3
    assert len(set(pairs)) == len(pairs)
    assert all(a != b for a, b in pairs)
    assert sims == sorted(sims, reverse=True)
    assert ("aaaa", "bbbb") in pairs


def test_find_duplicates_threshold_is_inclusive():
    base = "the quick brown fox jumps over the lazy dog"
    near = "the quick brown fox jumps over the lazy dog."
    sessions = [_session("aaaa", base), _session("bbbb", near)]
    assert find_duplicates(sessions, threshold=0.99) == []
    assert find_duplicates(sessions, threshold=0.9) != []


def test_find_duplicates_custom_num_perm():
    sessions = [_session("aaaa", "same text"), _session("bbbb", "same text")]
    dups = find_duplicates(sessions, num_perm=32)
    assert len(dups) == 1
    assert dups[0][2] == pytest.approx(1.0)


def test_find_duplicates_does_not_mutate_input():
    sessions = [_session("aaaa", "text one"), _session("bbbb", "text two")]
    snapshot = copy.deepcopy(sessions)
    find_duplicates(sessions)
    assert sessions == snapshot


# --------------------------------------------------------------------------- #
# dedup_sessions
# --------------------------------------------------------------------------- #

def test_dedup_sessions_empty_input():
    assert dedup_sessions([]) == ([], [])


def test_dedup_sessions_no_duplicates():
    sessions = [_session("aaaa", "alpha text"), _session("bbbb", "beta text")]
    kept, removed = dedup_sessions(sessions)
    assert kept == sessions
    assert removed == []


def test_dedup_sessions_keep_longest_uses_json_length():
    short = _session("aaaa", "identical text", note="x")
    long = _session("bbbb", "identical text", note="x" * 40)
    kept, removed = dedup_sessions([short, long], keep="longest")
    assert [r["session_id"] for r in kept] == ["bbbb"]
    assert [r["session_id"] for r in removed] == ["aaaa"]


def test_dedup_sessions_keep_shortest():
    short = _session("aaaa", "identical text", note="x")
    long = _session("bbbb", "identical text", note="x" * 40)
    kept, removed = dedup_sessions([short, long], keep="shortest")
    assert [r["session_id"] for r in kept] == ["aaaa"]
    assert [r["session_id"] for r in removed] == ["bbbb"]
    # The pair is keyed by sorted session_id, not input order: when the
    # lexicographically smaller record is the longer one, it is the one removed.
    long_a = _session("aaaa", "identical text", note="x" * 40)
    short_b = _session("bbbb", "identical text", note="x")
    kept_rev, removed_rev = dedup_sessions([long_a, short_b], keep="shortest")
    assert [r["session_id"] for r in kept_rev] == ["bbbb"]
    assert [r["session_id"] for r in removed_rev] == ["aaaa"]


def test_dedup_sessions_keep_first_prefers_input_order():
    long = _session("aaaa", "identical text", note="x" * 40)
    short = _session("bbbb", "identical text", note="x")
    kept, removed = dedup_sessions([long, short], keep="first")
    assert kept == [long]
    assert removed == [short]
    kept_rev, removed_rev = dedup_sessions([short, long], keep="first")
    assert kept_rev == [short]
    assert removed_rev == [long]


def test_dedup_sessions_unknown_keep_falls_back_to_first():
    first = _session("aaaa", "identical text", note="x" * 40)
    second = _session("bbbb", "identical text", note="x")
    kept, removed = dedup_sessions([first, second], keep="unrecognized")
    assert kept == [first]
    assert removed == [second]


def test_dedup_sessions_cluster_keeps_one_and_preserves_records():
    sessions = [
        _session("aaaa", "same repeated text"),
        _session("bbbb", "same repeated text"),
        _session("cccc", "same repeated text"),
    ]
    snapshot = copy.deepcopy(sessions)
    kept, removed = dedup_sessions(sessions)
    assert sessions == snapshot
    assert len(kept) == 1
    assert kept[0]["session_id"] == "aaaa"
    assert len(removed) == 2
    assert all(r in sessions for r in kept + removed)
