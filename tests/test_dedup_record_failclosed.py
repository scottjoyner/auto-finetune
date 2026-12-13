"""Hermetic dedup record-boundary invariant test.

Injected in-memory session dicts only: no filesystem, network, fleet, model or
training access. Pins the fail-closed boundary at ``find_duplicates`` /
``dedup_sessions``: a record without a usable identity key or without usable
text lineage is never compared as a duplicate and is never removed. Reusing an
identity key must also never manufacture a self-duplicate pair.
"""
from __future__ import annotations

import unittest

from src.dedup import dedup_sessions, find_duplicates


def _text_session(session_id: str, text: str, tag: str) -> dict:
    """Minimal synthetic session with one text part (no I/O)."""
    return {
        "session_id": session_id,
        "source": "synthetic",
        "tag": tag,
        "messages": [{"parts": [{"type": "text", "text": text}]}],
    }


class DedupRecordBoundaryTests(unittest.TestCase):
    def test_failclosed_records_are_never_duped_or_removed(self):
        body = "the retry logic was added to fetch and then verified"

        first = _text_session("good-a", body, "real-a")
        second = _text_session("good-b", body, "real-b")

        # Missing/empty identity keys: text is present, lineage is not.
        no_id = {"source": "synthetic", "tag": "no-id",
                 "messages": [{"parts": [{"type": "text", "text": body}]}]}
        empty_id = _text_session("", body, "empty-id")

        # No usable text lineage: empty messages, non-text part, malformed tool.
        no_messages = {"session_id": "no-messages", "source": "synthetic",
                       "tag": "no-messages", "messages": []}
        reasoning_only = {"session_id": "reasoning-only", "source": "synthetic",
                          "tag": "reasoning-only",
                          "messages": [{"parts": [{"type": "reasoning",
                                                   "text": body}]}]}
        malformed_tool = {"session_id": "malformed-tool", "source": "synthetic",
                          "tag": "malformed-tool",
                          "messages": [{"parts": [
                              {"type": "tool", "input": ["not-a-mapping"],
                               "output": 123},
                          ]}]}

        # Duplicate identity keys with different bodies: one key, two records.
        shared_a = _text_session("dup-key", "alpha-only-content", "dup-a")
        shared_b = _text_session("dup-key", "bravo-only-content", "dup-b")

        failclosed = [no_id, empty_id, no_messages, reasoning_only,
                      malformed_tool, shared_a, shared_b]
        sessions = [first, second, *failclosed]

        pairs = find_duplicates(sessions)
        self.assertEqual(pairs, [("good-a", "good-b", 1.0)])

        kept, removed = dedup_sessions(sessions)
        for rec in failclosed:
            self.assertIn(rec, kept, "fail-closed record must be preserved")
            self.assertNotIn(rec, removed, "fail-closed record must not be removed")
        self.assertEqual(len(removed), 1)
        self.assertIn(removed[0]["session_id"], {"good-a", "good-b"})


if __name__ == "__main__":
    unittest.main()
