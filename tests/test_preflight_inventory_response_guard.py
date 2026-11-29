"""Inventory response shapes must fail closed before a merge can load a model.

Synthetic responses only: no network, no GPU, no model import. The existing
preflight tests cover an unreachable opener and a bad ``models`` value, but not
the response-level checks in ``read_model_inventory`` (status, size cap, JSON
parse, missing key). Those are the last places a malformed LM Studio reply could
be mistaken for an idle host.
"""
from __future__ import annotations

import pytest

from src import merge as M
from src import training_admission as A


class _Response:
    status = 200

    def __init__(self, raw, status=200):
        self.status = status
        self._raw = raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, _limit):
        return self._raw


class _Opener:
    def __init__(self, response):
        self._response = response

    def open(self, _url, timeout=3):
        return self._response


@pytest.mark.parametrize("response", [
    _Response(b'{"models": []}', status=500),                    # non-200 status
    _Response(b'{"models": []}' + b" " * 1048576),                # over the 1 MiB cap
    _Response(b"not json"),                                       # unparseable body
    _Response(b'{"not_models": []}'),                             # missing models key
], ids=["status", "oversize", "malformed", "missing-key"])
def test_bad_inventory_response_refuses_merge(monkeypatch, tmp_path, response):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemAvailable: {M.MIN_MERGE_AVAILABLE_KIB} kB\n")
    monkeypatch.setattr(A, "MEMINFO", meminfo)
    monkeypatch.setattr(A.socket, "gethostname", lambda: "xwing")
    monkeypatch.setattr(A, "build_opener", lambda *a, **k: _Opener(response))

    with pytest.raises(M.MergePreflightError, match="inventory unavailable") as caught:
        M.preflight_merge()

    message = str(caught.value)
    assert "required floor" in message
    assert "available" in message
    assert "before merging" in message
    assert "http://" not in message
