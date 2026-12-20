"""Read-only validator for the upstream PTEADPT1 swap format.

A valid structure is NOT proof of model compatibility or permission to map.
Require a separately trusted model/tensor/layout manifest before runtime use.
"""
import hashlib
import json
import struct
import sys

HEADER = struct.Struct('<8sIIIIII')
ENTRY = struct.Struct('<II')
MAX_ENTRIES = 65536
MAX_LAYERS = 128


def validate(raw, *, hidden, intermediate, layers):
    if type(raw) is not bytes or not HEADER.size <= len(raw) <= HEADER.size + MAX_ENTRIES * ENTRY.size:
        raise ValueError('size')
    if any(type(x) is not int or not 0 < x <= 65536 for x in (hidden, intermediate)):
        raise ValueError('geometry')
    if type(layers) is not tuple or not 0 < len(layers) <= MAX_LAYERS or any(type(x) is not int or not 0 <= x < MAX_LAYERS for x in layers) or len(set(layers)) != len(layers):
        raise ValueError('layers')
    magic, version, mode, page, count, h, i = HEADER.unpack_from(raw)
    if (magic, version, mode, page, h, i) != (b'PTEADPT1', 1, 1, 4096, hidden, intermediate):
        raise ValueError('header')
    row_bytes = hidden * 2
    if row_bytes != 8192 and 4096 % row_bytes != 0:
        raise ValueError('unsupported row geometry')
    if row_bytes * intermediate % 4096:
        raise ValueError('unaligned tensor')
    per_layer = row_bytes * intermediate // 4096
    if count > MAX_ENTRIES or len(raw) != HEADER.size + count * ENTRY.size:
        raise ValueError('entry count')
    seen = set()
    per_slot = [0] * len(layers)
    for a, b in ENTRY.iter_unpack(raw[HEADER.size:]):
        if a == b or a >= per_layer * len(layers) or b >= per_layer * len(layers):
            raise ValueError('page bounds or identity')
        if a // per_layer != b // per_layer:
            raise ValueError('cross-layer swap')
        if row_bytes == 8192 and a % 2 != b % 2:
            raise ValueError('cross-half swap')
        if a in seen or b in seen:
            raise ValueError('overlapping swaps')
        seen.update((a, b))
        per_slot[a // per_layer] += 1
    return dict(schema='auto-finetune-pte-inspection-v1', state='structure_valid',
                adapterSha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                swapPairs=count, pagesRemapped=len(seen), pagesPerLayer=per_layer,
                swapsByLayer=dict(zip(layers, per_slot)), modelIdentityVerified=False,
                executionPermission=False, trainingExecuted=False)


def self_test():
    def blob(pairs, **changes):
        v=dict(magic=b'PTEADPT1',version=1,mode=1,page=4096,count=len(pairs),h=4096,i=8)
        v.update(changes)
        return HEADER.pack(*v.values())+b''.join(ENTRY.pack(*p) for p in pairs)
    def check(raw, ok=False, **kw):
        params=dict(hidden=4096,intermediate=8,layers=(12,15))
        params.update(kw)
        try:
            r=validate(raw,**params)
        except ValueError:
            assert not ok
        else:
            assert ok and r['executionPermission'] is False
    good=blob([(0,2),(1,3),(16,18)])
    check(good,True)
    check(blob([]),True)
    check(good[:-1])
    check(good+b'x')
    check(blob([(0,2)],mode=0))
    check(blob([(0,2)],version=2))
    check(blob([(0,2)],page=8192))
    check(blob([(0,2)],count=2))
    check(blob([(0,0)]))
    check(blob([(0,32)]))
    check(blob([(0,16)]))
    check(blob([(0,1)]))
    check(blob([(0,2),(2,4)]))
    check(good,layers=(12,12))
    check(good,hidden=1024)
    print('15/15 structural controls PASS (2 positive, 13 negative)')


if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:
        self_test()
    else:
        raise SystemExit('import validate with explicit trusted geometry')
