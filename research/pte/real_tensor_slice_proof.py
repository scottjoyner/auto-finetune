"""AF-PTE-007: native remapping of a bounded real BF16 tensor slice.

Read-only source; sealed 64 KiB scratch backing; no payload publication,
model execution, training or dispatch. Not a zero-copy checkpoint loader.
"""
import fcntl
import hashlib
import json
import math
import os
import random
import statistics
import struct
import time
from inspect_checkpoint import parse, validate, MAX_HEADER
from native_mmu_proof import View, permutation, gemv, PAGE, N, SIZE

EXPECTED_HEADER='8784f05c09273035f43f324ed77d8277cfce3166551bc0688a5d44bbb21938fa'
PATH='/nas/models/RefinedToolCallV5-3b/model.safetensors'
TENSOR='model.layers.12.mlp.gate_proj.weight'

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def ident(st):
    return (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)

def run():
    if os.sysconf('SC_PAGE_SIZE')!=PAGE:
        raise ValueError('page size')
    src=os.open(PATH,os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW)
    fd=None
    views=[]
    try:
        before=os.fstat(src)
        n=struct.unpack('<Q',os.pread(src,8,0))[0]
        if not 0<n<=MAX_HEADER or n>before.st_size-8:
            raise ValueError('header bounds')
        header=os.pread(src,n,8)
        if sha(header)!=EXPECTED_HEADER:
            raise ValueError('header identity')
        entries={k:v for k,v in parse(header).items() if k!='__metadata__'}
        validate(entries,before.st_size-8-n)
        t=entries[TENSOR]
        if t['dtype']!='BF16' or t['shape']!=[11008,2048]:
            raise ValueError('tensor geometry')
        a,b=t['data_offsets']
        if b-a<SIZE:
            raise ValueError('slice bounds')
        offset=8+n+a
        raw=os.pread(src,SIZE,offset)
        if len(raw)!=SIZE:
            raise ValueError('short slice')
        if any((v & 0x7f80)==0x7f80 for (v,) in struct.iter_unpack('<H',raw)):
            raise ValueError('nonfinite BF16')
        fd=os.memfd_create('af-pte-aligned-slice',os.MFD_CLOEXEC|os.MFD_ALLOW_SEALING)
        if os.write(fd,raw)!=SIZE:
            raise ValueError('short write')
        seals=fcntl.F_SEAL_WRITE|fcntl.F_SEAL_GROW|fcntl.F_SEAL_SHRINK|fcntl.F_SEAL_SEAL
        fcntl.fcntl(fd,fcntl.F_ADD_SEALS,seals)
        assert fcntl.fcntl(fd,fcntl.F_GET_SEALS)&seals==seals
        for _ in range(3):
            views.append(View(fd))
        base,active,other=views
        p=((0,7),(2,11),(4,15))
        q=((1,9),(3,13),(5,14),(6,10))
        patterns=(p,q,())
        refs={k:b''.join(raw[i*PAGE:(i+1)*PAGE] for i in permutation(k)) for k in patterns}
        rng=random.Random(173)
        x=[rng.choice((-2,-1,1,2)) for _ in range(PAGE//2)]
        outputs={k:gemv(v,x) for k,v in refs.items()}
        assert all(math.isfinite(x) for v in outputs.values() for x in v)
        assert len(set(outputs.values()))==3
        other.apply(q)
        timings=[]
        checks=0
        for _ in range(8):
            for k in patterns:
                t0=time.perf_counter_ns()
                active.apply(k)
                timings.append((time.perf_counter_ns()-t0)/1000)
                assert active.read()==refs[k]
                assert gemv(active.read(),x)==outputs[k]
                assert base.read()==raw and other.read()==refs[q]
                checks+=1
        assert active.read()==raw and os.pread(fd,SIZE,0)==raw
        assert os.pread(src,SIZE,offset)==raw
        assert ident(os.fstat(src))==ident(before)
        assert sha(os.pread(src,n,8))==EXPECTED_HEADER
        return dict(schema='af-pte-real-slice-proof-v1',scope='16 real BF16 rows, one tensor, single process',
            tensor=TENSOR,sourceHeaderSha256=EXPECTED_HEADER,sourceOffsetModulo4096=offset%PAGE,
            sliceBytes=SIZE,sliceSha256=sha(raw),sealedAlignedBacking=True,
            byteParity=checks,gemvParity=checks,isolatedViewParity=checks,baseRestored=True,
            sourceSliceUnchanged=True,sourceFileStatUnchanged=True,fullCheckpointHashVerified=False,
            switchMedianUs=statistics.median(timings),switchP95Us=sorted(timings)[22],
            checkpointPayloadCopiedBytes=SIZE,zeroCopyCheckpointLoad=False,
            trainingExecuted=False,productionDispatchAuthorized=False)
    finally:
        try:
            for v in reversed(views): v.close()
        finally:
            if fd is not None: os.close(fd)
            os.close(src)

if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True))
