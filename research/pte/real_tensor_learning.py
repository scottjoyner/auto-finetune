"""AF-PTE-009: learned slice-only PTE adapters over pinned real BF16 rows.
Synthetic teacher labels, not LLM training. Never attach to full checkpoint.
"""
import fcntl,hashlib,itertools,json,math,os,random,resource,struct,time
from inspect_checkpoint import parse,validate as check_header,MAX_HEADER
from native_mmu_proof import View,permutation,gemv,PAGE,N,SIZE
from validate_adapter import validate
PATH='/nas/models/RefinedToolCallV5-3b/model.safetensors'
TENSOR='model.layers.12.mlp.gate_proj.weight'
HEADER='8784f05c09273035f43f324ed77d8277cfce3166551bc0688a5d44bbb21938fa'
SLICE='c6686fd3519be393433427e04b331e76efe230c98dc780cd5744d032c6b141cc'
D=2048; A=32; SEEDS=(137,251,389)
PAIRS=list(itertools.combinations(range(8),2))
CAND=[()]+[(p,) for p in PAIRS]+[(p,q) for p,q in itertools.combinations(PAIRS,2) if len(set(p+q))==4]
def sha(b):return hashlib.sha256(b).hexdigest()
def pin(x):return sha(json.dumps(x,separators=(',',':'),allow_nan=False).encode())
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def mv(w,x):return tuple(dot(r,x) for r in w)
def perm(w,p):return [w[i] for i in permutation(p)]
def loss(f,rows):return sum(sum((a-b)**2 for a,b in zip(f(x),y)) for x,y in rows)/(len(rows)*N)
def rankfit(w,rows,val,seed):
    rng=random.Random(seed);u=[0.0]*N;v=[rng.uniform(-.03,.03) for _ in range(A)]
    best=None
    for step in range(120):
        gu=[0.0]*N;gv=[0.0]*A
        for x,y in rows:
            vx=dot(v,x);e=[a+b*vx-c for a,b,c in zip(mv(w,x),u,y)]
            ue=dot(u,e)
            for i in range(N):gu[i]+=e[i]*vx
            for j in range(A):gv[j]+=ue*x[j]
        s=.12/len(rows)
        u=[a-s*g for a,g in zip(u,gu)];v=[a-s*g for a,g in zip(v,gv)]
        if step%12==11:
            uu,vv=tuple(u),tuple(v)
            f=lambda x,uu=uu,vv=vv:tuple(a+b*dot(vv,x) for a,b in zip(mv(w,x),uu))
            score=loss(f,val)
            if best is None or score<best[0]:best=(score,f)
    return best[1]
def extract(src):
    st=os.fstat(src);n=struct.unpack('<Q',os.pread(src,8,0))[0]
    if not 0<n<=MAX_HEADER or n>st.st_size-8:raise ValueError('header bounds')
    h=os.pread(src,n,8)
    if sha(h)!=HEADER:raise ValueError('header pin')
    entries={k:v for k,v in parse(h).items() if k!='__metadata__'}
    check_header(entries,st.st_size-8-n)
    t=entries[TENSOR]
    if t['dtype']!='BF16' or t['shape']!=[11008,D]:raise ValueError('geometry')
    a,b=t['data_offsets'];offset=8+n+a
    if b-a<SIZE:raise ValueError('slice bounds')
    raw=os.pread(src,SIZE,offset)
    if len(raw)!=SIZE or sha(raw)!=SLICE:raise ValueError('slice pin')
    return raw,offset,st
def run():
    start=time.perf_counter();src=os.open(PATH,os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW)
    fd=None;view=None
    try:
        assert os.sysconf('SC_PAGE_SIZE')==PAGE
        raw,offset,before=extract(src)
        weights=[struct.unpack('<f',struct.pack('<I',v<<16))[0] for (v,) in struct.iter_unpack('<H',raw)]
        assert all(math.isfinite(v) for v in weights)
        fd=os.memfd_create('af009',os.MFD_CLOEXEC|os.MFD_ALLOW_SEALING)
        assert os.write(fd,raw)==SIZE
        fcntl.fcntl(fd,fcntl.F_ADD_SEALS,fcntl.F_SEAL_WRITE|fcntl.F_SEAL_GROW|fcntl.F_SEAL_SHRINK|fcntl.F_SEAL_SEAL)
        view=View(fd);cases=[];replays=0
        for seed in SEEDS:
            rng=random.Random(seed);cols=sorted(rng.sample(range(D),A))
            w=[[weights[i*D+j] for j in cols] for i in range(N)]
            hidden=rng.choice(CAND[29:]);u=[rng.choice((-1,1))*.025 for _ in range(N)];v=[rng.choice((-1,1)) for _ in range(A)]
            for k,task in enumerate(('swap','hybrid','rank1')):
                teacher=perm(w,hidden) if task!='rank1' else w
                def sample(s,n,noise):
                    rr=random.Random(s);rows=[]
                    for _ in range(n):
                        x=[rr.choice((-1,1))/math.sqrt(A) for _ in cols];y=mv(teacher,x)
                        if task!='swap':y=[a+b*dot(v,x) for a,b in zip(y,u)]
                        if noise:y=[a+rr.gauss(0,noise) for a in y]
                        rows.append((x,y))
                    return rows
                train=sample(seed*100+k,16,.001);val=sample(seed*100+k+10000,16,0);test=sample(seed*100+k+20000,32,0)
                pins=[pin(r) for r in (train,val,test)];assert len(set(pins))==3
                t0=time.perf_counter()
                ranked=sorted(CAND,key=lambda p:(loss(lambda x:mv(perm(w,p),x),train),len(p),p))[:5]
                p=min(ranked,key=lambda p:(loss(lambda x:mv(perm(w,p),x),val),len(p),p))
                ptetime=time.perf_counter()-t0
                t0=time.perf_counter();low=rankfit(w,train,val,seed);lowtime=time.perf_counter()-t0
                t0=time.perf_counter();hybrid=rankfit(perm(w,p),train,val,seed);hybridtime=time.perf_counter()-t0
                random_p=rng.choice(CAND[29:])
                models={'identity':lambda x:mv(w,x),'random':lambda x:mv(perm(w,random_p),x),'pte':lambda x:mv(perm(w,p),x),'rank1':low,'hybrid':hybrid}
                validation={n:loss(f,val) for n,f in models.items()};selected=min(models,key=lambda n:(validation[n],n))
                scores={n:loss(f,test) for n,f in models.items()}
                adapter=struct.pack('<8sIIIIII',b'PTEADPT1',1,1,PAGE,len(p),D,N)+b''.join(struct.pack('<II',*q) for q in p)
                inspected=validate(adapter,hidden=D,intermediate=N,layers=(12,))
                parsed=tuple(struct.iter_unpack('<II',adapter[32:]))
                assert parsed==p and inspected['swapPairs']==len(p)
                view.apply(parsed);explicit=b''.join(raw[i*PAGE:(i+1)*PAGE] for i in permutation(parsed))
                assert view.read()==explicit
                for x,_ in test[:4]:
                    full=[0.0]*D
                    for j,a in zip(cols,x):full[j]=a
                    actual=gemv(view.read(),full);expected=mv(perm(w,p),x)
                    assert actual==expected,(seed,task,max(abs(a-b) for a,b in zip(actual,expected)))
                    replays+=1
                view.apply(());assert view.read()==raw
                assert pins==[pin(r) for r in (train,val,test)]
                cases.append(dict(seed=seed,task=task,selected=selected,validationMse=validation,testMse=scores,ptePairs=len(p),
                    sliceAdapterHex=adapter.hex(),adapterSha256=sha(adapter),splitSha256=pins,
                    fitSeconds={'pte':ptetime,'rank1':lowtime,'hybridResidualOnly':hybridtime},recoveredTeacherSwaps=p==hidden if task=='swap' else None))
        after=os.fstat(src)
        assert os.pread(src,SIZE,offset)==raw and os.pread(fd,SIZE,0)==raw
        assert (before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_size,after.st_mtime_ns,after.st_ctime_ns)
        return dict(schema='af-pte-009-v1',scope='pinned real BF16 rows; synthetic sparse-probe regression',sliceSha256=SLICE,
            sourceHeaderSha256=HEADER,sourceSliceUnchanged=True,fullCheckpointHashVerified=False,rows=N,activeColumns=A,sourceBytes=SIZE,
            cases=cases,candidateCount=len(CAND),nativeReplayChecks=replays,elapsedSeconds=time.perf_counter()-start,
            peakRssKiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,realModelTrainingExecuted=False,productionDispatchAuthorized=False)
    finally:
        if view is not None:view.close()
        if fd is not None:os.close(fd)
        os.close(src)
if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
