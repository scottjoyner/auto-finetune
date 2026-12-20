"""AF-PTE-004: bounded CPU learning on synthetic BF16 page-shaped weights.
No model load, no external calls. Closed-form train coefficients from signed
coordinate probes; disjoint random held-out inputs, not an LLM benchmark.
"""
import hashlib, itertools, json, random, resource, statistics, struct, time

N,D,ACTIVE=8,2048,16
SEEDS=(137,251,389)

def dot(a,b): return sum(x*y for x,y in zip(a,b))
def sub(a,b): return [[x-y for x,y in zip(r,s)] for r,s in zip(a,b)]
def add(a,b): return [[x+y for x,y in zip(r,s)] for r,s in zip(a,b)]
def perm(w,p):
    z=list(w)
    for i,j in p: z[i],z[j]=z[j],z[i]
    return z
def norm2(a): return sum(dot(r,r) for r in a)
def matvec(w,x): return [dot(r,x) for r in w]
def mse(w,eval_rows):
    return sum(sum((a-b)**2 for a,b in zip(matvec(w,x),y)) for x,y in eval_rows)/(len(eval_rows)*N)
def pairs():
    all_pairs=list(itertools.combinations(range(N),2))
    return [()]+[(p,) for p in all_pairs]+[(p,q) for p,q in itertools.combinations(all_pairs,2) if len(set(p+q))==4]
def rank1(res):
    # Alternating normalized power iterations on residual covariance, fit only train coefficients.
    v=list(max(res,key=lambda r:dot(r,r)))
    for _ in range(40):
        n=dot(v,v)**.5
        if not n: return [[0.0]*ACTIVE for _ in range(N)]
        v=[x/n for x in v]
        u=matvec(res,v)
        v=[sum(u[i]*res[i][j] for i in range(N)) for j in range(ACTIVE)]
    n=dot(v,v)**.5
    if not n: return [[0.0]*ACTIVE for _ in range(N)]
    v=[x/n for x in v]
    u=matvec(res,v)
    return [[a*b for b in v] for a in u]

def bf16(x): return struct.pack('<H',struct.unpack('<I',struct.pack('<f',float(x)))[0]>>16)
def adapter(p): return struct.pack('<8sIIIIII',b'PTEADPT1',1,1,4096,len(p),D,N)+b''.join(struct.pack('<II',*q) for q in p)

def run():
    start=time.perf_counter()
    candidates=pairs()
    assert len(candidates)==239
    rows=[]
    for seed in SEEDS:
        rng=random.Random(seed)
        w=[[rng.randint(-4,4) for _ in range(ACTIVE)] for _ in range(N)]
        raw=b''.join(b''.join(bf16(x) for x in r)+bytes((D-ACTIVE)*2) for r in w)
        pin=hashlib.sha256(raw).hexdigest()
        hidden=rng.choice(candidates[29:])
        u=[rng.choice((-1,1)) for _ in range(N)]
        v=[rng.choice((-1,1))*0.75 for _ in range(ACTIVE)]
        residual=[[a*b for b in v] for a in u]
        for task in ('swap','hybrid','rank1'):
            target=perm(w,hidden) if task=='swap' else add(perm(w,hidden) if task=='hybrid' else w,residual)
            # Signed coordinate queries reveal a train-only coefficient matrix.
            train=[]
            for j in range(ACTIVE):
                for sign in (-1,1):
                    x=[0]*ACTIVE;x[j]=sign
                    train.append((x,matvec(target,x)))
            estimate=[[sum(x[j]*y[i] for x,y in train)/2 for j in range(ACTIVE)] for i in range(N)]
            best=min(candidates,key=lambda p:(norm2(sub(estimate,perm(w,p))),len(p),p))
            # Same candidate budget for hybrid, jointly rank candidates by train residual
            # after rank-one fit. Every fit and selection occurs before evaluation.
            hybrid_candidates=[]
            for p in candidates:
                q=perm(w,p);z=add(q,rank1(sub(estimate,q)))
                hybrid_candidates.append((norm2(sub(estimate,z)),len(p),p,z))
            _,_,hp,hfit=min(hybrid_candidates,key=lambda t:(round(t[0],10),t[1],t[2]))
            rand=rng.choice(candidates[29:])
            low=add(w,rank1(sub(estimate,w)))
            models={'identity':w,'random':perm(w,rand),'learnedPTE':perm(w,best),'rank1':low,'hybrid':hfit}
            evrng=random.Random(seed+100000+('swap','hybrid','rank1').index(task))
            held=[]
            for _ in range(64):
                x=[evrng.choice((-2,-1,1,2)) for _ in range(ACTIVE)]
                held.append((x,matvec(target,x)))
            scores={k:mse(m,held) for k,m in models.items()}
            assert scores['hybrid']<1e-12
            if task=='swap': assert scores['learnedPTE']==0 and best==hidden
            if task=='rank1': assert scores['rank1']<1e-12
            assert hashlib.sha256(raw).hexdigest()==pin
            rows.append(dict(seed=seed,task=task,trainExamples=len(train),heldoutExamples=len(held),
                mse=scores,learnedPairs=len(best),hybridPairs=len(hp),pteBytes=len(adapter(best)),
                hybridPteBytes=len(adapter(hp)),rank1DenseFp32Bytes=4*(N+D),
                rank1ActiveFp32Bytes=4*(N+ACTIVE),baseSha256=pin,
                adapterSha256=hashlib.sha256(adapter(best)).hexdigest()))
    return dict(schema='af-pte-learning-fixture-v1',scope='synthetic linear regression; active subspace only',
        seeds=list(SEEDS),tasks=3,searchCandidates=len(candidates),rows=rows,
        heldoutExamples=sum(r['heldoutExamples'] for r in rows),baseBytes=N*D*2,
        baseUnchanged=True,elapsedSeconds=time.perf_counter()-start,peakRssKiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        realModelTrainingExecuted=False,productionDispatchAuthorized=False)

if __name__=='__main__': print(json.dumps(run(),sort_keys=True))
