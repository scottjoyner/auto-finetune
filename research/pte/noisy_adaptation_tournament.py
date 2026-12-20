"""AF-PTE-005: noisy, underdetermined synthetic adaptation tournament.

Equal objective evaluation counts, NOT equal FLOPs. Test inputs are generated
from a separate fixed seed before fitting; selection uses validation only.
No external model, dependencies, data, or execution authority.
"""
import hashlib, itertools, json, random, resource, time, math

N,D,BUDGET=8,16,120
SEEDS=(137,251,389)
TASKS=('swap','hybrid','rank1','dense')
PAIRS=list(itertools.combinations(range(N),2))
CAND=[()]+[(p,) for p in PAIRS]+[(p,q) for p,q in itertools.combinations(PAIRS,2) if len(set(p+q))==4]

def mv(w,x): return [sum(a*b for a,b in zip(r,x)) for r in w]
def perm(w,p):
    z=list(w)
    for i,j in p: z[i],z[j]=z[j],z[i]
    return z
def model(w,p,u,v):
    return [[a+b*c for a,c in zip(r,v)] for r,b in zip(perm(w,p),u)]
def loss(w,rows):
    return sum(sum((a-b)**2 for a,b in zip(mv(w,x),y)) for x,y in rows)/(len(rows)*N)
def sha(obj):
    return hashlib.sha256(json.dumps(obj,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sample(target,seed,n,noise=0,shift=False):
    rng=random.Random(seed)
    rows=[]
    for _ in range(n):
        x=[rng.choice((-2,-1,1,2)) if shift else rng.gauss(0,1) for _ in range(D)]
        y=[z+(rng.gauss(0,noise) if noise else 0) for z in mv(target,x)]
        rows.append((x,y))
    return rows

def fit(w,train,val,seed,kind):
    rng=random.Random(seed)
    schedule=rng.sample(CAND[1:],BUDGET-1)
    p=()
    u=[0.0]*N
    v=[rng.uniform(-.1,.1) for _ in range(D)]
    records=[]
    start=time.perf_counter()
    for k in range(BUDGET):
        q,a,b=p,list(u),list(v)
        if kind=='pte':
            q=() if k==0 else schedule[k-1]
        elif k and kind=='hybrid' and k%3==1:
            q=schedule[k-1]
        elif k:
            # Full-batch gradient; same objective evaluation count across
            # methods, but this adds computation not present in PTE search.
            gu=[0.0]*N;gv=[0.0]*D
            cur=model(w,p,u,v)
            for x,y in train:
                e=[z-t for z,t in zip(mv(cur,x),y)]
                vx=sum(c*d for c,d in zip(v,x))
                ue=sum(c*d for c,d in zip(u,e))
                for i in range(N): gu[i]+=e[i]*vx
                for j in range(D): gv[j]+=ue*x[j]
            scale=.03/len(train)
            a=[max(-5,min(5,z-scale*g)) for z,g in zip(u,gu)]
            b=[max(-5,min(5,z-scale*g)) for z,g in zip(v,gv)]
        candidate=model(w,q,a,b)
        score=loss(candidate,train)
        if not math.isfinite(score): raise ValueError('nonfinite loss')
        records.append((score,k,q,a,b,candidate))
        if k==0 or score<best:
            best=score;p,u,v=q,a,b
    # Fixed validation budget: five best training candidates, no test access.
    shortlist=sorted(records,key=lambda r:(r[0],r[1]))[:5]
    chosen=min(shortlist,key=lambda r:(loss(r[5],val),r[0],r[1]))
    return chosen[5],len(chosen[2]),time.perf_counter()-start

def run():
    start=time.perf_counter()
    rows=[]
    for seed in SEEDS:
        rng=random.Random(seed)
        w=[[rng.randint(-4,4) for _ in range(D)] for _ in range(N)]
        base=sha(w)
        hidden=rng.choice(CAND[29:])
        u=[rng.choice((-1,1)) for _ in range(N)]
        v=[rng.choice((-1,1))*.75 for _ in range(D)]
        for t,task in enumerate(TASKS):
            target=model(w,hidden if task in ('swap','hybrid') else (),u if task in ('hybrid','rank1') else [0]*N,v)
            if task=='dense':
                target=[[z+rng.uniform(-2,2) for z in r] for r in target]
            train=sample(target,seed*100+t,8,.5)
            val=sample(target,seed*100+t+10000,24)
            test=sample(target,seed*100+t+20000,64)
            shift=sample(target,seed*100+t+30000,64,shift=True)
            pins=[sha(d) for d in (train,val,test,shift)]
            assert len(set(pins))==4
            fits={'identity':w,'random':perm(w,rng.choice(CAND[29:]))}
            times={};counts={}
            for kind in ('pte','rank1','hybrid'):
                fits[kind],counts[kind],times[kind]=fit(w,train,val,seed*100+t,kind)
            val_scores={k:loss(m,val) for k,m in fits.items()}
            # Select before final evaluation, with fixed tie ordering.
            selected=min(fits,key=lambda k:(val_scores[k],k))
            scores={k:loss(m,test) for k,m in fits.items()}
            shifted={k:loss(m,shift) for k,m in fits.items()}
            assert sha(w)==base and pins==[sha(d) for d in (train,val,test,shift)]
            rows.append(dict(seed=seed,task=task,selected=selected,validationMse=val_scores,
                 testMse=scores,shiftMse=shifted,fitSeconds=times,swapPairs=counts,splitSha256=pins,baseSha256=base))
    return dict(schema='af-pte-005-v1',scope='synthetic underdetermined linear learning',
        seeds=list(SEEDS),tasks=list(TASKS),trainExamplesPerCase=8,validationExamplesPerCase=24,
        testExamplesPerCase=64,shiftExamplesPerCase=64,trainObjectiveEvaluationsPerLearnedMethod=BUDGET,
        validationShortlistEvaluationsPerLearnedMethod=5,rows=rows,elapsedSeconds=time.perf_counter()-start,
        peakRssKiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        baseUnchanged=True,realModelTrainingExecuted=False,productionDispatchAuthorized=False)

if __name__=='__main__': print(json.dumps(run(),sort_keys=True))
