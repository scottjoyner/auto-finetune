"""AF-PTE-012: two-stage fresh-seed selection and evaluation.
Private candidate artifacts remain on the local host; only digests and metrics
are published. Test inputs depend on the remote selection commit. This is
temporal separation, not independent custody or full-model qualification.
"""
import hashlib,json,math,os,random,resource,struct,sys,tempfile,time
import real_tensor_learning as f
import conditioned_residual as c

SEEDS=(613,827,1091)
TASKS=('swap','hybrid','rank1','identity')
SCOPE='real BF16 slice; constructed sparse-probe regression'
def canonical(obj):return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(raw):return hashlib.sha256(raw).hexdigest()
def read_weights():
    fd=os.open(f.PATH,os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW)
    try:
        raw,_,_=f.extract(fd)
        return [struct.unpack('<f',struct.pack('<I',v<<16))[0] for (v,) in struct.iter_unpack('<H',raw)]
    finally:os.close(fd)
def context(weights,seed,task):
    rng=random.Random(seed);cols=sorted(rng.sample(range(f.D),f.A))
    w=[[weights[i*f.D+j] for j in cols] for i in range(f.N)]
    swaps=rng.choice(f.CAND[29:])
    u=[rng.choice((-1,1))*.025 for _ in range(f.N)]
    v=[rng.choice((-1,1)) for _ in range(f.A)]
    teacher=f.perm(w,swaps) if task in ('swap','hybrid') else w
    def sample(s,n,noise=0):
        rr=random.Random(s);out=[]
        for _ in range(n):
            x=[rr.choice((-1,1))/math.sqrt(f.A) for _ in cols]
            y=f.mv(teacher,x)
            if task in ('hybrid','rank1'):y=[a+b*f.dot(v,x) for a,b in zip(y,u)]
            if noise:y=[a+rr.gauss(0,noise) for a in y]
            out.append((x,y))
        return out
    return w,sample
def artifact(p,fn=None):
    u,beta=(fn.__defaults__ if fn is not None and fn.__defaults__ else ([0.]*f.N,[0.]*f.A))
    assert len(u)==f.N and len(beta)==f.A
    return dict(pairs=[list(x) for x in p],u=list(u),beta=list(beta))
def predict(w,a):
    p=tuple(tuple(x) for x in a['pairs'])
    z=f.perm(w,p);u=a['u'];beta=a['beta']
    assert len(u)==f.N and len(beta)==f.A and all(math.isfinite(x) for x in u+beta)
    return lambda x:tuple(b+r*f.dot(beta,x) for b,r in zip(f.mv(z,x),u))
def select_stage():
    weights=read_weights(); private=[];public=[]
    for seed in SEEDS:
        for k,task in enumerate(TASKS):
            w,sample=context(weights,seed,task)
            train=sample(seed*100+k,16,.001);val=sample(seed*100+k+10000,24)
            ranked=sorted(f.CAND,key=lambda p:(f.loss(lambda x:f.mv(f.perm(w,p),x),train),len(p),p))[:5]
            p=min(ranked,key=lambda p:(f.loss(lambda x:f.mv(f.perm(w,p),x),val),len(p),p))
            low=c.conditioned(w,train,val,seed);hybrid=c.conditioned(f.perm(w,p),train,val,seed)
            candidates={'identity':artifact(()),'random':artifact(random.Random(seed+k).choice(f.CAND[29:])),
                'pte':artifact(p),'rank1':artifact((),low),'hybrid':artifact(p,hybrid)}
            metrics={n:f.loss(predict(w,a),val) for n,a in candidates.items()}
            choice=c.select(metrics);a=candidates[choice]
            row=dict(seed=seed,task=task,selected=choice,validationMse=metrics,
                trainSha256=f.pin(train),validationSha256=f.pin(val),selectedArtifactSha256=digest(canonical(a)))
            public.append(row);private.append(dict(row=row,artifact=a))
    bundle=dict(schema='af-pte-012-private-v1',sliceSha256=f.SLICE,cases=private)
    raw=canonical(bundle);assert len(raw)<65536
    fd,path=tempfile.mkstemp(prefix='af-pte-012-',suffix='.json')
    with os.fdopen(fd,'wb') as out:out.write(raw);out.flush();os.fsync(out.fileno())
    return dict(schema='af-pte-012-selection-v1',scope=SCOPE,sliceSha256=f.SLICE,
        bundleSha256=digest(raw),cases=public,testGenerated=False,executionPermission=False),path
def eval_stage(path,pin,commit,selection):
    if len(commit)!=40 or any(ch not in '0123456789abcdef' for ch in commit):raise ValueError('commit')
    with open(path,'rb') as file:raw=file.read(65537)
    if len(raw)>65536 or digest(raw)!=pin:raise ValueError('artifact pin')
    bundle=json.loads(raw);assert bundle['sliceSha256']==f.SLICE
    assert selection['bundleSha256']==pin and selection['testGenerated'] is False
    assert [v['row'] for v in bundle['cases']]==selection['cases']
    weights=read_weights();results=[]
    for item in bundle['cases']:
        row=item['row'];a=item['artifact'];seed=row['seed'];task=row['task']
        assert digest(canonical(a))==row['selectedArtifactSha256']
        assert c.select(row['validationMse'])==row['selected']
        w,sample=context(weights,seed,task)
        # Challenge incorporates immutable remote commit produced after selection.
        challenge=int(digest((commit+':'+str(seed)+':'+task).encode())[:16],16)
        test=sample(challenge,96)
        testpin=f.pin(test);assert testpin not in (row['trainSha256'],row['validationSha256'])
        pred=predict(w,a);base=f.loss(lambda x:f.mv(w,x),test);selected=f.loss(pred,test)
        results.append(dict(seed=seed,task=task,selected=row['selected'],artifactSha256=row['selectedArtifactSha256'],
            testSha256=testpin,baseMse=base,selectedMse=selected,improved=selected<base,
            unchanged=selected==base,regressed=selected>base))
    assert len(results)==12 and len({r['testSha256'] for r in results})==12
    return dict(schema='af-pte-012-evaluation-v1',scope=SCOPE,selectionCommit=commit,
        bundleSha256=pin,cases=results,testExamples=96*len(results),testGeneratedAfterCommit=True,
        independentDatasetCustody=False,nativeGraphIngestionVerified=False,
        realModelTrainingExecuted=False,executionPermission=False,productionDispatchAuthorized=False)
if __name__=='__main__':
    if sys.argv[1]=='select':
        selection,path=select_stage();print(json.dumps(dict(selection=selection,privatePath=path),sort_keys=True))
    else:
        with open(sys.argv[5],'rb') as file:selection=json.load(file)
        print(json.dumps(eval_stage(sys.argv[2],sys.argv[3],sys.argv[4],selection),sort_keys=True))
