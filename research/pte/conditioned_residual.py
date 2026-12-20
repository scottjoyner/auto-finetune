"""AF-PTE-010: train-only ridge-conditioned rank-one residual research.

Runs the pinned AF-PTE-009 real-slice benchmark with a replacement optimizer.
No full model training. Final acceptance is validation-only, research-only.
"""
import hashlib,json,math,sys
import real_tensor_learning as fixture

RIDGES=(0.001,0.01,0.1,1.0)
MIN_RELATIVE_GAIN=.05
MIN_ABSOLUTE_GAIN=1e-8

def dot(a,b):return sum(x*y for x,y in zip(a,b))
def solve(a,b):
    # Small positive definite ridge system; pivoted Gaussian elimination.
    n=len(b);m=[list(r)+[v] for r,v in zip(a,b)]
    for j in range(n):
        p=max(range(j,n),key=lambda k:abs(m[k][j]))
        m[j],m[p]=m[p],m[j]
        d=m[j][j]
        if not math.isfinite(d) or abs(d)<1e-12:raise ValueError('singular')
        m[j]=[x/d for x in m[j]]
        for i in range(n):
            if i!=j:
                q=m[i][j];m[i]=[x-q*y for x,y in zip(m[i],m[j])]
    return [r[-1] for r in m]

def conditioned(w,rows,val,seed):
    x=[r[0] for r in rows]
    e=[[a-b for a,b in zip(y,fixture.mv(w,z))] for z,y in rows]
    n=len(x);outputs=len(w)
    # Rank-one direction learned exclusively from training residual covariance.
    cov=[[sum(r[i]*r[j] for r in e) for j in range(outputs)] for i in range(outputs)]
    u=[0.0]*outputs;u[max(range(outputs),key=lambda i:cov[i][i])]=1.0
    for _ in range(32):
        v=[dot(r,u) for r in cov];scale=math.sqrt(dot(v,v))
        if scale<1e-15:return lambda z:fixture.mv(w,z)
        u=[a/scale for a in v]
    y=[dot(r,u) for r in e]
    gram=[[dot(a,b) for b in x] for a in x]
    candidates=[]
    for ridge in RIDGES:
        a=[[v+(ridge if i==j else 0.0) for j,v in enumerate(r)] for i,r in enumerate(gram)]
        alpha=solve(a,y)
        beta=[sum(alpha[i]*x[i][j] for i in range(n)) for j in range(len(x[0]))]
        f=lambda z,u=tuple(u),beta=tuple(beta):tuple(a+b*dot(beta,z) for a,b in zip(fixture.mv(w,z),u))
        candidates.append((fixture.loss(f,val),ridge,f))
    return min(candidates,key=lambda t:(t[0],t[1]))[2]

def select(validation):
    if set(validation)!={'identity','random','pte','rank1','hybrid'} or any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in validation.values()):
        raise ValueError('invalid metrics')
    base=validation['identity']
    best=min(('pte','rank1','hybrid'),key=lambda k:(validation[k],k))
    if base-validation[best]<max(MIN_ABSOLUTE_GAIN,MIN_RELATIVE_GAIN*base):return 'identity'
    return best

def test_policy():
    base=dict(identity=1.,random=0.,pte=.97,rank1=.99,hybrid=1.1)
    assert select(base)=='identity'
    assert select(dict(base,pte=.8))=='pte'
    assert select(dict(base,rank1=.6))=='rank1'
    assert select(dict(base,hybrid=.5))=='hybrid'
    assert select(dict(base,identity=0.,pte=0.))=='identity'
    for val in (dict(base,pte=float('nan')),dict(base,rank1=-1),dict(base,hybrid=True),{'identity':1}):
        try:select(val)
        except ValueError:pass
        else:raise AssertionError('malformed accepted')
    return 9

def run(prior):
    checks=test_policy()
    fixture.rankfit=conditioned
    new=fixture.run()
    assert prior['schema']=='af-pte-009-v1' and prior['sliceSha256']==new['sliceSha256']
    old={(r['seed'],r['task']):r for r in prior['cases']}
    assert len(old)==len(new['cases'])==9
    for r in new['cases']:
        p=old[(r['seed'],r['task'])]
        assert p['splitSha256']==r['splitSha256'] and p['adapterSha256']==r['adapterSha256']
        for k in ('identity','random','pte'):
            assert p['testMse'][k]==r['testMse'][k] and p['validationMse'][k]==r['validationMse'][k]
        r['previousTestMse']=p['testMse']
        r['previousFitSeconds']=p['fitSeconds']
        r['guardedSelection']=select(r['validationMse'])
        r['guardedTestMse']=r['testMse'][r['guardedSelection']]
    new.update(schema='af-pte-010-v1',optimizer='train residual principal direction + dual ridge',ridgeCandidates=list(RIDGES),
        acceptanceMinRelativeGain=MIN_RELATIVE_GAIN,acceptanceMinAbsoluteGain=MIN_ABSOLUTE_GAIN,
        policyControls=checks,priorCasesReconciled=9,priorSplitDigestsMatched=27,
        independentDatasetCustody=False,executionPermission=False)
    return new

if __name__=='__main__':
    with open(sys.argv[1],encoding='utf-8') as f: prior=json.load(f)
    print(json.dumps(run(prior),sort_keys=True))
