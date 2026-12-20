"""AF-PTE-011: independent, read-only registry of two pinned research receipts.
No imports from trainers, no model access, no network, no dispatch authority.
Git blob pins are fixed research references, not signatures or fresh admission.
"""
import collections,hashlib,json,math,re,struct,sys

PINS={
 'af-pte-009-v1':('8bd722fc7c172e2f4a803beda29c1f0da0acaa87','f9dbb7df111b15a49baf065eb821dd8ebd9c129f'),
 'af-pte-010-v1':('09be8d12a396c66a2c1dad9f8646dda8cda61ee2','30e6b6f54e5316dce9d911f07e278db679d0fa33')}
SLICE='c6686fd3519be393433427e04b331e76efe230c98dc780cd5744d032c6b141cc'
HEADER='8784f05c09273035f43f324ed77d8277cfce3166551bc0688a5d44bbb21938fa'
SCOPE='pinned real BF16 rows; synthetic sparse-probe regression'
METHODS={'identity','random','pte','rank1','hybrid'}
CASES={(s,t) for s in (137,251,389) for t in ('swap','hybrid','rank1')}
MAX_BYTES=65536

def sha(b):return hashlib.sha256(b).hexdigest()
def blob(b):return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def require(x,reason):
    if not x:raise ValueError(reason)
def unique(pairs):
    d={}
    for k,v in pairs:
        require(k not in d,'duplicate JSON key');d[k]=v
    return d
def parse(raw):
    require(type(raw) is bytes and 0<len(raw)<=MAX_BYTES,'receipt size')
    def bad(x):raise ValueError('nonfinite JSON')
    d=json.loads(raw,object_pairs_hook=unique,parse_constant=bad)
    require(type(d) is dict,'receipt object')
    return d
def metric(x):return type(x) in (float,int) and math.isfinite(x) and x>=0
def metrics(d):
    require(type(d) is dict and set(d)==METHODS and all(metric(x) for x in d.values()),'metric schema')
def times(d):
    require(type(d) is dict and set(d)=={'pte','rank1','hybridResidualOnly'} and all(metric(x) for x in d.values()),'timing schema')
def guard(d):
    metrics(d)
    k=min(('pte','rank1','hybrid'),key=lambda k:(d[k],k))
    return k if d['identity']-d[k]>=max(1e-8,.05*d['identity']) else 'identity'
def adapter(r):
    s=r['sliceAdapterHex']
    require(type(s) is str and len(s)<=96 and re.fullmatch(r'[0-9a-f]+',s),'adapter encoding')
    raw=bytes.fromhex(s)
    require(len(raw)>=32 and (len(raw)-32)%8==0,'adapter length')
    magic,version,mode,page,n,h,i=struct.unpack_from('<8sIIIIII',raw)
    require((magic,version,mode,page,h,i)==(b'PTEADPT1',1,1,4096,2048,16),'slice-only geometry')
    require(type(r['ptePairs']) is int and 0<=n<=2 and n==r['ptePairs']==(len(raw)-32)//8,'pair count')
    used=set()
    for x,y in struct.iter_unpack('<II',raw[32:]):
        require(x<y<8 and x not in used and y not in used,'pair scope or overlap')
        used.update((x,y))
    require(sha(raw)==r['adapterSha256'],'adapter digest')
def semantic(d):
    schema=d.get('schema')
    require(schema in PINS,'schema')
    require(d['sourceCommit']==PINS[schema][1],'source revision')
    require(d['scope']==SCOPE and d['sliceSha256']==SLICE and d['sourceHeaderSha256']==HEADER,'source scope')
    require((d['rows'],d['activeColumns'],d['sourceBytes'],d['candidateCount'],d['nativeReplayChecks'])==(16,32,65536,239,36),'geometry or replay')
    require(d['sourceSliceUnchanged'] is True,'source changed')
    require(all(d[k] is False for k in ('fullCheckpointHashVerified','productionDispatchAuthorized','realModelTrainingExecuted')),'invalid promotion')
    require(d['resourcePreflight']['training']=='HOLD','training gate')
    require(metric(d['elapsedSeconds']) and metric(d['peakRssKiB']),'resources')
    if schema=='af-pte-010-v1':
        require(d['executionPermission'] is False and d['independentDatasetCustody'] is False,'authority')
        require(d['baselineCommit']=='bbc58571d21fbea79e15d8a6505ac9109ffba765','baseline commit')
        require(d['acceptanceMinRelativeGain']==.05 and d['acceptanceMinAbsoluteGain']==1e-8,'thresholds')
        require((d['policyControls'],d['priorCasesReconciled'],d['priorSplitDigestsMatched'])==(9,9,27),'control counts')
    require(type(d['cases']) is list and len(d['cases'])==9,'case count')
    rows={}
    for r in d['cases']:
        key=(r['seed'],r['task'])
        require(type(r['seed']) is int and key in CASES and key not in rows,'duplicate or unknown case')
        for k in ('validationMse','testMse'):metrics(r[k])
        times(r['fitSeconds']);adapter(r)
        splits=r['splitSha256']
        require(type(splits) is list and len(splits)==3 and all(type(x) is str and re.fullmatch('[0-9a-f]{64}',x) for x in splits) and len(set(splits))==3,'split identity')
        require(r['selected']==min(METHODS,key=lambda k:(r['validationMse'][k],k)),'selection')
        if schema=='af-pte-010-v1':
            metrics(r['previousTestMse']);times(r['previousFitSeconds'])
            require(r['guardedSelection']==guard(r['validationMse']),'guarded selection')
            require(r['guardedTestMse']==r['testMse'][r['guardedSelection']],'selected loss')
        rows[key]=r
    require(set(rows)==CASES,'case population')
    return rows
def verify(raw):
    d=parse(raw);schema=d.get('schema')
    require(schema in PINS and blob(raw)==PINS[schema][0],'receipt pin')
    return d,semantic(d)
def reconcile(a,b):
    require(set(a)==set(b)==CASES,'case keys')
    for key,r in b.items():
        p=a[key]
        require(r['splitSha256']==p['splitSha256'] and r['adapterSha256']==p['adapterSha256'],'historical identity')
        require(r['previousTestMse']==p['testMse'] and r['previousFitSeconds']==p['fitSeconds'],'prior evidence')
        for k in ('identity','random','pte'):
            require(r['testMse'][k]==p['testMse'][k] and r['validationMse'][k]==p['validationMse'][k],'baseline discrepancy')
def registry(raws):
    require(type(raws) is list and len(raws)==2,'receipt count')
    docs={}
    for raw in raws:
        d,rows=verify(raw);s=d['schema']
        require(s not in docs,'duplicate receipt')
        docs[s]=(d,rows,sha(raw))
    require(set(docs)==set(PINS),'missing experiment')
    a,ar,ap=docs['af-pte-009-v1'];b,br,bp=docs['af-pte-010-v1']
    reconcile(ar,br)
    nodes=[];edges=[]
    for d,rows,p in (docs[k] for k in sorted(docs)):
        rid='receipt:'+p
        nodes.append(dict(id=rid,kind='ExperimentReceipt',schema=d['schema'],sourceCommit=d['sourceCommit'],scope=SCOPE))
        for (seed,task),r in sorted(rows.items()):
            cid='case:'+sha((p+':'+str(seed)+':'+task).encode())
            selected=r.get('guardedSelection',r['selected'])
            nodes.append(dict(id=cid,kind='AdaptationObservation',seed=seed,task=task,selected=selected,
                improved=r['testMse'][selected]<r['testMse']['identity'],testMse=r['testMse'],
                sliceSha256=SLICE,ptePayloadSha256=r['adapterSha256'],payloadScope='slice-only',
                selectedAdapterArtifactVerified=False,executionPermission=False))
            edges.append(dict(source=rid,target=cid,kind='OBSERVED_CASE'))
    edges.append(dict(source='receipt:'+bp,target='receipt:'+ap,kind='RECONCILES'))
    result={'schema':'af-pte-registry-v1','state':'verified_pinned_research_receipts','nodes':nodes,'edges':edges,
        'receiptsVerified':2,'casesVerified':18,'splitReconciliations':27,
        'priorNonImprovingCases':sum(r['testMse'][r['selected']]>=r['testMse']['identity'] for r in ar.values()),
        'currentImprovingCases':sum(r['guardedTestMse']<r['testMse']['identity'] for r in br.values()),
        'recommendedResearchStrategies':dict(collections.Counter(r['guardedSelection'] for r in br.values())),
        'trainingAdmission':'HOLD','productionDispatchAuthorized':False,'executionPermission':False,
        'nativeGraphIngestionVerified':False,'independentDatasetCustody':False}
    result['projectionSha256']=sha(json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
    return result
def self_test(a,b):
    import copy
    result=registry([a,b]);require(result==registry([b,a]),'order determinism')
    n=0
    def reject(fn):
        nonlocal n
        try:fn()
        except (ValueError,KeyError,TypeError,OverflowError):n+=1
        else:raise AssertionError('negative accepted')
    reject(lambda:registry([a,a]));reject(lambda:registry([b]));reject(lambda:registry([a,b+b' ']))
    reject(lambda:parse(b'{"a":1,"a":2}'));reject(lambda:parse(b'{"a":NaN}'));reject(lambda:parse(b'x'*65537))
    original=parse(b)
    for key,value in [('scope','production'),('sliceSha256','0'*64),('sourceCommit','0'*40),
            ('executionPermission',True),('fullCheckpointHashVerified',True),('realModelTrainingExecuted',True),
            ('productionDispatchAuthorized',True),('independentDatasetCustody',True),('nativeReplayChecks',35)]:
        d=copy.deepcopy(original);d[key]=value;reject(lambda:semantic(d))
    for key,value in [('adapterSha256','0'*64),('sliceAdapterHex','00'),('ptePairs',9),('seed',999),
            ('guardedSelection','random'),('guardedTestMse',1),('splitSha256',['a']*3)]:
        d=copy.deepcopy(original);d['cases'][0][key]=value;reject(lambda:semantic(d))
    d=copy.deepcopy(original);d['cases'][0]['testMse']['pte']=-1;reject(lambda:semantic(d))
    d=copy.deepcopy(original);d['cases'][0]['validationMse']['pte']=float('inf');reject(lambda:semantic(d))
    d=copy.deepcopy(original);d['cases'][1]=d['cases'][0];reject(lambda:semantic(d))
    ar=semantic(parse(a));br=semantic(original)
    changed=copy.deepcopy(br);changed[(137,'swap')]['splitSha256'][0]='0'*64;reject(lambda:reconcile(ar,changed))
    changed=copy.deepcopy(br);changed[(137,'swap')]['previousTestMse']['identity']=0;reject(lambda:reconcile(ar,changed))
    changed=copy.deepcopy(br);changed[(137,'swap')]['testMse']['identity']=0;reject(lambda:reconcile(ar,changed))
    require(n==28,'negative count')
    return dict(result,negativeControls=n,positiveControls=2)
if __name__=='__main__':
    with open(sys.argv[1],'rb') as f:a=f.read(MAX_BYTES+1)
    with open(sys.argv[2],'rb') as f:b=f.read(MAX_BYTES+1)
    print(json.dumps(self_test(a,b),sort_keys=True))
