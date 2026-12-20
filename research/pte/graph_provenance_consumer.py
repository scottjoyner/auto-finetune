"""AF-PTE-014: independent read-only provenance consumer and admission witness.
Consumes only pinned evidence, never opens a native journal or dispatches work.
"""
import collections,copy,hashlib,json,math,re,sys
PIN='07ab10d09bbb699a6a483adc631f2428ee91cf0149889d8e9568b62c1f2b596f'
BLOB='2f3ee194b91488062c9956228304749dd4379f31'
RESERVE_KIB=2048*1024
def req(ok,why):
    if not ok:raise ValueError(why)
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def digest(x):return type(x) is str and re.fullmatch('[0-9a-f]{64}',x) is not None
def metric(x):return type(x) in (int,float) and math.isfinite(x) and x>=0
def load(raw):
    req(type(raw) is bytes and 0<len(raw)<=65536,'receipt size')
    req(hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==BLOB,'receipt pin')
    r=json.loads(raw)
    req(r['trainingAdmission']=='HOLD' and r['nativeGraphIngestionVerified'] is False,'authority')
    g=r['projection']
    req(sha(canonical(g))==r['projectionSha256']==PIN,'projection pin')
    return g
def consume(g):
    req(g['schema']=='af-pte-native-projection-v1' and g['executionPermission'] is False and g['nativeGraphIngestionVerified'] is False,'scope')
    ns=g['nodes'];es=g['edges']
    req(len(ns)==34 and len(es)==44,'counts')
    nodes={n['id']:n for n in ns}
    req(len(nodes)==34,'duplicate node')
    incoming=collections.defaultdict(list);seen=set()
    for n in ns:
        req(n.get('executionPermission',False) is False,'node authority')
    allowed={'OBSERVED_CASE':('ExperimentReceipt','AdaptationObservation'),'RECONCILES':('ExperimentReceipt','ExperimentReceipt'),
        'EVALUATES_SELECTION':('EvaluationReceipt','SelectionReceipt'),'COMMITS_CASE':('SelectionReceipt','FreshAdaptationCase'),
        'EVALUATES_CASE':('EvaluationReceipt','FreshAdaptationCase')}
    for e in es:
        a,b,k=e['source'],e['target'],e['kind']
        req(a in nodes and b in nodes and (a,b,k) not in seen,'edge')
        req(k in allowed and (nodes[a]['kind'],nodes[b]['kind'])==allowed[k],'edge types')
        seen.add((a,b,k));incoming[b].append((k,a))
    results=[];cases=set()
    for n in sorted(ns,key=lambda n:n['id']):
        if n['kind']!='FreshAdaptationCase':continue
        key=(n['seed'],n['task'])
        req(key not in cases,'duplicate case');cases.add(key)
        links=dict(incoming[n['id']])
        req(len(incoming[n['id']])==2 and set(links)=={'COMMITS_CASE','EVALUATES_CASE'},'case provenance')
        sr,er=links['COMMITS_CASE'],links['EVALUATES_CASE']
        req((er,sr,'EVALUATES_SELECTION') in seen,'selection relationship')
        req(nodes[sr]['bundleSha256']==nodes[er]['bundleSha256'] and digest(nodes[sr]['bundleSha256']),'bundle identity')
        req(n['payloadScope']=='slice-only' and digest(n['artifactSha256']),'artifact scope')
        req(all(digest(n[k]) for k in ('trainSha256','validationSha256','testSha256')) and len({n[k] for k in ('trainSha256','validationSha256','testSha256')})==3,'splits')
        a,b=n['baseMse'],n['selectedMse']
        req(metric(a) and metric(b),'loss')
        req(n['improved'] is (b<a) and n['regressed'] is (b>a) and n['unchanged'] is (b==a),'outcome')
        req(n['selected'] in ('identity','pte','rank1','hybrid'),'strategy')
        req(n['selected']!='identity' or a==b,'identity fallback')
        results.append(dict(caseId=n['id'],seed=n['seed'],task=n['task'],strategy=n['selected'],
            selectionReceipt=sr,evaluationReceipt=er,artifactSha256=n['artifactSha256'],
            relativeGain=(a-b)/a if a else None,outcome='improved' if b<a else 'regressed' if b>a else 'unchanged',
            executionPermission=False))
    req(cases=={(s,t) for s in (613,827,1091) for t in ('swap','hybrid','rank1','identity')},'population')
    return results
def admission(swap):
    req(type(swap) is int and swap>=0,'swap evidence')
    return dict(state='HOLD',reason='free_swap_below_session_reserve' if swap<RESERVE_KIB else 'independent_build_lease_missing',
        swapFreeKiB=swap,documentedSessionReserveKiB=RESERVE_KIB,
        reserveDeficitKiB=max(0,RESERVE_KIB-swap),buildLeaseVerified=False,executionPermission=False)
def run(raw,swap):
    g=load(raw);rows=consume(g);assert rows==consume(g)
    tests=0
    def reject(fn):
        nonlocal tests
        try:fn()
        except (ValueError,KeyError,TypeError):tests+=1
        else:raise AssertionError('negative accepted')
    reject(lambda:load(raw+b' '))
    for field,value in [('executionPermission',True),('nativeGraphIngestionVerified',True)]:
        h=copy.deepcopy(g);h[field]=value;reject(lambda:consume(h))
    i=next(i for i,n in enumerate(g['nodes']) if n['kind']=='FreshAdaptationCase')
    for field,value in [('executionPermission',True),('payloadScope','full-model'),('artifactSha256','bad'),('selected','random'),('regressed',True),('selectedMse',-1),('testSha256',g['nodes'][i]['trainSha256'])]:
        h=copy.deepcopy(g);h['nodes'][i][field]=value;reject(lambda:consume(h))
    h=copy.deepcopy(g);h['edges'][0]=h['edges'][1];reject(lambda:consume(h))
    h=copy.deepcopy(g);h['edges'][0]['kind']='UNKNOWN';reject(lambda:consume(h))
    h=copy.deepcopy(g);h['edges'][0]['target']='missing';reject(lambda:consume(h))
    h=copy.deepcopy(g);h['nodes'][0]=h['nodes'][1];reject(lambda:consume(h))
    for x in (True,-1,None):reject(lambda:admission(x))
    assert admission(RESERVE_KIB)['executionPermission'] is False
    assert tests==17
    return dict(schema='af-pte-014-readonly-consumer-v1',projectionSha256=PIN,caseQueries=rows,
        casesVerified=len(rows),provenanceLinksVerified=3*len(rows),negativeControls=tests,
        outcomes=dict(collections.Counter(r['outcome'] for r in rows)),
        strategies=dict(collections.Counter(r['strategy'] for r in rows)),admission=admission(swap),
        nativeGraphIngestionVerified=False,productionDispatchAuthorized=False,executionPermission=False)
if __name__=='__main__':
    with open(sys.argv[1],'rb') as f:raw=f.read(65537)
    print(json.dumps(run(raw,int(sys.argv[2])),sort_keys=True))
