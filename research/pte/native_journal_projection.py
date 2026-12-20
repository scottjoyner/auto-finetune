"""AF-PTE-013: pinned, read-only journal input projection. No graph writes."""
import hashlib,json,math,re,sys,copy
PINS=('a7fd856eab165093abe0e996b7e0b0c19633570c','a2fd5d94929b8e1605a4d845bbf763f465bc4435','01d7756f5c4c4df49177d48a609676af442468bc')
COMMIT='3876a9ae1720b65548d432da0ac8dadc584a12d6'
SOURCE='8bb909b739fee3b58cc98984953f5507f36e923d'
KEYS={(s,t) for s in (613,827,1091) for t in ('swap','hybrid','rank1','identity')}
METHODS={'identity','random','pte','rank1','hybrid'}
def req(c,m):
    if not c:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canonical(d):return json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(x):return isinstance(x,str) and re.fullmatch('[0-9a-f]{64}',x)
def metric(x):return type(x) in (int,float) and math.isfinite(x) and x>=0
def parse(raw,pin):
    req(type(raw) is bytes and 0<len(raw)<=65536,'size')
    req(hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==pin,'pin')
    return json.loads(raw)
def keyed(rows):
    req(type(rows) is list and len(rows)==12,'population')
    out={}
    for r in rows:
        k=(r['seed'],r['task']);req(k in KEYS and k not in out,'case key');out[k]=r
    return out
def build(g,s,e,hashes):
    req(g['schema']=='af-pte-registry-v1' and s['schema']=='af-pte-012-selection-v1' and e['schema']=='af-pte-012-evaluation-v1','schema')
    req(all(d['executionPermission'] is False for d in (g,s,e)),'authority')
    req(g['trainingAdmission']=='HOLD' and g['nativeGraphIngestionVerified'] is False and e['nativeGraphIngestionVerified'] is False,'ingestion or gate')
    req(s['testGenerated'] is False and e['testGeneratedAfterCommit'] is True and e['selectionCommit']==COMMIT,'temporal order')
    req(s['sourceCommit']==e['sourceCommit']==SOURCE and s['bundleSha256']==e['bundleSha256'] and digest(s['bundleSha256']),'artifact binding')
    req(e['independentDatasetCustody'] is False and e['productionDispatchAuthorized'] is False and e['realModelTrainingExecuted'] is False,'promotion')
    req(e['testExamples']==1152,'example count')
    req(len(g['nodes'])==20 and len(g['edges'])==19,'prior graph size')
    ns=copy.deepcopy(g['nodes']);es=copy.deepcopy(g['edges'])
    sr='receipt:'+hashes[1];er='receipt:'+hashes[2]
    for rid,kind,d in ((sr,'SelectionReceipt',s),(er,'EvaluationReceipt',e)):
        ns.append(dict(id=rid,kind=kind,sourceCommit=d['sourceCommit'],bundleSha256=d['bundleSha256'],executionPermission=False))
    es.append(dict(source=er,target=sr,kind='EVALUATES_SELECTION'))
    a,b=keyed(s['cases']),keyed(e['cases'])
    for key,r in sorted(a.items()):
        q=b[key];m=r['validationMse']
        req(set(m)==METHODS and all(metric(v) for v in m.values()),'validation metrics')
        best=min(('pte','rank1','hybrid'),key=lambda k:(m[k],k))
        choice=best if m['identity']-m[best]>=max(1e-8,.05*m['identity']) else 'identity'
        req(choice==r['selected']==q['selected'],'selection')
        req(r['selectedArtifactSha256']==q['artifactSha256'] and digest(q['artifactSha256']),'artifact digest')
        req(all(digest(r[x]) for x in ('trainSha256','validationSha256')) and digest(q['testSha256']) and len({r['trainSha256'],r['validationSha256'],q['testSha256']})==3,'split')
        x,y=q['baseMse'],q['selectedMse'];req(metric(x) and metric(y),'test loss')
        req(q['improved'] is (y<x) and q['unchanged'] is (y==x) and q['regressed'] is (y>x),'outcome')
        cid='case:'+sha(canonical([hashes[2],*key]))
        ns.append(dict(id=cid,kind='FreshAdaptationCase',seed=key[0],task=key[1],selected=choice,
            artifactSha256=q['artifactSha256'],trainSha256=r['trainSha256'],validationSha256=r['validationSha256'],
            testSha256=q['testSha256'],baseMse=x,selectedMse=y,improved=y<x,unchanged=y==x,regressed=y>x,
            executionPermission=False,payloadScope='slice-only'))
        es.extend([dict(source=sr,target=cid,kind='COMMITS_CASE'),dict(source=er,target=cid,kind='EVALUATES_CASE')])
    ids={n['id'] for n in ns}
    req(len(ids)==len(ns)==34,'node uniqueness')
    edges={(x['source'],x['target'],x['kind']) for x in es}
    req(len(edges)==len(es)==44 and all(a in ids and b in ids for a,b,_ in edges),'edge integrity')
    return dict(schema='af-pte-native-projection-v1',nodes=ns,edges=es,receiptSha256=list(hashes),executionPermission=False,nativeGraphIngestionVerified=False)
def run(raws):
    docs=[parse(r,p) for r,p in zip(raws,PINS)]
    hashes=[sha(r) for r in raws]
    out=build(*docs,hashes);assert out==build(*docs,hashes)
    count=0
    def reject(fn):
        nonlocal count
        try:fn()
        except (ValueError,KeyError,TypeError):count+=1
        else:raise AssertionError('unexpected acceptance')
    for i in range(3):reject(lambda:parse(raws[i]+b' ',PINS[i]))
    for index,key,value in ((0,'executionPermission',True),(1,'testGenerated',True),(2,'selectionCommit','0'*40),(2,'realModelTrainingExecuted',True),(2,'testExamples',0)):
        d=copy.deepcopy(docs);d[index][key]=value;reject(lambda:build(*d,hashes))
    for key,value in [('artifactSha256','0'*64),('selected','random'),('selectedMse',-1),('improved',False),('testSha256',docs[1]['cases'][0]['trainSha256'])]:
        d=copy.deepcopy(docs);d[2]['cases'][0][key]=value;reject(lambda:build(*d,hashes))
    d=copy.deepcopy(docs);d[2]['cases'][1]=d[2]['cases'][0];reject(lambda:build(*d,hashes))
    assert count==14
    return out,count
if __name__=='__main__':
    raws=[open(p,'rb').read(65537) for p in sys.argv[1:]]
    req(len(raws)==3,'inputs')
    out,n=run(raws);print(canonical(out).decode())
