"""AF-PTE-015: bounded checkpoint provenance and training payload planner.
Reads only small local config metadata and file stat; historical tokenizer
digest is reconciled against the published upstream pin. Never launches work.
"""
import hashlib,json,math,pathlib,sys
ROOT=pathlib.Path('/nas/models/RefinedToolCallV5-3b')
REV='9700aa2067ce6e0e688e5547075033ac72d88c31'
WEIGHT_SHA='1e64a0fc8121c4aa9d2110318280ecad3916513c6a64f8035b8a64ba65911a52'
TOKEN_SHA='b17e16899b7fab7e695509f84bac5f10ed12804f0a590e935941e5af7f092f7f'
WEIGHT_BYTES=6171927112
PRIOR_BLOB='dad94d2e06ccab690b6ec0297e292d106e00cf45'
def req(ok,reason):
    if not ok:raise ValueError(reason)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def plan(h,i,l,r,swaps):
    req(all(type(x) is int and x>0 for x in (h,i,l,r,swaps)),'geometry')
    req(4096%(2*h)==0 and i%(4096//(2*h))==0,'page geometry')
    pages=h*i*2//4096
    req(swaps<=pages//2,'swap limit')
    return dict(hidden=h,intermediate=i,layers=l,rowsPerPage=4096//(2*h),pagesPerLayer=pages,
        alignedLayerBytes=h*i*2,alignedAllGateBytes=h*i*l*2,rank=r,swaps=swaps,
        rankParameters=r*(h+i),rankBf16PayloadBytes=2*r*(h+i),
        ptePayloadBytes=32+8*swaps,hybridPayloadBytes=32+8*swaps+2*r*(h+i))
def gate(swap,io,weightVerified,lease):
    req(type(swap) is int and swap>=0 and type(io) in (float,int) and math.isfinite(io) and io>=0,'resource evidence')
    req(type(weightVerified) is bool and type(lease) is bool,'authority types')
    reasons=[]
    if swap<2097152:reasons.append('swap_reserve')
    if io>=1:reasons.append('io_pressure_review')
    if not weightVerified:reasons.append('weight_identity')
    if not lease:reasons.append('independent_placement')
    return dict(state='HOLD' if reasons else 'review_only',reasons=reasons,executionPermission=False)
def run(raw,swap,io):
    req(hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==PRIOR_BLOB,'prior pin')
    prior=json.loads(raw)
    with (ROOT/'config.json').open('rb') as f:cfg=f.read(65537)
    req(len(cfg)<=65536,'config size')
    c=json.loads(cfg)
    req(sha(cfg)==prior['configSha256'],'local configuration drift')
    req((c['hidden_size'],c['intermediate_size'],c['num_hidden_layers'])==(2048,11008,36),'model dimensions')
    size=(ROOT/'model.safetensors').stat().st_size
    req(size==WEIGHT_BYTES==prior['fileBytes'],'weight size')
    req(prior['tokenizerSha256']==TOKEN_SHA,'historical tokenizer mismatch')
    plans={'local3B':plan(2048,11008,36,8,64),'alternativeQwen3_0_6B':plan(1024,3072,28,8,64)}
    n=0
    for args in ((2048,11008,36,8,999999),(1023,3072,28,8,64),(2048,11008,36,True,64),(2048,11008,36,0,64)):
        try:plan(*args)
        except ValueError:n+=1
        else:raise AssertionError('invalid plan')
    for args in ((True,0,False,False),(-1,0,False,False),(0,float('nan'),False,False),(0,0,1,False)):
        try:gate(*args)
        except ValueError:n+=1
        else:raise AssertionError('invalid resource evidence')
    assert gate(2097152,0,True,True)['executionPermission'] is False
    return dict(schema='af-pte-015-planning-v1',upstream='RefinedNeuro/RefinedToolCallV5-3b',
        upstreamRevision=REV,declaredUpstreamLicense='Apache-2.0',
        upstreamWeightSha256=WEIGHT_SHA,weightFileBytes=size,weightSizeMatched=True,
        historicalTokenizerSha256=TOKEN_SHA,historicalTokenizerMatched=True,
        freshTokenizerHashPerformed=False,localConfigSha256=sha(cfg),
        localTransformersVersion=c['transformers_version'],upstreamConfigByteIdentityVerified=False,
        localLicenseFilePresent=(ROOT/'LICENSE').is_file(),fullWeightHashVerified=False,
        plans=plans,planningControls=n+1,admission=gate(swap,io,False,False),
        nativeBuildExecuted=False,trainingExecuted=False,productionDispatchAuthorized=False)
if __name__=='__main__':
    with open(sys.argv[1],'rb') as f:raw=f.read(65537)
    print(json.dumps(run(raw,int(sys.argv[2]),float(sys.argv[3])),sort_keys=True))
