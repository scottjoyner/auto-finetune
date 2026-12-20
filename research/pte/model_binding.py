"""AF-PTE-003: content-bound, offline adapter identity verification.

The trusted manifest digest must come from independent custody, not the
adapter supplier. A successful binding never authorizes training or serving.
"""
import hashlib
import json
import re
import struct
from validate_adapter import validate

HEX = re.compile(r'[0-9a-f]{64}')
KEYS = {'schema','scope','architecture','dtype','endianness','pageBytes',
        'hidden','intermediate','layers','baseSha256','tokenizerSha256',
        'datasetSha256','trainerSha256','backend','adapterSha256','tensors'}
MAX_MANIFEST = 65536
MAX_FIXTURE_BYTES = 1048576


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def unique(pairs):
    out = {}
    for k,v in pairs:
        if k in out:
            raise ValueError('duplicate field')
        out[k] = v
    return out


def verify(manifest, trusted_pin, adapter, artifacts):
    if type(manifest) is not bytes or not 0 < len(manifest) <= MAX_MANIFEST:
        raise ValueError('manifest size')
    if not isinstance(trusted_pin,str) or not HEX.fullmatch(trusted_pin) or digest(manifest) != trusted_pin:
        raise ValueError('untrusted manifest')
    m = json.loads(manifest, object_pairs_hook=unique)
    if type(m) is not dict or set(m) != KEYS or canonical(m) != manifest:
        raise ValueError('schema or canonical encoding')
    if (m['schema'],m['scope'],m['architecture'],m['dtype'],m['endianness'],m['pageBytes'],m['backend']) != (
        'af-pte-binding-v1','synthetic-fixture','qwen-compatible-fixture','BF16','little',4096,'linux-cpu-mmap'):
        raise ValueError('unsupported identity or layout')
    if type(m['layers']) is not list:
        raise ValueError('layers')
    q=validate(adapter,hidden=m['hidden'],intermediate=m['intermediate'],layers=tuple(m['layers']))
    if q['adapterSha256'] != m['adapterSha256']:
        raise ValueError('adapter digest')
    if type(artifacts) is not dict or set(artifacts) != {'base','tokenizer','dataset','trainer','tensors'}:
        raise ValueError('artifact set')
    for key in ('base','tokenizer','dataset','trainer'):
        raw=artifacts[key]
        if type(raw) is not bytes or not 0 < len(raw) <= MAX_FIXTURE_BYTES or digest(raw) != m[key+'Sha256']:
            raise ValueError('artifact digest: '+key)
    if type(m['tensors']) is not list or len(m['tensors']) != len(m['layers']):
        raise ValueError('tensor count')
    if type(artifacts['tensors']) is not dict or len(artifacts['tensors']) != len(m['layers']):
        raise ValueError('tensor artifact count')
    size=m['hidden']*m['intermediate']*2
    base=artifacts['base']
    # Fixture base is exactly the ordered tensor concatenation. Real model
    # containers require an independently qualified safetensors extractor.
    if size*len(m['layers']) != len(base):
        raise ValueError('base layout')
    for slot,(layer,t) in enumerate(zip(m['layers'],m['tensors'])):
        name=f'model.layers.{layer}.mlp.gate_proj.weight'
        if type(t) is not dict or set(t) != {'name','shape','sha256','offset','bytes'}:
            raise ValueError('tensor schema')
        if t['name'] != name or t['shape'] != [m['intermediate'],m['hidden']] or type(t['offset']) is not int or t['offset'] != slot*size or type(t['bytes']) is not int or t['bytes'] != size:
            raise ValueError('tensor layout')
        raw=artifacts['tensors'].get(name)
        if type(raw) is not bytes or len(raw)!=size or digest(raw)!=t['sha256'] or raw!=base[slot*size:(slot+1)*size]:
            raise ValueError('tensor binding')
    return {'schema':'af-pte-binding-receipt-v1','state':'fixture_binding_verified',
            'manifestSha256':trusted_pin,'baseSha256':m['baseSha256'],
            'adapterSha256':q['adapterSha256'],'tensorsVerified':len(m['layers']),
            'realModelIdentityVerified':False,'executionPermission':False,
            'trainingExecuted':False,'productionDispatchAuthorized':False}


def self_test():
    import copy
    h,i=1024,8
    layers=[12,15]
    names=[f'model.layers.{l}.mlp.gate_proj.weight' for l in layers]
    tensors={names[0]:b'a'*(h*i*2),names[1]:b'b'*(h*i*2)}
    artifacts=dict(base=b''.join(tensors.values()),tokenizer=b'fixture tokenizer',dataset=b'fixture dataset',trainer=b'fixture trainer',tensors=tensors)
    adapter=struct.pack('<8sIIIIII',b'PTEADPT1',1,1,4096,2,h,i)+struct.pack('<IIII',0,1,4,5)
    m=dict(schema='af-pte-binding-v1',scope='synthetic-fixture',architecture='qwen-compatible-fixture',
           dtype='BF16',endianness='little',pageBytes=4096,hidden=h,intermediate=i,layers=layers,
           backend='linux-cpu-mmap',adapterSha256=digest(adapter),
           tensors=[dict(name=n,shape=[i,h],sha256=digest(tensors[n]),offset=j*h*i*2,bytes=h*i*2) for j,n in enumerate(names)])
    m.update({k+'Sha256':digest(artifacts[k]) for k in ('base','tokenizer','dataset','trainer')})
    raw=canonical(m); pin=digest(raw)
    r=verify(raw,pin,adapter,artifacts)
    assert r['state']=='fixture_binding_verified' and r['tensorsVerified']==2
    assert not r['executionPermission'] and not r['realModelIdentityVerified']
    failures=0
    def reject(x=raw,p=pin,a=adapter,art=artifacts):
        nonlocal failures
        try: verify(x,p,a,art)
        except (ValueError,TypeError,RecursionError,KeyError): failures+=1
        else: raise AssertionError('unexpected acceptance')
    reject(p='0'*64)
    reject(a=adapter[:-1])
    reject(a=adapter[:-1]+b'\x00' if adapter[-1]!=0 else adapter[:-1]+b'\x01')
    for key in ('base','tokenizer','dataset','trainer'):
        reject(art=dict(artifacts,**{key:artifacts[key]+b'!'}))
    reject(art=dict(artifacts,tensors={**tensors,names[0]:tensors[names[1]]}))
    reject(art=dict(artifacts,tensors={names[0]:tensors[names[0]]}))
    for key,value in (('dtype','FP16'),('endianness','big'),('backend','cuda'),('layers',[15,12]),('pageBytes',8192),('scope','production'),('architecture','other'),('hidden',2048)):
        q=canonical(dict(m,**{key:value}));reject(x=q,p=digest(q))
    for key,value in (('name','wrong'),('shape',[h,i]),('offset',4096),('bytes',1),('sha256','0'*64)):
        q=copy.deepcopy(m);q['tensors'][0][key]=value;q=canonical(q);reject(x=q,p=digest(q))
    q=raw[:-1]+b',"schema":"af-pte-binding-v1"}';reject(x=q,p=digest(q))
    q=raw+b' ';reject(x=q,p=digest(q))
    assert failures==24,failures
    print(json.dumps(dict(r,positiveCases=1,negativeCases=failures,totalCases=1+failures),sort_keys=True))


if __name__=='__main__':
    self_test()
