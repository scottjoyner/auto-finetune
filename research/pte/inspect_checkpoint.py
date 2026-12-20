"""AF-PTE-006: bounded, read-only safetensors metadata qualification.
No tensor payload reads, model imports, downloads, or training authority.
"""
import hashlib
import json
import os
import pathlib
import struct
import sys

MAX_HEADER = 4 * 1024 * 1024
MAX_META = 16 * 1024 * 1024
WIDTH = {'BF16':2,'F16':2,'F32':4,'F64':8,'I64':8,'I32':4,'I16':2,'I8':1,'U8':1,'BOOL':1}

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def unique(pairs):
    out={}
    for k,v in pairs:
        if k in out:
            raise ValueError('duplicate key')
        out[k]=v
    return out

def parse(raw):
    return json.loads(raw,object_pairs_hook=unique)

def meta(path):
    with path.open('rb') as f:
        raw=f.read(MAX_META+1)
    if not 0<len(raw)<=MAX_META:
        raise ValueError('metadata size')
    return raw

def header(path):
    with path.open('rb') as f:
        st=os.fstat(f.fileno())
        prefix=f.read(8)
        if len(prefix)!=8:
            raise ValueError('short prefix')
        n=struct.unpack('<Q',prefix)[0]
        if not 0<n<=MAX_HEADER or n>st.st_size-8:
            raise ValueError('header bound')
        raw=f.read(n)
        if len(raw)!=n:
            raise ValueError('short header')
    h=parse(raw)
    if type(h) is not dict:
        raise ValueError('header object')
    entries={k:v for k,v in h.items() if k!='__metadata__'}
    validate(entries,st.st_size-8-n)
    return entries,sha(raw),n,st.st_size

def validate(entries,payload):
    spans=[]
    if not entries or len(entries)>20000:
        raise ValueError('tensor count')
    for name,v in entries.items():
        if not name or type(v) is not dict or set(v)!={'dtype','shape','data_offsets'}:
            raise ValueError('tensor schema')
        dtype=v['dtype']; shape=v['shape']; offsets=v['data_offsets']
        if dtype not in WIDTH or type(shape) is not list or len(shape)>8 or any(type(x) is not int or not 0<=x<=2**31 for x in shape):
            raise ValueError('dtype or shape')
        if type(offsets) is not list or len(offsets)!=2 or any(type(x) is not int for x in offsets):
            raise ValueError('offset schema')
        a,b=offsets
        size=WIDTH[dtype]
        for dim in shape: size*=dim
        if not 0<=a<=b<=payload or b-a!=size:
            raise ValueError('tensor bounds')
        spans.append((a,b))
    end=0
    for a,b in sorted(spans):
        if a!=end:
            raise ValueError('payload overlap or gap')
        end=b
    if end!=payload:
        raise ValueError('payload coverage')

def inspect(root):
    cfg=meta(root/'config.json')
    c=parse(cfg)
    if c.get('model_type')!='qwen2':
        raise ValueError('unqualified model family')
    h,i,l=(c[k] for k in ('hidden_size','intermediate_size','num_hidden_layers'))
    if any(type(x) is not int or not 0<x<=65536 for x in (h,i,l)) or l>128:
        raise ValueError('config dimensions')
    if h*2!=4096:
        raise ValueError('requires one BF16 row per page')
    entries,pin,n,size=header(root/'model.safetensors')
    gates=[]
    for layer in range(l):
        name=f'model.layers.{layer}.mlp.gate_proj.weight'
        v=entries.get(name)
        if not v or v['dtype']!='BF16' or v['shape']!=[i,h]:
            raise ValueError('gate geometry')
        a,b=v['data_offsets']
        gates.append({'layer':layer,'tensor':name,'pages':(b-a)//4096,
                      'fileOffsetModulo4096':(8+n+a)%4096})
    tokenizer=meta(root/'tokenizer.json')
    return dict(schema='af-pte-checkpoint-metadata-v1',state='metadata_geometry_verified',
        architecture='Qwen2ForCausalLM',hidden=h,intermediate=i,layers=l,
        tensorCount=len(entries),fileBytes=size,headerBytes=n,headerSha256=pin,
        configSha256=sha(cfg),tokenizerSha256=sha(tokenizer),gates=gates,
        gatePayloadBytes=l*i*h*2,licenseFilePresent=(root/'LICENSE').is_file(),
        checkpointRevisionVerified=False,weightPayloadIdentityVerified=False,
        modelTrainingExecuted=False,productionDispatchAuthorized=False)

def self_test():
    good={'x':{'dtype':'BF16','shape':[2,4],'data_offsets':[0,16]}}
    validate(good,16)
    cases=[(good,15),(good,17),({'x':dict(good['x'],data_offsets=[1,17])},17),
        ({'x':dict(good['x'],shape=[True,4])},16),
        ({'x':dict(good['x'],dtype='unknown')},16),
        ({'x':dict(good['x'],data_offsets=[0,15])},16),
        ({'x':good['x'],'y':good['x']},16),({},0)]
    for entries,size in cases:
        try: validate(entries,size)
        except ValueError: pass
        else: raise AssertionError('invalid metadata accepted')
    try: parse(b'{"x":1,"x":2}')
    except ValueError: pass
    else: raise AssertionError('duplicate accepted')
    return 10

if __name__=='__main__':
    result=inspect(pathlib.Path(sys.argv[1]))
    result['controlsPassed']=self_test()
    print(json.dumps(result,sort_keys=True))
