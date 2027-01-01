"""AF-PTE-016 fixture verifier. No real checkpoint admission or CLI file inputs."""
import hashlib, json, os, re, stat, tempfile
from pathlib import Path

LIMIT=1024*1024
CHUNK=4096
HEX=re.compile(r"[0-9a-f]{64}")
def need(ok,why):
    if not ok: raise ValueError(why)
def sha(b): return hashlib.sha256(b).hexdigest()
def canonical(v): return json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def identity(s):
    need(stat.S_ISREG(s.st_mode) and 0<s.st_size<=LIMIT,"fixture size or type")
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
def check(f,path,pin):
    need(identity(os.fstat(f.fileno()))==pin and identity(os.lstat(path))==pin,"identity drift")
def opened(path):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    try:
        f=os.fdopen(fd,"rb")
    except BaseException:
        os.close(fd);raise
    return f
def start(path,expected):
    need(type(expected) is str and HEX.fullmatch(expected),"expected digest")
    with opened(path) as f:
        pin=identity(os.fstat(f.fileno()));check(f,path,pin)
    return {"schema":"af-pte-016-fixture-v1","identity":pin,"expected":expected,"chunk":CHUNK,"rows":[]}
def validate(s,pin):
    need(type(pin) is str and HEX.fullmatch(pin) and sha(canonical(s))==pin,"resume pin")
    need(type(s) is dict and set(s)=={"schema","identity","expected","chunk","rows"},"schema")
    need(s["schema"]=="af-pte-016-fixture-v1" and type(s["chunk"]) is int and s["chunk"]==CHUNK,"schema or chunk")
    i=s["identity"];need(type(i) is list and len(i)==5 and all(type(x) is int and x>=0 for x in i) and 0<i[2]<=LIMIT,"identity")
    need(type(s["expected"]) is str and HEX.fullmatch(s["expected"]),"expected")
    rows=s["rows"];need(type(rows) is list and len(rows)<=(i[2]+CHUNK-1)//CHUNK,"row count")
    for j,r in enumerate(rows):
        need(type(r) is list and len(r)==3 and type(r[0]) is int and type(r[1]) is int and r[:2]==[j*CHUNK,min(CHUNK,i[2]-j*CHUNK)] and type(r[2]) is str and HEX.fullmatch(r[2]),"row geometry")
def step(path,s,pin,budget):
    validate(s,pin);need(type(budget) is int and 1<=budget<=2,"fixture lease budget")
    out=json.loads(canonical(s)); rows=out["rows"]; size=s["identity"][2]
    with opened(path) as f:
        check(f,path,s["identity"])
        for _ in range(budget):
            offset=len(rows)*CHUNK
            if offset>=size: break
            f.seek(offset);n=min(CHUNK,size-offset);raw=f.read(n)
            need(len(raw)==n,"short read");check(f,path,s["identity"])
            rows.append([offset,n,sha(raw)])
        check(f,path,s["identity"])
    return out
def finalize(path,s,pin):
    validate(s,pin);size=s["identity"][2]
    need(len(s["rows"])==(size+CHUNK-1)//CHUNK,"incomplete ledger")
    h=hashlib.sha256()
    with opened(path) as f:
        check(f,path,s["identity"])
        for offset,n,d in s["rows"]:
            raw=f.read(n);need(len(raw)==n and sha(raw)==d,"chunk mismatch")
            h.update(raw);check(f,path,s["identity"])
        need(not f.read(1),"extra bytes");check(f,path,s["identity"])
    need(h.hexdigest()==s["expected"],"full digest mismatch")
    return {"state":"fixture_verified","sha256":h.hexdigest(),"bytes":size,"chunks":len(s["rows"]),"realModelIdentityVerified":False,"executionPermission":False}
def self_test():
    results={}
    def test(name,fn):
        fn();results[name]="PASS"
    def reject(name,fn):
        try:fn()
        except (ValueError,OSError):results[name]="PASS"
        else:raise AssertionError(name+" unexpectedly accepted")
    def seal(s):return sha(canonical(s))
    def copy(s):return json.loads(canonical(s))
    with tempfile.TemporaryDirectory(prefix="af-pte-016-fixture-") as d:
        p=Path(d)/"fixture.bin";raw=bytes(range(251))*53;p.write_bytes(raw)
        s=start(p,sha(raw));a=step(p,s,seal(s),1)
        test("one_chunk_budget",lambda:need(len(a["rows"])==1 and len(s["rows"])==0,"budget"))
        reject("incomplete_finalize",lambda:finalize(p,a,seal(a)))
        b=step(p,copy(a),seal(a),2);c=step(p,copy(b),seal(b),2)
        test("resume_and_tail",lambda:need([r[1] for r in c["rows"]]==[4096,4096,4096,1015],"tail"))
        result=finalize(p,c,seal(c))
        test("standard_digest",lambda:need(result["sha256"]==sha(raw) and not result["executionPermission"],"digest"))
        test("complete_step_idempotent",lambda:need(step(p,c,seal(c),1)==c,"idempotence"))
        test("chunk_hashes_not_full_digest",lambda:need(sha(b"".join(bytes.fromhex(r[2]) for r in c["rows"]))!=sha(raw),"distinct"))
        reject("bad_budget",lambda:step(p,s,seal(s),3))
        reject("boolean_budget",lambda:step(p,s,seal(s),True))
        reject("missing_pin",lambda:step(p,a,"0"*64,1))
        reject("wrong_expected_type",lambda:start(p,False))
        bad=copy(c);bad["rows"][0][0]=1
        reject("offset_gap",lambda:finalize(p,bad,seal(bad)))
        bad=copy(c);bad["rows"][1]=bad["rows"][0]
        reject("duplicate_offset",lambda:finalize(p,bad,seal(bad)))
        bad=copy(c);bad["rows"][-1][1]+=1
        reject("wrong_tail",lambda:finalize(p,bad,seal(bad)))
        bad=copy(c);bad["rows"][0][2]="0"*64
        reject("chunk_digest_mismatch",lambda:finalize(p,bad,seal(bad)))
        bad=copy(c);bad["expected"]="0"*64
        reject("full_digest_mismatch",lambda:finalize(p,bad,seal(bad)))
        bad=copy(c);bad["rows"][0][2]="0"*64
        reject("tampered_receipt_pin",lambda:finalize(p,bad,seal(c)))
        link=Path(d)/"link";link.symlink_to(p)
        reject("symlink",lambda:start(link,sha(raw)))
        reject("directory",lambda:start(Path(d),sha(raw)))
        large=Path(d)/"large";large.write_bytes(b"x"*(LIMIT+1))
        reject("fixture_cap",lambda:start(large,sha(raw)))
        p.write_bytes(raw[:-1])
        reject("truncation",lambda:step(p,a,seal(a),1))
        p.write_bytes(raw);before=start(p,sha(raw));p.write_bytes(b"Z"+raw[1:])
        reject("same_size_mutation",lambda:step(p,before,seal(before),1))
        p.write_bytes(raw);before=start(p,sha(raw));replacement=Path(d)/"replacement";replacement.write_bytes(raw);replacement.replace(p)
        reject("path_replacement",lambda:step(p,before,seal(before),1))
    return {"schema":"af-pte-016-fixture-receipt-v1","sourceSha256":sha(Path(__file__).read_bytes()),"tests":results,"passed":len(results),"total":len(results),"fixture":result,"realModelIdentityVerified":False,"trainingExecuted":False,"productionDispatchAuthorized":False,"executionPermission":False}
if __name__=="__main__":
    print(json.dumps(self_test(),sort_keys=True))
