"""Fixture-only append journal; process interruption tests on local ext4."""
import hashlib,json,os,stat,tempfile
from pathlib import Path
import checkpoint_fixture_verifier as v

MAX_RECORD=65536
def need(ok,why):
    if not ok:raise ValueError(why)
def unique(pairs):
    d={}
    for k,val in pairs:
        need(k not in d,"duplicate key");d[k]=val
    return d
def pin(record):return v.sha(v.canonical(record))
def validate(record,p):
    need(type(record) is dict and set(record)=={"schema","parent","generation","ledger"},"record schema")
    need(type(p) is str and v.HEX.fullmatch(p) and pin(record)==p,"record pin")
    need(record["schema"]=="af-pte-016-journal-fixture-v1","schema")
    g=record["generation"];parent=record["parent"]
    need(type(g) is int and 0<=g<=256,"generation")
    need((g==0 and parent is None) or (g>0 and type(parent) is str and v.HEX.fullmatch(parent)),"parent")
    s=record["ledger"];v.validate(s,v.sha(v.canonical(s)))
    need((g==0 and not s["rows"]) or (g>0 and g<=len(s["rows"])<=2*g),"generation geometry")
def root(s):
    rec=dict(schema="af-pte-016-journal-fixture-v1",parent=None,generation=0,ledger=s)
    validate(rec,pin(rec));return rec
def load(directory,p):
    need(type(p) is str and v.HEX.fullmatch(p),"external pin")
    with v.opened(directory/(p+".json")) as f:
        st=os.fstat(f.fileno());need(stat.S_ISREG(st.st_mode) and 0<st.st_size<=MAX_RECORD,"record size/type")
        raw=f.read(MAX_RECORD+1);need(len(raw)==st.st_size and v.sha(raw)==p,"record bytes")
    record=json.loads(raw,object_pairs_hook=unique);need(v.canonical(record)==raw,"canonical")
    validate(record,p);return record
def transition(old,new):
    validate(old,pin(old));validate(new,pin(new))
    need(new["parent"]==pin(old) and new["generation"]==old["generation"]+1,"lineage")
    a,b=old["ledger"],new["ledger"]
    need(all(a[k]==b[k] for k in a if k!="rows"),"ledger identity")
    n=len(a["rows"]);need(1<=len(b["rows"])-n<=2 and b["rows"][:n]==a["rows"],"append only")
def advance(directory,path,parent,budget):
    old=load(directory,parent);s=old["ledger"]
    after=v.step(path,s,v.sha(v.canonical(s)),budget)
    rec=dict(schema=old["schema"],parent=parent,generation=old["generation"]+1,ledger=after)
    transition(old,rec);return rec
def syncdir(directory):
    fd=os.open(directory,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:os.fsync(fd)
    finally:os.close(fd)
def publish(directory,record,expected_parent,fail=None):
    p=pin(record);validate(record,p)
    if expected_parent is None:need(record["generation"]==0,"root required")
    else:transition(load(directory,expected_parent),record)
    raw=v.canonical(record);need(len(raw)<=MAX_RECORD,"record cap")
    dst=directory/(p+".json")
    fd,tmp=tempfile.mkstemp(prefix=".pending-",dir=directory)
    try:
        with os.fdopen(fd,"wb") as f:
            f.write(raw);f.flush();os.fsync(f.fileno())
        if fail=="before_link":os._exit(71)
        try:os.link(tmp,dst)
        except FileExistsError:need(load(directory,p)==record,"existing conflict")
        if fail=="after_link":os._exit(72)
        syncdir(directory)
        if fail=="after_sync":os._exit(73)
        return p
    finally:
        os.unlink(tmp);syncdir(directory)
def recover(directory,external_pin):
    # No latest-pointer scan: verify the externally selected complete ancestry.
    tip=load(directory,external_pin);child=tip
    for _ in range(tip["generation"]):
        parent=load(directory,child["parent"]);transition(parent,child);child=parent
    need(child["generation"]==0,"root missing")
    return tip
def interrupted(directory,record,parent,phase,code):
    pid=os.fork()
    if pid==0:
        try:publish(directory,record,parent,phase)
        except BaseException:os._exit(99)
        os._exit(98)
    _,status=os.waitpid(pid,0);need(os.WIFEXITED(status) and os.WEXITSTATUS(status)==code,"child failpoint")
def self_test():
    results={};phases=[]
    def test(name,fn):fn();results[name]="PASS"
    def reject(name,fn):
        try:fn()
        except (ValueError,OSError):results[name]="PASS"
        else:raise AssertionError(name+" accepted")
    def clone(r):return json.loads(v.canonical(r))
    with tempfile.TemporaryDirectory(prefix="af-pte-016-journal-",dir="/home/scott") as tmp:
        base=Path(tmp);p=base/"fixture.bin";raw=bytes(range(251))*53;p.write_bytes(raw)
        j=base/"journal";j.mkdir(mode=0o700)
        r0=root(v.start(p,v.sha(raw)));p0=publish(j,r0,None)
        test("genesis_recovery",lambda:need(recover(j,p0)==r0,"root"))
        r1=advance(j,p,p0,1);p1=pin(r1)
        interrupted(j,r1,p0,"before_link",71);phases.append("before_link")
        test("before_link_invisible",lambda:need(not (j/(p1+".json")).exists() and recover(j,p0)==r0,"visibility"))
        reject("unpublished_pin",lambda:recover(j,p1))
        test("retry_after_before_link",lambda:need(publish(j,r1,p0)==p1 and recover(j,p1)==r1,"retry"))
        r2=advance(j,p,p1,2);p2=pin(r2)
        interrupted(j,r2,p1,"after_link",72);phases.append("after_link")
        test("after_link_old_pin_preserved",lambda:need(recover(j,p1)==r1 and recover(j,p2)==r2,"visibility"))
        test("retry_after_link",lambda:need(publish(j,r2,p1)==p2,"retry"))
        r3=advance(j,p,p2,1);p3=pin(r3)
        interrupted(j,r3,p2,"after_sync",73);phases.append("after_sync")
        test("after_sync_recovery",lambda:need(recover(j,p3)==r3 and recover(j,p2)==r2,"recovery"))
        test("retry_after_sync",lambda:need(publish(j,r3,p2)==p3,"retry"))
        test("external_pin_not_newest",lambda:need(recover(j,p0)==r0,"external selection"))
        test("pending_not_authoritative",lambda:need(len(list(j.glob(".pending-*")))==3 and recover(j,p3)==r3,"orphans"))
        result=v.finalize(p,r3["ledger"],v.sha(v.canonical(r3["ledger"])))
        test("recovered_full_digest",lambda:need(result["sha256"]==v.sha(raw) and not result["executionPermission"],"digest"))
        reject("wrong_parent",lambda:publish(j,r3,p1))
        bad=clone(r3);bad["generation"]+=1
        reject("generation_gap",lambda:publish(j,bad,p2))
        bad=clone(r3);bad["ledger"]["rows"][0][2]="0"*64
        reject("rewritten_prefix",lambda:publish(j,bad,p2))
        bad=clone(r3);bad["ledger"]["expected"]="0"*64
        reject("changed_expected",lambda:publish(j,bad,p2))
        reject("missing_pin",lambda:recover(j,"0"*64))
        reject("invalid_pin",lambda:recover(j,"../fixture.bin"))
        reject("completed_advance",lambda:advance(j,p,p3,1))
        r2file=j/(p2+".json");r2raw=r2file.read_bytes();r2file.unlink()
        reject("missing_ancestor",lambda:recover(j,p3))
        r2file.write_bytes(r2raw)
        r2file.write_bytes(r2raw+b" ")
        reject("tampered_ancestor",lambda:recover(j,p3))
        r2file.unlink();r2file.symlink_to(j/(p1+".json"))
        reject("symlink_ancestor",lambda:recover(j,p3))
        r2file.unlink();r2file.write_bytes(r2raw)
        test("restored_exact_ancestry",lambda:need(recover(j,p3)==r3,"restore"))
        p.write_bytes(b"Z"+raw[1:])
        reject("fixture_mutation_after_resume",lambda:v.finalize(p,r3["ledger"],v.sha(v.canonical(r3["ledger"]))))
    return dict(schema="af-pte-016-journal-fixture-receipt-v1",sourceSha256=v.sha(Path(__file__).read_bytes()),dependencySha256=v.sha(Path(v.__file__).read_bytes()),tests=results,passed=len(results),total=len(results),processExits=phases,fixture=result,realModelIdentityVerified=False,executionPermission=False,trainingExecuted=False,productionDispatchAuthorized=False,powerLossQualified=False,cifsJournalQualified=False)
if __name__=="__main__":print(json.dumps(self_test(),sort_keys=True))
