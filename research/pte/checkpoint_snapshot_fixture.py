"""Fixture-only file/mount identity binding. No real checkpoint inputs or admission."""
import json, os, stat, tempfile
from pathlib import Path
import checkpoint_fixture_verifier as v

def need(ok,why):
    if not ok:raise ValueError(why)
def mount_id(fd):
    with open("/proc/self/fdinfo/"+str(fd),encoding="ascii") as f:
        rows=[line.split()[1] for line in f if line.startswith("mnt_id:")]
    need(len(rows)==1 and rows[0].isdigit(),"mount id")
    return int(rows[0])
def observe(f,path):
    st=os.fstat(f.fileno())
    ident=v.identity(st)
    need(v.identity(os.lstat(path))==ident,"path identity")
    # Re-open the named file: its descriptor must resolve to the same mount.
    with v.opened(path) as p:
        need(v.identity(os.fstat(p.fileno()))==ident,"path replacement")
        mid=mount_id(f.fileno())
        need(mount_id(p.fileno())==mid,"mount replacement")
    ns=os.readlink("/proc/self/ns/mnt")
    need(ns.startswith("mnt:[") and ns.endswith("]") and ns[5:-1].isdigit(),"namespace label")
    boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    need(bool(boot),"boot identity")
    return dict(file=ident,mount=mid,namespace=ns,boot=boot)
def create(path,expected):
    need(type(expected) is str and v.HEX.fullmatch(expected),"digest")
    with v.opened(path) as f:
        first=observe(f,path)
        need(observe(f,path)==first,"observation drift")
    return dict(schema="af-pte-016-snapshot-fixture-v1",identity=first,expected=expected)
def verify(path,record,pin):
    need(type(pin) is str and v.HEX.fullmatch(pin) and v.sha(v.canonical(record))==pin,"external pin")
    need(type(record) is dict and set(record)=={"schema","identity","expected"},"schema")
    need(record["schema"]=="af-pte-016-snapshot-fixture-v1" and type(record["expected"]) is str and v.HEX.fullmatch(record["expected"]),"scope")
    with v.opened(path) as f:
        before=observe(f,path)
        need(before==record["identity"],"snapshot identity drift")
        h=__import__("hashlib").sha256()
        remaining=before["file"][2]
        while remaining:
            n=min(v.CHUNK,remaining);raw=f.read(n)
            need(len(raw)==n,"short read");h.update(raw);remaining-=n
            need(observe(f,path)==before,"mid-read drift")
        need(not f.read(1),"extra bytes")
        need(observe(f,path)==before,"final drift")
        need(h.hexdigest()==record["expected"],"full digest")
    return dict(state="fixture_verified",bytes=before["file"][2],sha256=h.hexdigest(),realModelIdentityVerified=False,executionPermission=False)
def self_test():
    results={}
    def test(n,fn):fn();results[n]="PASS"
    def reject(n,fn):
        try:fn()
        except (ValueError,OSError):results[n]="PASS"
        else:raise AssertionError(n+" accepted")
    def seal(r):return v.sha(v.canonical(r))
    def clone(r):return json.loads(v.canonical(r))
    with tempfile.TemporaryDirectory(prefix="af-pte-snapshot-",dir="/home/scott") as d:
        p=Path(d)/"fixture";raw=bytes(range(251))*53;p.write_bytes(raw)
        r=create(p,v.sha(raw));pin=seal(r)
        result=verify(p,r,pin)
        test("full_fixture_digest",lambda:need(result["sha256"]==v.sha(raw),"digest"))
        test("repeat_identity",lambda:need(create(p,v.sha(raw))==r,"repeat"))
        reject("wrong_pin",lambda:verify(p,r,"0"*64))
        for field,value in (("mount",r["identity"]["mount"]+1),("namespace","mnt:[0]"),("boot","wrong"),("file",[0]*5)):
            bad=clone(r);bad["identity"][field]=value
            reject("simulated_"+field+"_drift",lambda:verify(p,bad,seal(bad)))
        bad=clone(r);bad["schema"]="production"
        reject("production_scope",lambda:verify(p,bad,seal(bad)))
        bad=clone(r);bad["expected"]="0"*64
        reject("digest_mismatch",lambda:verify(p,bad,seal(bad)))
        link=Path(d)/"link";link.symlink_to(p)
        reject("symlink",lambda:verify(link,r,pin))
        large=Path(d)/"large";large.write_bytes(b"x"*(v.LIMIT+1))
        reject("size_cap",lambda:create(large,v.sha(raw)))
        replacement=Path(d)/"replacement";replacement.write_bytes(raw)
        with v.opened(p) as f:
            replacement.replace(p)
            reject("open_descriptor_path_replacement",lambda:observe(f,p))
        reject("replacement_snapshot",lambda:verify(p,r,pin))
        r=create(p,v.sha(raw));p.write_bytes(b"Z"+raw[1:])
        reject("same_size_mutation",lambda:verify(p,r,seal(r)))
        p.write_bytes(raw);r=create(p,v.sha(raw));p.write_bytes(raw[:-1])
        reject("truncation",lambda:verify(p,r,seal(r)))
    return dict(schema="af-pte-016-snapshot-fixture-receipt-v1",sourceSha256=v.sha(Path(__file__).read_bytes()),dependencySha256=v.sha(Path(v.__file__).read_bytes()),tests=results,passed=len(results),total=len(results),fixture=result,actualMountReplacementTested=False,immutableSnapshotQualified=False,realModelIdentityVerified=False,executionPermission=False,trainingExecuted=False,productionDispatchAuthorized=False)
if __name__=="__main__":print(json.dumps(self_test(),sort_keys=True))
