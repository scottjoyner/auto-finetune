"""Fixture-only integrated snapshot/journal with local SQLite pin custody."""
import json,os,sqlite3,tempfile
from pathlib import Path
import checkpoint_fixture_verifier as v
import checkpoint_fixture_journal as j
import checkpoint_snapshot_fixture as s

def need(ok,why):
    if not ok:raise ValueError(why)
def digest(x):return v.sha(v.canonical(x))
def snapshot_check(path,snap,sp):
    need(digest(snap)==sp and snap["schema"]=="af-pte-016-snapshot-fixture-v1","snapshot pin")
    with v.opened(path) as f:
        need(s.observe(f,path)==snap["identity"],"snapshot identity")
def bound(directory,path,snap,sp,tip):
    snapshot_check(path,snap,sp)
    rec=j.recover(directory,tip)
    ledger=rec["ledger"]
    need(ledger["identity"]==snap["identity"]["file"] and ledger["expected"]==snap["expected"],"mixed snapshot journal")
    snapshot_check(path,snap,sp)
    return rec
def db(path):
    c=sqlite3.connect(path,timeout=1,isolation_level=None)
    c.execute("PRAGMA synchronous=FULL")
    return c
def initialize(c,sp,tip):
    c.execute("CREATE TABLE custody(id INTEGER PRIMARY KEY CHECK(id=1), snapshot TEXT NOT NULL, tip TEXT NOT NULL, generation INTEGER NOT NULL)")
    c.execute("INSERT INTO custody VALUES(1,?,?,0)",(sp,tip))
def head(c):
    row=c.execute("SELECT snapshot,tip,generation FROM custody WHERE id=1").fetchone()
    need(row is not None,"missing authority head")
    return tuple(row)
def commit(c,directory,path,snap,sp,parent,new,interrupt=False):
    old=bound(directory,path,snap,sp,parent)
    rec=bound(directory,path,snap,sp,new)
    j.transition(old,rec)
    c.execute("BEGIN IMMEDIATE")
    try:
        need(head(c)==(sp,parent,old["generation"]),"stale authority head")
        snapshot_check(path,snap,sp)
        q=c.execute("UPDATE custody SET tip=?,generation=? WHERE id=1 AND snapshot=? AND tip=? AND generation=?",(new,rec["generation"],sp,parent,old["generation"]))
        need(q.rowcount==1,"CAS")
        if interrupt:os._exit(74)
        c.execute("COMMIT")
    except BaseException:
        c.execute("ROLLBACK");raise
def recover(c,directory,path,snap,sp):
    selected=head(c)
    need(selected[0]==sp,"authority snapshot")
    r=bound(directory,path,snap,sp,selected[1])
    need(r["generation"]==selected[2],"authority generation")
    need(head(c)==selected,"authority moved during recovery")
    return r
def self_test():
    results={}
    def test(n,f):f();results[n]="PASS"
    def reject(n,f):
        try:f()
        except (ValueError,OSError,sqlite3.Error):results[n]="PASS"
        else:raise AssertionError(n+" accepted")
    with tempfile.TemporaryDirectory(prefix="af-pte-custody-",dir="/home/scott") as tmp:
        base=Path(tmp);directory=base/"journal";directory.mkdir()
        path=base/"fixture";raw=bytes(range(251))*53;path.write_bytes(raw)
        snap=s.create(path,v.sha(raw));sp=digest(snap)
        root=j.root(v.start(path,v.sha(raw)));p0=j.publish(directory,root,None)
        authority=base/"authority.sqlite";c=db(authority);initialize(c,sp,p0)
        test("bound_genesis",lambda:need(recover(c,directory,path,snap,sp)==root,"root"))
        r1=j.advance(directory,path,p0,1);p1=j.publish(directory,r1,p0)
        test("unacknowledged_candidate_not_selected",lambda:need(recover(c,directory,path,snap,sp)==root,"candidate selected"))
        commit(c,directory,path,snap,sp,p0,p1)
        test("authority_advance",lambda:need(recover(c,directory,path,snap,sp)==r1,"advance"))
        reject("stale_parent",lambda:commit(c,directory,path,snap,sp,p0,p1))
        sibling=j.advance(directory,path,p0,2);ps=j.publish(directory,sibling,p0)
        reject("stale_sibling",lambda:commit(c,directory,path,snap,sp,p0,ps))
        other=base/"other";other.write_bytes(raw)
        osnap=s.create(other,v.sha(raw));osp=digest(osnap)
        reject("same_content_different_snapshot",lambda:bound(directory,other,osnap,osp,p1))
        reject("wrong_authority_snapshot",lambda:recover(c,directory,other,osnap,osp))
        reject("wrong_snapshot_pin",lambda:recover(c,directory,path,snap,"0"*64))
        r2=j.advance(directory,path,p1,2);p2=j.publish(directory,r2,p1)
        c.close()
        pid=os.fork()
        if pid==0:
            try:commit(db(authority),directory,path,snap,sp,p1,p2,True)
            except BaseException:os._exit(99)
            os._exit(98)
        _,status=os.waitpid(pid,0)
        need(os.WIFEXITED(status) and os.WEXITSTATUS(status)==74,"interrupt")
        c=db(authority)
        test("interrupted_authority_rollback",lambda:need(recover(c,directory,path,snap,sp)==r1,"rollback"))
        commit(c,directory,path,snap,sp,p1,p2)
        c.close();c=db(authority)
        test("reopen_committed_authority",lambda:need(recover(c,directory,path,snap,sp)==r2,"reopen"))
        r3=j.advance(directory,path,p2,1);p3=j.publish(directory,r3,p2)
        commit(c,directory,path,snap,sp,p2,p3)
        tip=recover(c,directory,path,snap,sp)
        receipt=v.finalize(path,tip["ledger"],digest(tip["ledger"]))
        test("integrated_ordered_digest",lambda:need(receipt["sha256"]==v.sha(raw),"digest"))
        test("snapshot_ordered_digest",lambda:need(s.verify(path,snap,sp)["sha256"]==receipt["sha256"],"parity"))
        reject("generation_skip",lambda:commit(c,directory,path,snap,sp,p1,p3))
        path.write_bytes(b"Z"+raw[1:])
        reject("mutation_after_commit",lambda:recover(c,directory,path,snap,sp))
        c.close()
    return dict(schema="af-pte-integrated-custody-fixture-v1",sourceSha256=v.sha(Path(__file__).read_bytes()),dependencies={Path(m.__file__).name:v.sha(Path(m.__file__).read_bytes()) for m in (v,j,s)},tests=results,passed=len(results),total=len(results),fixture=receipt,interruptedTransactionExit=74,realModelIdentityVerified=False,executionPermission=False,trainingExecuted=False,productionDispatchAuthorized=False,independentCustodyQualified=False,powerLossQualified=False)
if __name__=="__main__":print(json.dumps(self_test(),sort_keys=True))
