"""AF-PTE-008: bounded immutable backing and concurrent reader experiment.
All source bytes are synthetic. A staged view is published under a local lock;
this is not a distributed lease, a model loader or a serving integration.
"""
import fcntl, hashlib, json, os, random, re, threading, time
from native_mmu_proof import View, permutation, mapping, PAGE, N, SIZE

SEALS=fcntl.F_SEAL_WRITE|fcntl.F_SEAL_GROW|fcntl.F_SEAL_SHRINK|fcntl.F_SEAL_SEAL
MAX_SOURCE=SIZE+8192

def sha(b): return hashlib.sha256(b).hexdigest()
def encode(x): return json.dumps(x,sort_keys=True,separators=(',',':')).encode()
def sealed(name,raw):
    fd=os.memfd_create(name,os.MFD_CLOEXEC|os.MFD_ALLOW_SEALING)
    try:
        if os.write(fd,raw)!=len(raw): raise ValueError('short write')
        fcntl.fcntl(fd,fcntl.F_ADD_SEALS,SEALS)
        return fd
    except BaseException:
        os.close(fd);raise

def extract(src,m,pin):
    if sha(encode(m))!=pin: raise ValueError('manifest pin')
    if set(m)!={'schema','sourceBytes','sourceSha256','offset','bytes','sliceSha256'} or m['schema']!='af-aligned-fixture-v1':
        raise ValueError('schema')
    if any(type(m[k]) is not int for k in ('offset','bytes','sourceBytes')):
        raise ValueError('integer')
    size=os.fstat(src).st_size
    if not 0<size<=MAX_SOURCE or size!=m['sourceBytes'] or m['bytes']!=SIZE or not 0<=m['offset']<=size-SIZE:
        raise ValueError('bounds')
    if fcntl.fcntl(src,fcntl.F_GET_SEALS)&SEALS!=SEALS: raise ValueError('mutable source')
    h=hashlib.sha256()
    for a in range(0,size,PAGE):
        b=os.pread(src,min(PAGE,size-a),a)
        if len(b)!=min(PAGE,size-a): raise ValueError('short source')
        h.update(b)
    if h.hexdigest()!=m['sourceSha256']: raise ValueError('source identity')
    raw=os.pread(src,SIZE,m['offset'])
    if len(raw)!=SIZE or sha(raw)!=m['sliceSha256']: raise ValueError('slice identity')
    return sealed('af008-aligned',raw)

class Manager:
    def __init__(self,fd):
        self.fd=fd;self.lock=threading.Lock();self.view=View(fd);self.generation=0
    def read(self):
        with self.lock: return self.generation,sha(self.view.read())
    def switch(self,pairs,fail=False):
        permutation(pairs)
        if not self.lock.acquire(blocking=False): return 'HOLD'
        stage=None
        try:
            stage=View(self.fd)
            if fail:
                mapping(self.fd,PAGE,PAGE,stage.addr)
                raise RuntimeError('injected partial staging')
            stage.apply(pairs)
            old=self.view;self.view=stage;stage=None;self.generation+=1
            old.close()
            return 'PASS'
        finally:
            if stage is not None: stage.close()
            self.lock.release()
    def close(self):
        with self.lock: self.view.close()

def memory():
    # Aggregate only VMAs mapping this backing in this process.
    totals={'Rss':0,'Pss':0,'Private_Dirty':0,'Shared_Dirty':0};active=False;count=0
    with open('/proc/self/smaps') as f:
        for line in f:
            if re.match(r'^[0-9a-f]+-[0-9a-f]+ ',line):
                active='/memfd:af008-aligned ' in line
                count+=int(active)
            elif active:
                k=line.split(':',1)[0]
                if k in totals: totals[k]+=int(line.split()[1])
    return dict(totals,vmas=count)

def run():
    rng=random.Random(8008)
    raw=rng.randbytes(SIZE)
    source=b'x'*584+raw+b'z'*197
    m=dict(schema='af-aligned-fixture-v1',sourceBytes=len(source),sourceSha256=sha(source),offset=584,bytes=SIZE,sliceSha256=sha(raw))
    pin=sha(encode(m));src=sealed('af008-source',source)
    fd=None;manager=None;views=[];threads=[];errors=[];stop=threading.Event()
    try:
        negatives=0
        for changed,trust in [(dict(m,offset=585),pin),(dict(m,offset=585),None),
                              (dict(m,sourceBytes=len(source)+1),None),(dict(m,sourceSha256='0'*64),None),
                              (dict(m,sliceSha256='0'*64),None),(dict(m,bytes=SIZE-1),None),
                              (dict(m,offset=True),None)]:
            try: bad=extract(src,changed,trust or sha(encode(changed)))
            except ValueError: negatives+=1
            else: os.close(bad);raise AssertionError('invalid manifest')
        trunc=sealed('af008-truncated',source[:-1])
        try:
            try: bad=extract(trunc,m,pin)
            except ValueError: negatives+=1
            else: os.close(bad);raise AssertionError('truncated source accepted')
        finally: os.close(trunc)
        fd=extract(src,m,pin)
        for op in (lambda:os.pwrite(fd,b'!',0),lambda:os.ftruncate(fd,SIZE-1)):
            try: op()
            except PermissionError: negatives+=1
            else: raise AssertionError('sealed backing writable')
        patterns=((),((0,7),(2,11)),((1,9),(3,13)))
        expected=[sha(b''.join(raw[i*PAGE:(i+1)*PAGE] for i in permutation(p))) for p in patterns]
        assert len(set(expected))==3
        manager=Manager(fd)
        for p in patterns:
            v=View(fd);views.append(v);v.apply(p);assert sha(v.read())==expected[patterns.index(p)]
        manager.read()
        mem=memory()
        assert mem['vmas']>=4 and mem['Rss']>=4*SIZE//1024
        # Establish deterministic busy reader HOLD and test partial staging rollback.
        entered=threading.Event();release=threading.Event()
        def busy():
            with manager.lock:
                entered.set()
                if not release.wait(2): errors.append('busy timeout')
        t=threading.Thread(target=busy);threads.append(t);t.start()
        assert entered.wait(2)
        try: assert manager.switch(patterns[1])=='HOLD'
        finally: release.set();t.join(2)
        initial=manager.read()
        try: manager.switch(patterns[1],fail=True)
        except RuntimeError: pass
        else: raise AssertionError('missing injected fault')
        assert manager.read()==initial
        reads=[0]*3
        ready=threading.Barrier(4,timeout=2)
        def reader(i):
            try:
                ready.wait()
                while not stop.is_set():
                    gen,d=manager.read()
                    if d!=expected[gen%3]: raise AssertionError('torn read')
                    reads[i]+=1
                    time.sleep(.0001)
            except BaseException as e: errors.append(repr(e))
        for i in range(3):
            t=threading.Thread(target=reader,args=(i,));threads.append(t);t.start()
        ready.wait()
        successes=holds=0
        for gen in range(1,61):
            for _ in range(1000):
                outcome=manager.switch(patterns[gen%3])
                if outcome=='PASS': successes+=1;break
                holds+=1;time.sleep(.0001)
            else: raise AssertionError('switch starved')
            time.sleep(.0003)
        stop.set()
        for t in threads: t.join(2)
        assert not errors and all(x>0 for x in reads) and not any(t.is_alive() for t in threads)
        assert manager.read()==(60,expected[0])
        assert os.pread(fd,SIZE,0)==raw and os.pread(src,len(source),0)==source
        return dict(schema='af-pte-008-v1',scope='synthetic sealed source; same-process readers and PSS',
            sourceBytes=len(source),alignedBytes=SIZE,sourceOffset=584,manifestSha256=pin,
            sourceSha256=sha(source),backingSha256=sha(raw),negativeControls=negatives,
            busyHoldVerified=True,injectedPartialStagingRollback=True,successfulSwitches=successes,
            contentionHolds=holds,readerChecks=reads,tornReads=0,baseRestored=True,
            sourceUnchanged=True,backingUnchanged=True,backingMappingMemoryKiB=mem,
            simultaneousMappedViews=4,distributedLeaseVerified=False,
            trainingExecuted=False,productionDispatchAuthorized=False)
    finally:
        stop.set()
        for t in threads: t.join(2)
        if manager is not None: manager.close()
        for v in reversed(views): v.close()
        if fd is not None: os.close(fd)
        os.close(src)

if __name__=='__main__': print(json.dumps(run(),sort_keys=True))
