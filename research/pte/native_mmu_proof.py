"""AF-PTE-002: isolated Linux MMU proof, no model or production files.

Uses sealed anonymous backing (64 KiB), read-only owned mappings, no network.
Single-threaded remap only: a real serving adapter requires a quiescence lease.
"""
import ctypes as C
import fcntl
import hashlib
import json
import os
import random
import statistics
import struct
import time

PAGE = 4096
N = 16
SIZE = N * PAGE
PROT_READ = 1
MAP_SHARED = 1
MAP_FIXED = 0x10
libc = C.CDLL(None, use_errno=True)
libc.mmap.argtypes = [C.c_void_p, C.c_size_t, C.c_int, C.c_int, C.c_int, C.c_long]
libc.mmap.restype = C.c_void_p
libc.munmap.argtypes = [C.c_void_p, C.c_size_t]
libc.munmap.restype = C.c_int
FAILED = C.c_void_p(-1).value


def mapping(fd, size, offset=0, addr=None):
    p = libc.mmap(addr, size, PROT_READ, MAP_SHARED | (MAP_FIXED if addr is not None else 0), fd, offset)
    if p is None or p == FAILED:
        raise OSError(C.get_errno(), 'mmap failed')
    if addr is not None and p != addr:
        raise RuntimeError('unexpected address')
    return p


def permutation(pairs):
    if type(pairs) is not tuple or len(pairs) > N // 2:
        raise ValueError('swap count')
    order = list(range(N))
    seen = set()
    for pair in pairs:
        if type(pair) is not tuple or len(pair) != 2:
            raise ValueError('pair')
        a, b = pair
        if any(type(v) is not int or not 0 <= v < N for v in pair) or a == b or a in seen or b in seen:
            raise ValueError('invalid swap')
        seen.update(pair)
        order[a], order[b] = b, a
    return order


class View:
    def __init__(self, fd):
        self.fd = fd
        self.addr = mapping(fd, SIZE)
        self.order = list(range(N))

    def close(self):
        if self.addr is not None:
            if libc.munmap(self.addr, SIZE) != 0:
                raise OSError(C.get_errno(), 'munmap failed')
            self.addr = None

    def apply(self, pairs):
        target = permutation(pairs)  # validate before any remap
        if self.addr is None:
            raise RuntimeError('closed view')
        try:
            for dst, src in enumerate(target):
                if self.order[dst] != src:
                    mapping(self.fd, PAGE, src * PAGE, self.addr + dst * PAGE)
            self.order = target
        except BaseException:
            self.close()  # never expose a partially switched view
            raise

    def read(self):
        if self.addr is None:
            raise RuntimeError('closed view')
        return C.string_at(self.addr, SIZE)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def gemv(raw, x):
    # Scalar BF16 reference, exact small-integer operands; 16 rows x 2048.
    vals = [struct.unpack('<f', struct.pack('<I', v << 16))[0]
            for (v,) in struct.iter_unpack('<H', raw)]
    width = PAGE // 2
    return tuple(sum(vals[r*width+j]*x[j] for j in range(width)) for r in range(N))


def run():
    if os.sysconf('SC_PAGE_SIZE') != PAGE:
        raise RuntimeError('unsupported page size')
    rng = random.Random(137)
    # Encode exact small integers as BF16.
    raw = b''.join(struct.pack('<H', struct.unpack('<I',struct.pack('<f',float(rng.randint(-8,8))))[0] >> 16)
                   for _ in range(SIZE//2))
    x = [rng.randint(-3,3) for _ in range(PAGE//2)]
    fd = os.memfd_create('af-pte-synthetic', os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    views = []
    try:
        if os.write(fd, raw) != SIZE:
            raise RuntimeError('short write')
        seals = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, seals)
        assert fcntl.fcntl(fd, fcntl.F_GET_SEALS) & seals == seals
        try:
            os.pwrite(fd,b'x',0)
        except PermissionError:
            pass
        else:
            raise AssertionError('backing writable')
        before = digest(os.pread(fd,SIZE,0))
        for _ in range(3):
            views.append(View(fd))
        base,a,b = views
        a_pairs = ((0,5),(3,9),(8,15))
        b_pairs = ((1,6),(2,10),(7,14),(4,12))
        def reference(pairs):
            return b''.join(raw[i*PAGE:(i+1)*PAGE] for i in permutation(pairs))
        refs = {p: reference(p) for p in ((),a_pairs,b_pairs)}
        dots = {p: gemv(v,x) for p,v in refs.items()}
        b.apply(b_pairs)
        assert b.read() == refs[b_pairs]
        assert dots[()] != dots[a_pairs] and dots[a_pairs] != dots[b_pairs]
        negatives = ([(0,1)], ((0,0),), ((-1,2),), ((0,N),), ((True,2),),
                     ((0,1),(1,2)), ((0,1,2),), tuple((0,1) for _ in range(9)))
        for p in negatives:
            previous = a.read()
            try:
                a.apply(p)
            except ValueError:
                assert a.read() == previous
            else:
                raise AssertionError('invalid swap accepted')
        timings = []
        checks = 0
        for _ in range(12):
            for p in (a_pairs,b_pairs,()):
                t = time.perf_counter_ns()
                a.apply(p)
                timings.append((time.perf_counter_ns()-t)/1000)
                assert a.read() == refs[p]
                assert gemv(a.read(),x) == dots[p]
                assert base.read() == raw and b.read() == refs[b_pairs]
                checks += 1
        after = digest(os.pread(fd,SIZE,0))
        assert before == after == digest(raw)
        assert a.read() == base.read() == raw
        return dict(schema='af-pte-native-proof-v1',backingBytes=SIZE,
                    pages=N,simultaneousViews=3,switches=checks,
                    byteParity=checks,gemvParity=checks,independentViewParity=checks,
                    malformedRejected=len(negatives),sealedBacking=True,
                    baseRestored=True,backingSha256=before,backingUnchanged=True,
                    switchMedianUs=statistics.median(timings),
                    switchP95Us=sorted(timings)[int(.95*len(timings)+.999999)-1],
                    trainingExecuted=False,productionDispatchAuthorized=False,
                    scope='synthetic single-process scalar BF16 proof')
    finally:
        for v in reversed(views):
            v.close()
        os.close(fd)


if __name__ == '__main__':
    print(json.dumps(run(),sort_keys=True))
