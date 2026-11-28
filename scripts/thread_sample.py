#!/usr/bin/env python3
"""Reads an XCL_THREAD_SAMPLE file (crates/xcl/src/thread_sample.rs): where each thread's CPU
time goes, offline.

  python -I scripts/thread_sample.py <file> [--log <xcl.log>] [--top 30] [--threads 8]
                       [--exe-dir DIR]   (where xcl.exe + xcl.pdb are, if not at the recorded path)

Per thread group (the name, else the start address): CPU (cycle time, exact) as % of one core,
the samples split in user code / a system call that works / a wait, the share of each module,
and for the busiest groups (and always the submit thread: the one whose stacks hold
q_execute_command_lists) the top functions inclusive and self, and the ntdll Nt* leaves.
Names: xcl.exe through its PDB (dbghelp, ctypes), ntdll / kernelbase / win32u / d3d12 / nvidia /
any DLL through the export table of the file at the recorded path (an address far from any
export: module+4 KiB page), the title's images as title.exe / title-dll<k> + 4 KiB page (no
names). --log: presents in the sampled window from the 'activity (2 s)' lines of a run with
XCL_ACTIVITY=1, to give ms per frame. Never prints a title image's name or path.
  python -I scripts/thread_sample.py --selftest   writes a synthetic file from real modules and checks the result
"""
import bisect
import ctypes
import os
import re
import struct
import sys
from collections import Counter, defaultdict

MAGIC = b'XCLTSMP1'
STOPPED, UNCHANGED, FAILED = 0, 1, 2
# the walk's last frame when the next one's unwind data reaches past the stack copy (thread_sample.rs)
TRUNCATED = 1
WAITS = re.compile(r'^(Nt|Zw)(WaitFor|Wait|DelayExecution|RemoveIoCompletion|SignalAndWait|ReplyWaitReceivePort|AlertThreadByThreadIdEx?$)|^NtUserMsgWaitForMultipleObjectsEx$|^NtUserGetMessage$|^NtUserWaitMessage$|^NtWaitForWorkViaWorkerFactory$|^NtWaitForAlertByThreadId$')
# ntdll's heap and lock functions: code that runs (an allocation, a spin before a lock's wait), never a
# wait even with 'Wait' in the name (the wait itself is the Nt* leaf under them). Counted as user, and
# shown apart as heap/lock. Internal names (Rtlp*) only show with ntdll symbols; the exported ones
# resolve from the export table.
HEAPLOCK = re.compile(r'^Rtlp?(AllocateHeap|FreeHeap|ReAllocateHeap|SizeHeap|LockHeap|UnlockHeap|WalkHeap|CompactHeap|'
                      r'AllocateHeapInternal|FreeHeapInternal|LowFragHeap\w*|Lfh\w*|Hp\w*|'
                      r'EnterCriticalSection|LeaveCriticalSection|TryEnterCriticalSection|WaitOnCriticalSection|'
                      r'EnterCriticalSectionContended|UnWaitCriticalSection|'
                      r'AcquireSRWLock\w*|ReleaseSRWLock\w*|TryAcquireSRWLock\w*|'
                      r'SleepConditionVariable\w*|WakeConditionVariable|WakeAllConditionVariable|WaitOnAddress|WakeAddress\w*|'
                      r'RunOnceExecuteOnce|RunOnceBeginInitialize)$')


# ---------------------------------------------------------------- the file
def read(path):
    b = open(path, 'rb').read()
    p = 0

    def take(fmt):
        nonlocal p
        n = struct.calcsize(fmt)
        if p + n > len(b):
            raise EOFError
        v = struct.unpack_from(fmt, b, p)
        p += n
        return v

    def name():
        (n,) = take('<H')
        nonlocal p
        if p + n > len(b):
            raise EOFError
        s = b[p:p + n].decode('utf-8', 'replace')
        p += n
        return s

    if b[:8] != MAGIC:
        raise SystemExit('%s: not an XCL_THREAD_SAMPLE file' % path)
    p = 8
    ver, period, frm, count, pid, up, tsc, qpc, qpf = take('<IIdIIdQqq')
    f = dict(version=ver, period_ms=period, from_s=frm, count=count, uptime=up, tsc=tsc, qpc=qpc, qpf=qpf,
             modules={}, threads={}, samples=[], end=None, truncated=False)
    try:
        while p < len(b):
            tag = b[p:p + 1]
            p += 1
            if tag == b'M':
                base, size, kind = take('<QQB')
                f['modules'][base] = (size, kind, name())
            elif tag == b'T':
                tid, start = take('<IQ')
                f['threads'][tid] = (start, name())
            elif tag == b'S':
                i, up, t, n = take('<IdQH')
                es = []
                for _ in range(n):
                    tid, st, nf, cy = take('<IBBQ')
                    fr = take('<%dQ' % nf) if nf else ()
                    es.append((tid, st, cy, fr))
                f['samples'].append((i, up, t, es))
            elif tag == b'E':
                v = take('<II8Qqd')
                f['end'] = dict(samples=v[0], threads=v[1], stops=v[2], unchanged=v[3], failed=v[4], sampler_tsc=v[5],
                                longest_stop_tsc=v[6], stops_tsc=v[7], late=v[8], tsc=v[9], qpc=v[10], uptime=v[11])
            else:
                raise ValueError('bad record tag %r at %d' % (tag, p - 1))
    except EOFError:
        f['truncated'] = True
    return f


# ---------------------------------------------------------------- symbols
def pe_exports(path):
    """(sorted rvas, names) of the named exports of a PE file (forwarders left out)."""
    try:
        d = open(path, 'rb').read()
    except OSError:
        return [], []
    try:
        pe = struct.unpack_from('<I', d, 0x3C)[0]
        if d[pe:pe + 4] != b'PE\0\0':
            return [], []
        nsec, = struct.unpack_from('<H', d, pe + 6)
        optsz, = struct.unpack_from('<H', d, pe + 20)
        opt = pe + 24
        magic, = struct.unpack_from('<H', d, opt)
        dd = opt + (112 if magic == 0x20b else 96)
        erva, esize = struct.unpack_from('<II', d, dd)
        secs = []
        for k in range(nsec):
            s = opt + optsz + 40 * k
            vsize, va, rsize, raw = struct.unpack_from('<IIII', d, s + 8)
            secs.append((va, max(vsize, rsize), raw))

        def off(rva):
            for va, sz, raw in secs:
                if va <= rva < va + sz:
                    return raw + rva - va
            raise ValueError
        e = off(erva)
        nfun, nname, afun, aname, aord = struct.unpack_from('<IIIII', d, e + 20)
        funs = struct.unpack_from('<%dI' % nfun, d, off(afun))
        names = struct.unpack_from('<%dI' % nname, d, off(aname))
        ords = struct.unpack_from('<%dH' % nname, d, off(aord))
        best = {}
        for nr, o in zip(names, ords):
            rva = funs[o]
            if erva <= rva < erva + esize:
                continue
            s = off(nr)
            nm = d[s:d.index(b'\0', s)].decode('ascii', 'replace')
            old = best.get(rva)
            # Nt over Zw, the shorter otherwise
            if old is None or (old.startswith('Zw') and nm.startswith('Nt')) or (not (nm.startswith('Zw') and old.startswith('Nt')) and len(nm) < len(old)):
                best[rva] = nm
        rv = sorted(best)
        return rv, [best[r] for r in rv]
    except (struct.error, ValueError):
        return [], []


class Dbghelp:
    """xcl.exe's functions from its PDB through dbghelp (ctypes)."""
    made = 0

    def __init__(self, exe, base, size):
        self.ok = False
        self.cache = {}
        try:
            self.d = ctypes.WinDLL('dbghelp')
        except OSError:
            return
        Dbghelp.made += 1
        self.h = ctypes.c_void_p(0x5A5A0000 + 0x100 * Dbghelp.made + os.getpid() % 0x100)
        d = self.d
        d.SymSetOptions.argtypes = [ctypes.c_uint32]
        d.SymInitializeW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
        d.SymLoadModuleExW.restype = ctypes.c_uint64
        d.SymLoadModuleExW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32]
        d.SymFromAddrW.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p]
        d.SymFromNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_void_p]
        d.SymSetOptions(0x2 | 0x4 | 0x40000)  # UNDNAME | DEFERRED_LOADS | FAIL_CRITICAL_ERRORS
        dirs = os.path.dirname(exe)
        if not d.SymInitializeW(self.h, dirs + ';' + os.path.join(dirs, 'deps'), 0):
            return
        self.base = d.SymLoadModuleExW(self.h, None, exe, None, base, size, None, 0)
        self.ok = self.base != 0
        self.buf = ctypes.create_string_buffer(88 + 2 * 1024)

    def _info(self):
        ctypes.memset(self.buf, 0, len(self.buf))
        struct.pack_into('<I', self.buf, 0, 88)        # SizeOfStruct
        struct.pack_into('<I', self.buf, 80, 1000)     # MaxNameLen
        return self.buf

    def name(self, a):
        if a in self.cache:
            return self.cache[a]
        r = None
        if self.ok:
            disp = ctypes.c_uint64(0)
            b = self._info()
            if self.d.SymFromAddrW(self.h, a, ctypes.byref(disp), b):
                n, = struct.unpack_from('<I', b, 76)
                r = bytes(b[84:84 + 2 * n]).decode('utf-16-le', 'replace')
        self.cache[a] = r
        return r

    def address(self, nm):
        b = self._info()
        if self.ok and self.d.SymFromNameW(self.h, nm, b):
            return struct.unpack_from('<Q', b, 56)[0]  # Address
        return None


def short(fn):
    """A Rust path without its generic arguments, the hash and the crate prefix."""
    fn = re.sub(r'::h[0-9a-f]{16}$', '', fn)
    out, depth = [], 0
    for ch in fn:
        if ch == '<':
            depth += 1
            if depth == 1:
                out.append('<..>')
            continue
        if ch == '>':
            depth = max(0, depth - 1)
            continue
        if depth == 0:
            out.append(ch)
    s = ''.join(out)
    return s[5:] if s.startswith('xcl::') else s


class Symbols:
    def __init__(self, f, exe_dir=None):
        self.mods = []          # (base, end, label, kind, path)
        title_dlls = 0
        # run_main (loader.rs) points PEB.ImageBaseAddress at the title, so the sampler's
        # GetModuleHandleW(NULL) test marks xcl.exe kind 0: take it back by its file name
        own_by_name = not any(k == 1 for (_, k, _) in f['modules'].values())
        for base in sorted(f['modules']):
            size, kind, path = f['modules'][base]
            if own_by_name and kind == 0 and path.replace('/', '\\').split('\\')[-1].lower() == 'xcl.exe':
                kind = 1
            bn = os.path.basename(path.replace('/', '\\').split('\\')[-1]) or path
            if kind == 2:
                if bn.lower().endswith('.exe'):
                    label = 'title.exe'
                else:
                    title_dlls += 1
                    label = 'title-dll%d' % title_dlls
            elif kind == 1:
                label = 'xcl.exe'
            else:
                label = bn
            self.mods.append((base, base + size, label, kind, path))
        self.bases = [m[0] for m in self.mods]
        self.exports = {}
        self.pdb = None
        own = [m for m in self.mods if m[3] == 1]
        if own:
            base, end, _, _, path = own[0]
            exe = path
            if exe_dir:
                exe = os.path.join(exe_dir, os.path.basename(path.replace('/', '\\').split('\\')[-1]))
            self.pdb = Dbghelp(exe, base, end - base)
        self.cache = {}

    def module(self, a):
        i = bisect.bisect_right(self.bases, a) - 1
        if i >= 0 and a < self.mods[i][1]:
            return self.mods[i]
        return None

    def sym(self, a):
        """(module label, category, function key, exact name or None)"""
        if a in self.cache:
            return self.cache[a]
        m = self.module(a)
        if a == TRUNCATED:
            r = ('?', 'other', '[callers past the stack copy]', None)
        elif m is None:
            r = ('?', 'other', 'unknown 0x%x' % (a & ~0xFFF), None)
        else:
            base, end, label, kind, path = m
            rva = a - base
            cat = category(label, kind)
            if kind == 2:
                r = (label, cat, '%s+0x%x' % (label, rva & ~0xFFF), None)
            elif kind == 1:
                n = self.pdb.name(a) if self.pdb else None
                r = (label, cat, 'xcl!' + short(n) if n else 'xcl.exe+0x%x' % (rva & ~0xFFF), n)
            else:
                if path not in self.exports:
                    self.exports[path] = pe_exports(path)
                rv, names = self.exports[path]
                j = bisect.bisect_right(rv, rva) - 1
                if j >= 0 and rva - rv[j] < 0x800:
                    r = (label, cat, '%s!%s' % (label.rsplit('.', 1)[0], names[j]), names[j])
                else:
                    r = (label, cat, '%s+0x%x' % (label, rva & ~0xFFF), None)
        self.cache[a] = r
        return r


def category(label, kind):
    l = label.lower()
    if kind == 1:
        return 'xcl.exe'
    if kind == 2:
        return 'title'
    if l == 'ntdll.dll':
        return 'ntdll'
    if l == 'win32u.dll':
        return 'win32u'
    if l in ('kernelbase.dll', 'kernel32.dll'):
        return 'kernel32/base'
    if l.startswith('d3d12'):
        return 'd3d12'
    if l.startswith('nv'):
        return 'nvidia'
    if l.startswith('dxgi') or l.startswith('dxcore'):
        return 'dxgi'
    if l.startswith('ucrtbase') or l.startswith('vcruntime') or l.startswith('msvcp'):
        return 'crt'
    return 'other'


# ---------------------------------------------------------------- the profile
def profile(f, syms):
    """per tid: dict(ms, cycles, cls Counter, mods Counter, incl Counter, self Counter, nt Counter, n)"""
    last = {}
    per = defaultdict(lambda: dict(ms=0.0, cycles=0, cls=Counter(), flag=Counter(), mods=Counter(), incl=Counter(), self=Counter(), nt=Counter(), n=0, submit=0.0))
    prev_up = None
    for i, up, t, es in f['samples']:
        dt = (up - prev_up) * 1000.0 if prev_up is not None else f['period_ms']
        if dt <= 0 or dt > 50 * f['period_ms']:
            dt = f['period_ms']
        prev_up = up
        for tid, st, cy, fr in es:
            d = per[tid]
            d['cycles'] += cy
            d['n'] += 1
            d['ms'] += dt
            if st == STOPPED:
                last[tid] = fr
            elif st == FAILED:
                d['cls']['failed'] += dt
                continue
            fr = last.get(tid)
            if not fr:
                d['cls']['failed'] += dt
                continue
            ss = [syms.sym(a) for a in fr]
            leaf = ss[0]
            nt = leaf[1] in ('ntdll', 'win32u') and leaf[3]
            if nt and HEAPLOCK.match(leaf[3]):
                cls = 'user'
                d['flag']['heaplock'] += dt
            elif nt and WAITS.match(leaf[3]):
                cls = 'wait'
            elif leaf[1] in ('ntdll', 'win32u') and leaf[3] and (leaf[3].startswith('Nt') or leaf[3].startswith('Zw')):
                cls = 'syscall'
            else:
                cls = 'user'
            d['cls'][cls] += dt
            # a stack carried (not stopped again) whose leaf is not a wait: the sampler took it as one only
            # because its RIP was in ntdll / win32u (thread_sample.rs' leaf-module rule), so short bursts
            # of that thread between two samples are charged to this old stack
            if st == UNCHANGED and cls != 'wait':
                d['flag']['stale'] += dt
            d['mods'][leaf[1]] += dt
            d['self'][leaf[2]] += dt
            if leaf[1] in ('ntdll', 'win32u') and leaf[3]:
                d['nt'][leaf[3]] += dt
            seen = set()
            for s in ss:
                if s[2] not in seen:
                    seen.add(s[2])
                    d['incl'][s[2]] += dt
            if any(s[3] and 'q_execute_command_lists' in s[3] for s in ss):
                d['submit'] += dt
    return per


def main(argv):
    if '--selftest' in argv:
        return selftest()
    args = {'--top': '30', '--threads': '8'}
    pos = []
    it = iter(argv)
    for a in it:
        if a in ('--log', '--top', '--threads', '--exe-dir'):
            args[a] = next(it)
        else:
            pos.append(a)
    if not pos:
        print(__doc__)
        return 2
    f = read(pos[0])
    syms = Symbols(f, args.get('--exe-dir'))
    top, nthreads = int(args['--top']), int(args['--threads'])
    ss = f['samples']
    if not ss:
        print('no samples')
        return 1
    e = f['end']
    t_end_qpc = e['qpc'] if e else None
    wall = ss[-1][1] - ss[0][1]
    tsc_hz = None
    if e and e['qpc'] > f['qpc'] and f['qpf']:
        tsc_hz = (e['tsc'] - f['tsc']) / ((e['qpc'] - f['qpc']) / f['qpf'])
    print('== thread sample: %d samples from %.1f to %.1f s (%.1f s, mean period %.2f ms, asked %d ms)%s' % (
        len(ss), ss[0][1], ss[-1][1], wall, 1000 * wall / max(1, len(ss) - 1), f['period_ms'], ' TRUNCATED (no end record)' if f['truncated'] or not e else ''))
    if tsc_hz is None:
        # no end record (a capture still being written, or a run that ended before it): the TSC
        # rate from the first and last sample's TSC over their log uptime, approximate
        pts = [(up, t) for _, up, t, _ in ss]
        if len(pts) >= 2 and pts[-1][0] > pts[0][0] and pts[-1][1] > pts[0][1]:
            tsc_hz = (pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0])
            print('   no end record: TSC %.3f GHz estimated from the first and last sample (TSC over log uptime): CPU shares approximate' % (tsc_hz / 1e9))
        else:
            print('   no end record and fewer than two timed samples: CPU shares unavailable, cycles shown instead')
    if e and tsc_hz:
        us = lambda t: t * 1e6 / tsc_hz
        print('   %d threads seen; %d stops (mean %.1f us, longest %.0f us), %d unchanged (not stopped), %d failed, %d late; sampler %.0f us a sample = %.1f %% of a core' % (
            e['threads'], e['stops'], us(e['stops_tsc']) / max(1, e['stops']), us(e['longest_stop_tsc']), e['unchanged'], e['failed'], e['late'],
            us(e['sampler_tsc']) / max(1, e['samples']), 100 * us(e['sampler_tsc']) / 1e6 / max(1e-9, wall)))
        print('   TSC %.3f GHz (cycle times converted with it)' % (tsc_hz / 1e9))
    print('   xcl.exe symbols: %s' % ('PDB loaded' if syms.pdb and syms.pdb.ok else 'NOT loaded (xcl.exe+page only)'))
    frames = None
    if '--log' in args:
        frames = presents_between(args['--log'], ss[0][1], ss[-1][1])
        if frames:
            print('   presents in the window (activity lines, interpolated): %.1f -> %.1f ms a frame' % (frames, 1000 * wall / frames))
        else:
            print('   presents in the window: unknown (no activity lines around it; run with XCL_ACTIVITY=1)')
    per = profile(f, syms)
    # groups
    groups = defaultdict(list)
    for tid in per:
        start, nm = f['threads'].get(tid, (0, ''))
        key = nm if nm else 'start ' + (syms.sym(start)[2] if start else '?')
        groups[key].append(tid)
    rows = []
    for key, tids in groups.items():
        g = dict(ms=0.0, cycles=0, cls=Counter(), flag=Counter(), mods=Counter(), incl=Counter(), self=Counter(), nt=Counter(), submit=0.0)
        for t in tids:
            for k in ('ms', 'cycles', 'submit'):
                g[k] += per[t][k]
            for k in ('cls', 'flag', 'mods', 'incl', 'self', 'nt'):
                g[k].update(per[t][k])
        rows.append((key, tids, g))
    cpu = lambda g: g['cycles'] / tsc_hz if tsc_hz else 0.0
    rows.sort(key=lambda r: -cpu(r[2]))
    total_cpu = sum(cpu(r[2]) for r in rows)
    print('\n== threads by CPU (cycle time over the %.1f s; %% of one core, all threads of the group; samples: user / syscall / wait / failed, then heap/lock (in user) and stale (carried from a leaf that is not a wait); leaf module shares of all samples)' % wall)
    share = lambda g: '%6.1f %%' % (100 * cpu(g) / max(1e-9, wall)) if tsc_hz else '%5.2f Gcy' % (g['cycles'] / 1e9)
    print('   all threads: %s' % ('%.1f cores busy on average' % (total_cpu / max(1e-9, wall)) if tsc_hz else 'CPU share unavailable (%.2f G cycles)' % (sum(r[2]['cycles'] for r in rows) / 1e9)))
    for key, tids, g in rows[:max(nthreads * 3, 25)]:
        ms = max(1e-9, g['ms'])
        c = g['cls']
        mods = ', '.join('%s %.0f%%' % (m, 100 * v / ms) for m, v in g['mods'].most_common(5))
        print('   %s  %-40s %2d thr  user %3.0f%% sys %3.0f%% wait %3.0f%% fail %2.0f%%  heap/lock %3.0f%% stale %3.0f%%  | %s%s' % (
            share(g), label(key), len(tids), 100 * c['user'] / ms, 100 * c['syscall'] / ms, 100 * c['wait'] / ms,
            100 * c['failed'] / ms, 100 * g['flag']['heaplock'] / ms, 100 * g['flag']['stale'] / ms, mods, '  <- SUBMIT' if g['submit'] > 0.05 * ms else ''))
    busy = [r for r in rows if r[2]['submit'] > 0.05 * r[2]['ms']]
    busy += [r for r in rows[:nthreads] if r not in busy]
    for key, tids, g in busy:
        ms = max(1e-9, g['ms'])
        per_frame = (lambda v: '  %7.2f ms/frame' % (v / len(tids) / frames)) if frames else (lambda v: '')
        print('\n== %s%s (%d thread(s) %s): CPU %s of a core each; times = samples x period, summed over its threads%s' % (
            label(key), ' [SUBMIT]' if g['submit'] > 0.05 * ms else '', len(tids), ','.join(map(str, tids[:8])),
            '%.1f %%' % (100 * cpu(g) / max(1e-9, wall) / len(tids)) if tsc_hz else 'unavailable',
            '; ms/frame = per thread' if frames else ''))
        print('   samples: user %.0f %%, syscall %.0f %%, wait %.0f %%, failed %.0f %%' % tuple(100 * g['cls'][k] / ms for k in ('user', 'syscall', 'wait', 'failed')))
        if g['flag']['heaplock'] or g['flag']['stale']:
            print('   of which: heap/lock (user) %.0f %%; stale %.0f %% (stacks carried from a leaf that is not a wait: short bursts may hide there)' % (
                100 * g['flag']['heaplock'] / ms, 100 * g['flag']['stale'] / ms))
        print('   leaf modules: ' + ', '.join('%s %.1f%%' % (m, 100 * v / ms) for m, v in g['mods'].most_common()))
        print('   -- top %d inclusive (any of the first 8 frames)' % top)
        for fn, v in g['incl'].most_common(top):
            print('   %5.1f %%  %8.0f ms%s  %s' % (100 * v / ms, v, per_frame(v), fn))
        print('   -- top %d self (leaf)' % top)
        for fn, v in g['self'].most_common(top):
            print('   %5.1f %%  %8.0f ms%s  %s' % (100 * v / ms, v, per_frame(v), fn))
        if g['nt']:
            print('   -- ntdll / win32u leaves (system calls, waits included)')
            for fn, v in g['nt'].most_common(top):
                print('   %5.1f %%  %8.0f ms%s  %s%s' % (100 * v / ms, v, per_frame(v), fn, '  (heap/lock)' if HEAPLOCK.match(fn) else '  (wait)' if WAITS.match(fn) else ''))
    return 0


def label(key):
    return key if len(key) <= 40 else key[:37] + '...'


def presents_between(log, t0, t1):
    # xcl.log lines start with the log time: `[   12.345][  tid][INFO] activity (2 s): 120 presents, ...`
    pts = []
    rx = re.compile(r'^\[\s*([0-9.]+)\].*\bactivity \(2 s\): ([0-9]+) presents')
    total = 0
    for line in open(log, encoding='utf-8', errors='replace'):
        m = rx.search(line)
        if m:
            total += int(m.group(2))
            pts.append((float(m.group(1)), total))
    if len(pts) < 2:
        return None

    def at(t):
        for (a, pa), (b, pb) in zip(pts, pts[1:]):
            if a <= t <= b:
                return pa + (pb - pa) * (t - a) / max(1e-9, b - a)
        return None
    a, b = at(t0), at(t1)
    return (b - a) if a is not None and b is not None and b > a else None


# ---------------------------------------------------------------- self test
def selftest():
    """A synthetic file on real modules: a 'submit' thread 60 % in xcl.exe's dump_threads (any
    function the PDB names) under q_execute_command_lists-free frames, 30 % in ntdll's
    NtGetWriteWatch, 10 % waiting in NtWaitForSingleObject; a 'waiter' always unchanged in
    NtWaitForAlertByThreadId; a title-image thread; an 'allocator' stopped in RtlAllocateHeap and later
    in RtlEnterCriticalSection, carried unchanged after each (user and heap/lock, never a wait; the
    carried samples stale). Checks the shares and names printed."""
    import tempfile
    sysdir = os.path.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32')
    ntdll = os.path.join(sysdir, 'ntdll.dll')
    rv, names = pe_exports(ntdll)
    assert names, 'ntdll exports read'
    rva = dict((n, r) for r, n in zip(rv, names))
    for n in ('NtGetWriteWatch', 'NtWaitForSingleObject', 'NtWaitForAlertByThreadId', 'NtProtectVirtualMemory', 'NtQueryVirtualMemory',
              'RtlAllocateHeap', 'RtlEnterCriticalSection'):
        assert n in rva, n
    # an xcl.exe with its xcl.pdb next to it (XCL_EXE, else this tree's release build): its names are checked too
    exe = os.environ.get('XCL_EXE', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'target', 'release', 'xcl.exe'))
    xbase, xsize = 0x7FF6_0000_0000, 0x0200_0000
    nbase, nsize = 0x7FFC_0000_0000, 0x0020_0000
    tbase, tsize = 0x0001_4000_0000, 0x1000_0000
    dh = Dbghelp(exe, xbase, xsize) if os.path.exists(exe) else None
    fa = dh.address('xcl::eh::dump_threads') if dh and dh.ok else None
    print('selftest: xcl.exe %s, PDB %s, dump_threads at %s' % (exe, 'loaded' if dh and dh.ok else 'NOT loaded', hex(fa) if fa else None))
    out = bytearray()
    out += MAGIC + struct.pack('<IIdIIdQqq', 1, 5, 10.0, 100, 1234, 10.0, 1_000_000, 0, 10_000_000)

    def mod(base, size, kind, nm):
        b = nm.encode()
        out.extend(b'M' + struct.pack('<QQB', base, size, kind) + struct.pack('<H', len(b)) + b)

    def thr(tid, start, nm):
        b = nm.encode()
        out.extend(b'T' + struct.pack('<IQ', tid, start) + struct.pack('<H', len(b)) + b)
    mod(xbase, xsize, 1, exe)
    mod(nbase, nsize, 0, ntdll)
    mod(tbase, tsize, 2, r'X:\somewhere\secret-title-name.exe')
    thr(1, (fa or xbase + 0x1000), 'submitter')
    thr(2, nbase + 0x100, 'waiter')
    thr(3, tbase + 0x5123, '')
    thr(4, nbase + 0x200, 'allocator')
    caller = (fa + 0x10) if fa else xbase + 0x2010
    tsc_hz = 3.5e9
    for i in range(100):
        es = []
        if i % 10 < 6:
            fr = ((fa + 0x8) if fa else xbase + 0x2008, caller + 0x100)
        elif i % 10 < 9:
            fr = (nbase + rva['NtGetWriteWatch'] + 0x14, caller)
        else:
            fr = (nbase + rva['NtWaitForSingleObject'] + 0x14, caller)
        es.append((1, STOPPED, int(tsc_hz * 0.005 * (0.1 if i % 10 == 9 else 1.0)), fr))
        es.append((2, STOPPED if i == 0 else UNCHANGED, 0, (nbase + rva['NtWaitForAlertByThreadId'] + 0x14,) if i == 0 else ()))
        es.append((3, STOPPED, int(tsc_hz * 0.0025), (tbase + 0x5123 + (i % 2) * 0x1000,)))
        # stopped at 0 in RtlAllocateHeap, at 50 in RtlEnterCriticalSection; carried unchanged in between
        if i % 50 == 0:
            es.append((4, STOPPED, 1000, (nbase + rva['RtlAllocateHeap' if i == 0 else 'RtlEnterCriticalSection'] + 0x10, caller)))
        else:
            es.append((4, UNCHANGED, 1000, ()))
        rec = b'S' + struct.pack('<IdQH', i, 10.0 + 0.005 * i, 1_000_000 + int(tsc_hz * 0.005 * i), len(es))
        for tid, st, cy, fr in es:
            rec += struct.pack('<IBBQ', tid, st, len(fr), cy) + struct.pack('<%dQ' % len(fr), *fr)
        out.extend(rec)
    wall_s = 0.5
    no_end = bytes(out)
    out.extend(b'E' + struct.pack('<II8Qqd', 100, 4, 202, 197, 0, int(tsc_hz * 0.01), 35000, 700000, 0, 1_000_000 + int(tsc_hz * wall_s), int(1e7 * wall_s), 10.5))
    d = tempfile.mkdtemp(prefix='thread-sample-')
    p = os.path.join(d, 'synthetic.xts')
    open(p, 'wb').write(out)
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = main([p, '--top', '10'])
    text = buf.getvalue()
    print(text)
    ok = True

    def check(cond, what):
        nonlocal ok
        print('selftest %s: %s' % ('OK  ' if cond else 'FAIL', what))
        ok &= bool(cond)
    check(rc == 0, 'rc 0')
    check('secret-title-name' not in text and 'somewhere' not in text, "the title image's name and path are not printed")
    check(re.search(r'title\.exe\+0x5000', text) and re.search(r'title\.exe\+0x6000', text), 'title offsets by 4 KiB page')
    check(re.search(r'30\.0 %\s+\S+ ms\s+ntdll!NtGetWriteWatch', text), 'NtGetWriteWatch 30 % self, by its export name')
    check(re.search(r'10\.0 %\s+\S+ ms\s+NtWaitForSingleObject\s+\(wait\)', text), 'NtWaitForSingleObject a wait')
    check(re.search(r'submitter\s+1 thr\s+user\s+60% sys\s+30% wait\s+10%', text), 'the submitter split 60 / 30 / 10')
    check(re.search(r'waiter\s+1 thr\s+user\s+0% sys\s+0% wait 100% fail\s+0%\s+heap/lock\s+0% stale\s+0%', text), 'the waiter carried as unchanged: 100 % wait, not stale')
    check(re.search(r'allocator\s+1 thr\s+user 100% sys\s+0% wait\s+0% fail\s+0%\s+heap/lock 100% stale\s+98%', text),
          'heap and lock leaves: user, not wait; heap/lock 100 %, the 98 carried samples stale')
    check(re.search(r'50\.0 %\s+\S+ ms\s+RtlAllocateHeap\s+\(heap/lock\)', text) and re.search(r'50\.0 %\s+\S+ ms\s+RtlEnterCriticalSection\s+\(heap/lock\)', text),
          'RtlAllocateHeap and RtlEnterCriticalSection named heap/lock, never (wait)')
    check(re.search(r'^\s+9[0-9]\.[0-9] %\s+submitter', text, re.M), 'submitter CPU ~91 % of a core (cycles 0.005 s x 9.1 / 0.5 s)')
    if fa:
        check('xcl!eh::dump_threads' in text, 'xcl.exe resolved through the PDB')
        check(re.search(r'100\.0 %\s+\S+ ms\s+xcl!eh::dump_threads', text), 'inclusive: the caller in every sample of the submitter')
    else:
        print('selftest: no PDB (XCL_EXE not found): PDB checks skipped')
    # the same samples without the end record (a capture still being written): CPU from the
    # samples' TSC over their uptime
    p2 = os.path.join(d, 'no-end.xts')
    open(p2, 'wb').write(no_end)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc2 = main([p2, '--top', '10'])
    text2 = buf.getvalue()
    check(rc2 == 0 and 'TRUNCATED' in text2 and 'estimated from the first and last sample' in text2, 'no end record: said, TSC estimated')
    check(re.search(r'^\s+9[0-9]\.[0-9] %\s+submitter', text2, re.M), 'no end record: the submitter still ~91 % of a core')
    print('SELFTEST %s' % ('PASSED' if ok else 'FAILED'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
