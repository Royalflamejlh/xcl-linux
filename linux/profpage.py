"""What the profiler knows about one run of XCL, and the browser page that shows it.

Nothing here knows where a run's files are kept: the callers pass paths and lines. The page is one
local HTML file with its styles, scripts and charts inline; it loads nothing.
"""
import bisect
import collections
import html
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

BASE = 0x140000000
READ_CAP = 64 << 20


def symbols(path):
    syms = []
    for line in Path(path).read_text().splitlines():
        p = line.split(" ", 2)
        if len(p) == 3 and p[1] in "Tt":
            syms.append((int(p[0], 16), p[2].strip()))
    syms.sort()
    return [a for a, _ in syms], [n for _, n in syms]


def namer(syms):
    """addr, perf's name -> a frame's name; xcl.exe's own frames from `syms` (nm's output) when given."""
    keys, names = symbols(syms) if syms and Path(syms).exists() else ([], [])
    end = keys[-1] + 0x100000 if keys else BASE

    def name(addr, sym):
        if sym and sym != "[unknown]":
            return sym
        if BASE <= addr < end:
            i = bisect.bisect_right(keys, addr) - 1
            return re.sub(r"^xcl::", "", names[i]) if i >= 0 else f"xcl.exe+{addr - BASE:#x}"
        return f"{addr:#x}" if addr else "?"

    return name


def pids_named(exe):
    out = []
    for p in Path("/proc").glob("[0-9]*"):
        try:
            first = (p / "cmdline").read_bytes().split(b"\0")[0].decode(errors="replace")
        except OSError:
            continue
        if re.split(r"[\\/]", first)[-1].lower() == exe.lower():
            out.append(int(p.name))
    return sorted(out)


def cpu(pids, seconds, name, out):
    data = out.with_suffix(".perf")
    try:
        subprocess.run(["perf", "record", "-q", "-F", "99", "-g", "-p", ",".join(map(str, pids)), "-o", str(data), "--", "sleep", str(seconds)], check=True)
        text = subprocess.run(["perf", "script", "-i", str(data), "-F", "comm,tid,ip,sym"], capture_output=True, text=True).stdout
    finally:
        data.unlink(missing_ok=True)
    folded = collections.Counter()
    for block in text.split("\n\n"):
        lines = block.strip().splitlines()
        if not lines:
            continue
        comm = lines[0].rsplit(None, 1)[0].strip()
        frames = []
        for ln in lines[1:]:
            p = ln.split(None, 1)
            frames.append(name(int(p[0], 16), p[1].strip() if len(p) > 1 else ""))
        folded[";".join([comm] + frames[::-1])] += 1
    return folded, "samples"


OFF = """
tracepoint:sched:sched_switch /PIDS/ { @t[(uint64)tid] = nsecs; @s[(uint64)tid] = ustack(perf, 16); @c[(uint64)tid] = comm; }
tracepoint:sched:sched_switch /@t[(uint64)args.next_pid]/ {
  $n = (uint64)args.next_pid;
  @us[@c[$n], @s[$n]] = sum((nsecs - @t[$n]) / 1000);
  delete(@t[$n]); delete(@s[$n]); delete(@c[$n]);
}
interval:s:SECONDS { exit(); }
END { clear(@t); clear(@s); clear(@c); }
"""


def off(pids, seconds, name, out):
    script = OFF.replace("PIDS", " || ".join(f"pid == {p}" for p in pids)).replace("SECONDS", str(seconds))
    text = subprocess.run(["sudo", "-n", "bpftrace", "-e", script], capture_output=True, text=True, check=True).stdout
    folded = collections.Counter()
    for m in re.finditer(r"@us\[(.*?),\s*\n(.*?)\n\]: (\d+)", text, re.S):
        frames = []
        for ln in m.group(2).splitlines():
            p = ln.split(None, 2)
            if p:
                sym = re.sub(r"\+\d+$", "", p[1]) if len(p) > 1 and not p[1].startswith("0x") else ""
                frames.append(name(int(p[0], 16), sym))
        folded[";".join([m.group(1)] + frames[::-1])] += int(m.group(3)) // 1000
    return folded, "ms asleep"


def read_folded(path):
    folded = collections.Counter()
    for ln in open(path, errors="replace"):
        k, _, v = ln.rstrip("\n").rpartition(" ")
        if v.isdigit():
            folded[k] += int(v)
    return folded


def tops(folded, short=True):
    """(total, threads, self time by leaf frame, time by frame anywhere in the stack)."""
    leaves, within, threads = collections.Counter(), collections.Counter(), collections.Counter()
    for k, v in folded.items():
        f = k.split(";")
        threads[re.sub(r"[-\d]+$", "", f[0]) if short else f[0]] += v
        leaves[f[-1]] += v
        for name in set(f[1:]):
            within[name] += v
    return sum(folded.values()) or 1, threads, leaves, within


def profile(out, pids, seconds, asleep, name, title, top):
    """One profile into `out` (.folded) and, with flamegraph.pl installed, .svg; its top threads and leaf frames printed."""
    folded, unit = (off if asleep else cpu)(pids, seconds, name, out)
    out.write_text("".join(f"{k} {v}\n" for k, v in folded.most_common()))
    where = out
    if shutil.which("flamegraph.pl"):
        where = out.with_suffix(".svg")
        where.write_text(subprocess.run(["flamegraph.pl", "--countname", unit, "--title", title, str(out)], capture_output=True, text=True).stdout)
    total, threads, leaves, _ = tops(folded, top < 25)
    print(f"{total} {unit} over {seconds} s in {len(pids)} process(es); {where}")
    print("\nthreads:")
    for k, v in threads.most_common(top // 2):
        print(f"  {100 * v / total:5.1f} %  {k}")
    print("\nleaf frames:")
    for k, v in leaves.most_common(top):
        print(f"  {100 * v / total:5.1f} %  {k[:150]}")


def smaps(pids):
    """Each process's resident memory by kind, kB."""
    rows = []
    for pid in pids:
        kinds, kind = collections.Counter(), None
        try:
            for ln in open(f"/proc/{pid}/smaps"):
                p = ln.split()
                if re.match(r"[0-9a-f]+-[0-9a-f]+ ", ln):
                    path = p[5] if len(p) > 5 else ""
                    kind = "device" if path.startswith("/dev/") else "files" if path.startswith("/") else "anon"
                elif p[0] == "Rss:":
                    kinds[kind] += int(p[1])
                elif p[0] == "Swap:":
                    kinds["swap"] += int(p[1])
        except OSError:
            continue
        rows.append({"pid": pid, **{k: kinds[k] for k in ("anon", "files", "device", "swap")}})
    return rows


def mem(rows):
    print(f"{'pid':>8} {'rss':>7} {'heap+anon':>10} {'files':>7} {'device':>7} {'swap':>6}   GB")
    for r in rows:
        g = lambda k: f"{r[k] / 1048576:.1f}"
        total = (r["anon"] + r["files"] + r["device"]) / 1048576
        print(f"{r['pid']:>8} {total:>7.1f} {g('anon'):>10} {g('files'):>7} {g('device'):>7} {g('swap'):>6}")


def thread_ticks(pids):
    ticks = {}
    for pid in pids:
        for t in Path(f"/proc/{pid}/task").glob("[0-9]*"):
            try:
                f = (t / "stat").read_text().rsplit(")", 1)[1].split()
                ticks[t.name] = int(f[11]) + int(f[12])
            except (OSError, IndexError, ValueError):
                pass
    return ticks


def usage_sample(pids, before, gpu):
    """One usage.tsv row's values since `before` (the last call's second result), and the state for the next call."""
    now, ticks = time.time(), thread_ticks(pids)
    row = None
    if before:
        dt, hz = now - before[0], os.sysconf("SC_CLK_TCK")
        used = [(v - before[1].get(t, v)) / hz / dt for t, v in ticks.items()]
        rss = 0
        for pid in pids:
            try:
                rss += int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
            except OSError:
                pass
        util = vram = None
        if shutil.which("nvidia-smi"):
            out = subprocess.run(["nvidia-smi", f"--id={gpu}", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            try:
                util, vram = (int(v) for v in out.strip().split(","))
            except ValueError:
                pass
        row = [f"{sum(used):.1f}", sum(1 for u in used if u > 0.2), f"{rss / 2**30:.1f}", util, vram]
    return row, (now, ticks)


TILE = 0x10000
MB = 1 << 20


def fields(text):
    """key=value words of an allocation log line; name= takes the rest of the line."""
    out = {}
    head, named, name = text.partition(" name=")
    for w in head.split():
        k, _, v = w.partition("=")
        out[k] = v
    if named:
        out["name"] = name
    return out


def num(v):
    return int(v, 0) if v and v != "(nil)" else 0


def ptr(v):
    return int(v, 16) if v else 0


def replay(path, until_unix):
    """The allocation log up to `until_unix`: live device memory, heaps, resources, names, sparse
    binds (resource -> tile -> memory) and the last budget line."""
    mems, own, heaps, res, names, binds, budget = {}, {}, {}, {}, {}, {}, {}
    end = None
    for ln in open(path, errors="replace"):
        p = ln.rstrip("\r\n").split(" ", 2)
        if len(p) < 2 or not p[0].isdigit():
            continue
        ns, what, f = int(p[0]), p[1], fields(p[2] if len(p) > 2 else "")
        if what == "start":
            end = ns + (until_unix - int(f["unix"]) + 1) * 10**9 if until_unix else None
        elif end and ns > end:
            break
        elif what == "mem+":
            mems[f["mem"]] = (num(f["size"]), int(f["type"]), int(f["heap"]))
        elif what == "mem-":
            mems.pop(f["mem"], None)
            own.pop(f["mem"], None)
        elif what == "own":
            own[f["mem"]] = f["what"]
        elif what == "heap+":
            heaps[ptr(f["obj"])] = f
        elif what == "res+":
            res[ptr(f["obj"])] = f
        elif what in ("heap-", "res-"):
            o = ptr(f["obj"])
            heaps.pop(o, None), res.pop(o, None), names.pop(o, None), binds.pop(o, None)
        elif what == "name":
            names[ptr(f["obj"])] = f.get("name", "")
        elif what in ("bind", "unbind"):
            tiles, first = binds.setdefault(ptr(f["res"]), {}), int(f["tile"])
            for t in range(first, first + int(f["tiles"])):
                if what == "bind":
                    tiles[t] = f["mem"]
                else:
                    tiles.pop(t, None)
        elif what == "budget":
            budget = {int(k[4:]): v.split("/") for k, v in f.items() if k.startswith("heap")}
    return mems, own, heaps, res, names, binds, budget


def tables(folder):
    """XCL's mem_map tables in order: (header, rows)."""
    out = []
    for path in sorted(folder.glob("mem_map_*.tsv"), key=lambda p: int(p.stem.split("_")[2])):
        lines = path.read_text(errors="replace").splitlines()
        if len(lines) < 2 or not lines[0].startswith("#"):
            continue
        head = {k: int(v) for k, v in (w.split("=") for w in lines[0][1:].split())}
        cols = lines[1].split("\t")
        out.append((head, [dict(zip(cols, ln.split("\t"))) for ln in lines[2:]]))
    return out


def table(into, title, head, rows, note=""):
    into.append((title, note, head, rows))
    print(f"\n{title}" + (f"  ({note})" if note else ""))
    if not rows:
        print("  none")
        return
    rows = [[f"{c:,.1f}" if isinstance(c, float) else str(c) for c in r] for r in rows]
    widths = [max(len(r[k]) for r in [head] + rows) for k in range(len(head))]
    left = [k for k, h in enumerate(head) if h in ("object", "kind", "what", "name / description", "heap")]
    for r in [head] + rows:
        print("  " + "  ".join(c.ljust(w) if k in left else c.rjust(w) for k, (c, w) in enumerate(zip(r, widths))).rstrip())


def describe(row, f, name):
    if name:
        return name[:48]
    if row and int(row["width"]):
        return f"{row['width']}x{row['height']}x{row['depth']} fmt {row['format']} mips {row['mips']}"
    if f and "dim" in f:
        return f"buffer {num(f['w']):#x}" if f["dim"] == "1" else f"{f['w']}x{f['h']}x{f['d']} fmt {f['fmt']} mips {f['mips']}"
    return f"heap {num(f['bytes']) // MB} MB type {f['htype']}" if f else ""


def vram(label, maps, log, cold_s, tsv, top=25):
    """Where the memory is, per object, from the newest of `maps` and the allocation log: printed, and
    returned as {"head", "summary", "sections": [(title, note, head, rows)]}."""
    head, rows = maps[-1]
    mems, own, heaps, res, names, binds, budget = replay(log, head["unix"]) if log else ({}, {}, {}, {}, {}, {}, {})
    card_heaps = {k for k, v in budget.items() if v[3] == "card"} or {0}
    side = lambda mem: 0 if mems.get(mem, (0, 0, 0))[2] in card_heaps else 1
    sections = []

    # each object's history over the tables
    hist = {}
    for h, rs in maps:
        for r in rs:
            e = hist.setdefault(r["id"], dict(seen=0, shown=0, used=0, up=0, up_bytes=0, writes=0, rb=0, last=0))
            shown = int(r["last_shown_ms"])
            e["seen"] += 1
            e["shown"] += shown > e["last"]
            e["last"] = max(e["last"], shown)
            e["used"] += int(r["used"]) > 0
            e["up"] += int(r["uploads"]) > 0
            e["up_bytes"] += int(r["upload_bytes"])
            e["writes"] += int(r["cpu_writes"])
            e["rb"] += int(r["readbacks"])
    every = head["interval_s"]

    # where each row's bytes are, from the allocation log: [card, host] of its own allocation, and
    # [card, host] it has from other objects' memory (tiles of pool heaps, a place in a heap)
    window_va = {int(r["ptr"], 16): int(r["va"], 16) for r in rows if r["kind"] == "sparse window"}
    claimed = set()
    joined = []
    for r in rows:
        p, part = int(r["ptr"], 16), r["part"] == "1"
        f = res.get(p) or heaps.get(p)
        mine, drawn = [0, 0], [0, 0]
        if f and not part:
            if p in heaps or f["how"] == "committed":
                if num(f["mem"]):
                    mine[side(f["mem"])] += num(f["size"])
                    claimed.add((f["mem"], num(f["off"])))
            elif f["how"] == "placed":
                drawn[side(f["mem"])] += num(f["size"])
            if num(f.get("privmem", "0")):
                mine[side(f["privmem"])] += num(f["privsize"])
                claimed.add((f["privmem"], num(f["privoff"])))
            for mem in binds.get(p, {}).values():
                drawn[side(mem)] += TILE
        elif f and part and p in window_va:
            first = (int(r["va"], 16) - window_va[p]) // TILE
            tiles = binds.get(p, {})
            for t in range(first, first + int(r["bytes"]) // TILE):
                if t in tiles:
                    drawn[side(tiles[t])] += TILE
        joined.append((r, f if not part else None, mine, drawn, hist[r["id"]]))

    # totals per driver heap
    alloc, known, internal = collections.Counter(), collections.Counter(), collections.Counter()
    for mem, (size, _, heap) in mems.items():
        alloc[heap] += size
    owners = {}
    for o, f in list(heaps.items()) + [(o, f) for o, f in res.items() if f["how"] == "committed"]:
        for mem, off, size in ((f["mem"], num(f["off"]), num(f["size"])), (f.get("privmem", "0"), num(f.get("privoff", "0")), num(f.get("privsize", "0")))):
            if num(mem) and mem in mems:
                owners[(mem, off)] = (o, size)
    used_of = collections.Counter()
    vk_only = []
    for (mem, off), (o, size) in owners.items():
        used_of[mem] += size
        if (mem, off) in claimed:
            known[mems[mem][2]] += size
        else:
            vk_only.append((size, mems[mem][2], o))
    for mem, (size, _, heap) in mems.items():
        if mem in own:
            what = own[mem]
            internal[(heap, f"{what} (free part)" if what == "chunk" else what)] += size - (used_of[mem] if what in ("chunk", "scratch") else 0)
        elif mem not in used_of:
            internal[(heap, "not named in the log")] += size
    mb = lambda b: b / MB
    said = (f"{label}: table {head['n']} of {len(maps)} at {head['t_ms'] / 1000:.0f} s of the title's graphics clock, every {every} s; "
            f"{len(rows)} rows; allocation log: {'none (VKD3D_MEMORY_LOG not set?)' if not log else f'{len(mems)} device allocations, {len(heaps)} heaps, {len(res)} resources live'}")
    print(said)
    out = []
    for h in sorted(budget) or sorted(alloc):
        usage = int(budget[h][0]) if h in budget else 0
        rest = sum(v for (hh, _), v in internal.items() if hh == h)
        only = sum(s for s, hh, _ in vk_only if hh == h)
        out.append([f"{h} {'card' if h in card_heaps else 'system RAM'}", mb(usage), mb(int(budget[h][1])) if h in budget else 0.0, mb(alloc[h]), mb(known[h]), mb(only), mb(rest), mb(usage - alloc[h]),
                    f"{100 * known[h] / usage:.0f} %" if usage else "-"])
    table(sections, "TOTALS BY DRIVER HEAP (MB)", ["heap", "usage", "budget", "vkd3d allocated", "joined with XCL rows", "D3D12 objects XCL has no row for", "vkd3d-proton's own", "outside vkd3d's allocator", "joined of usage"], out,
          "usage and budget: VK_EXT_memory_budget; outside: the driver's own (pipelines, command pools, swapchain, descriptor sets)")
    out = [[f"{h} {'card' if h in card_heaps else 'system RAM'}", what, mb(v)] for (h, what), v in sorted(internal.items(), key=lambda kv: -kv[1]) if v >= MB]
    table(sections, "VKD3D-PROTON'S OWN (MB)", ["heap", "what", "MB"], out[:top])
    kinds = {}
    for r, f, mine, drawn, _ in joined:
        k = kinds.setdefault(r["kind"], [0, 0, 0, 0, 0, 0, 0, 0, 0])
        k[0] += 1
        k[1] += f is not None or (r["part"] == "1" and int(r["ptr"], 16) in res)
        for i, v in enumerate(mine + drawn + [int(r["card"]), int(r["host"]), int(r["cpu_copy"])]):
            k[2 + i] += v
    out = [[kind, k[0], k[1]] + [mb(v) for v in k[2:]] for kind, k in sorted(kinds.items(), key=lambda kv: -(sum(kv[1][2:6])))]
    table(sections, "BY KIND (MB)", ["kind", "rows", "in the log", "own on card", "own in RAM", "from pools on card", "from pools in RAM", "XCL counts on card", "XCL counts in RAM", "CPU copy"], out,
          "own: memory allocated for the object; from pools: tiles or a place it has in another object's heap, already counted there")
    out = sorted(vk_only, reverse=True)[:top]
    table(sections, "LARGEST D3D12 OBJECTS XCL HAS NO ROW FOR", ["MB", "heap", "object", "name / description"],
          [[mb(s), "card" if h in card_heaps else "RAM", f"{o:x}", describe(None, res.get(o) or heaps.get(o), names.get(o))] for s, h, o in out])

    now = head["t_ms"]
    span = max(1, (len(maps) - 1) * every)
    obj = lambda r, f: [r["id"][:28], r["kind"], describe(r, f, names.get(int(r["ptr"], 16)) if r["part"] != "1" else "")]
    often = lambda e, k: e["seen"] >= 2 and 2 * e[k] >= e["seen"]

    host = [(mine[1] + drawn[1], r, f, e) for r, f, mine, drawn, e in joined if mine[1] + drawn[1] and r["kind"] != "internal upload" and (often(e, "shown") or often(e, "used"))]
    host.sort(key=lambda x: -x[0])
    table(sections, "SHOULD BE ON THE CARD: in system RAM, and bound or used in half the intervals or more", ["MB in RAM", "bound", "used", "of", "object", "kind", "name / description"],
          [[mb(b), e["shown"], e["used"], e["seen"]] + obj(r, f) for b, r, f, e in host[:top]], f"{mb(sum(x[0] for x in host)):,.0f} MB in {len(host)} objects")

    textures = lambda r: r["kind"] in ("by-address texture", "arena texture", "title committed texture", "title texture")
    cold = [(mine[0] + drawn[0], r, f, e) for r, f, mine, drawn, e in joined if mine[0] + drawn[0] and textures(r) and (e["last"] == 0 or now - e["last"] > cold_s * 1000) and int(r["uploads"]) == 0 and int(r["used"]) == 0]
    cold.sort(key=lambda x: -x[0])
    by_index = head.get("by_index_ms", 0)
    table(sections, f"SHOULD NOT BE ON THE CARD: sampled textures no bound descriptor table showed for {cold_s} s", ["MB on card", "last bound, s ago", "object", "kind", "name / description"],
          [[mb(b), f"{(now - e['last']) / 1000:.0f}" if e["last"] else "never"] + obj(r, f) for b, r, f, e in cold[:top]],
          f"{mb(sum(x[0] for x in cold)):,.0f} MB in {len(cold)} objects" + (f"; shaders that index a view heap themselves were last bound {(now - by_index) / 1000:.0f} s ago: what they read is not seen" if by_index else ""))

    ups = [(e["up_bytes"] / span, r, f, e, mine, drawn) for r, f, mine, drawn, e in joined if e["seen"] >= 3 and 2 * e["up"] >= e["seen"]]
    ups.sort(key=lambda x: -x[0])
    table(sections, "PAYS AN UPLOAD EVERY FRAME: CPU-written and uploaded in half the intervals or more (unified-memory candidates)", ["MB/s uploaded", "intervals", "of", "CPU writes", "MB", "object", "kind", "name / description"],
          [[mb(rate), e["up"], e["seen"], e["writes"], mb(sum(mine) + sum(drawn))] + obj(r, f) for rate, r, f, e, mine, drawn in ups[:top]],
          f"{mb(sum(x[0] for x in ups)):,.1f} MB/s in {len(ups)} objects, {mb(sum(sum(x[4]) + sum(x[5]) for x in ups)):,.0f} MB of GPU memory")

    twice = [(min(int(r["cpu_copy"]), sum(mine) + sum(drawn) or int(r["card"]) + int(r["host"])), r, f, mine, drawn) for r, f, mine, drawn, e in joined if int(r["cpu_copy"])]
    twice = sorted((x for x in twice if x[0]), key=lambda x: -x[0])
    table(sections, "HELD MORE THAN ONCE: bytes in the title's memory or a CPU copy and again in GPU memory", ["MB twice", "CPU copy MB", "card MB", "RAM (GPU) MB", "object", "kind", "name / description"],
          [[mb(b), mb(int(r["cpu_copy"])), mb(mine[0] + drawn[0]), mb(mine[1] + drawn[1])] + obj(r, f) for b, r, f, mine, drawn in twice[:top]],
          f"{mb(sum(x[0] for x in twice)):,.0f} MB in {len(twice)} objects: " + ", ".join(f"{k} {mb(v):,.0f}" for k, v in collections.Counter({k: sum(x[0] for x in twice if x[1]["kind"] == k) for k in {x[1]["kind"] for x in twice}}).most_common(4)))

    found = sorted([
        (sum(x[0] for x in twice), "held twice (the title's memory or a CPU copy, and GPU memory)"),
        (sum(x[0] for x in cold), f"of sampled textures on the card not bound for {cold_s} s"),
        (sum(x[0] for x in host), "in system RAM though bound or used in most intervals"),
        (sum(sum(x[4]) + sum(x[5]) for x in ups), f"of objects rewritten by the CPU and uploaded in most intervals ({mb(sum(x[0] for x in ups)):,.1f} MB/s)"),
        (sum(v for (h, w), v in internal.items() if w.endswith("(free part)")), "free in vkd3d-proton's allocator chunks"),
    ], reverse=True)[:3]
    usage = {h: int(v[0]) for h, v in budget.items()}
    card_use, ram_use = sum(v for h, v in usage.items() if h in card_heaps), sum(v for h, v in usage.items() if h not in card_heaps)
    summary = (f"SUMMARY: at {now / 1000:.0f} s the driver had {mb(card_use):,.0f} MB on the card and {mb(ram_use):,.0f} MB of system RAM for this process; "
               f"XCL's rows account for {mb(sum(known[h] for h in card_heaps)):,.0f} MB and {mb(sum(v for h, v in known.items() if h not in card_heaps)):,.0f} MB of them. "
               "The three largest opportunities: " + "; ".join(f"{mb(b):,.0f} MB {what}" for b, what in found) + ".")
    print("\n" + summary)

    if tsv:
        cols = list(rows[0].keys()) if rows else []
        extra = ["log_how", "log_name", "own_card", "own_ram", "pool_card", "pool_ram", "tables_seen", "tables_bound", "tables_used", "tables_uploaded", "upload_bytes_all", "cpu_writes_all", "readbacks_all"]
        with open(tsv, "w") as o:
            o.write("\t".join(cols + extra) + "\n")
            for r, f, mine, drawn, e in joined:
                how = "" if not f else f.get("how", "heap")
                o.write("\t".join([r[c] for c in cols] + [how, names.get(int(r["ptr"], 16), "")] + [str(v) for v in mine + drawn + [e["seen"], e["shown"], e["used"], e["up"], e["up_bytes"], e["writes"], e["rb"]]]) + "\n")
            for s, h, obj_ in sorted(vk_only, reverse=True):
                f = res.get(obj_) or heaps.get(obj_)
                r = dict.fromkeys(cols, "")
                r.update(id=f"{obj_:x}", kind="(no XCL row)", ptr=f"{obj_:#x}")
                o.write("\t".join([r[c] for c in cols] + [f.get("how", "heap"), names.get(obj_, "")] + [str(s if h in card_heaps else 0), str(0 if h in card_heaps else s)] + [""] * 9) + "\n")
        print(f"\njoined table: {tsv}")
    return {"head": said, "summary": summary, "sections": sections}


ROW = re.compile(r"GPU times:\s*(\d+)\.\s+([\d.]+) ms/frame\s+(.*?): (\d+) calls \(([\d.]+)/frame\), longest ([\d.]+) ms \((.*?)\)(?:; exchanges ([\d.]+)/call, spins ([\d.]+)/call, (\d+) failed \((\d+) calls counted\))?\s*$")
HEAD = re.compile(r"GPU times: the (\d+) of (\d+) programs with the most GPU time, ms per frame averaged over (\d+) frame")
FRAME = re.compile(r"GPU times: frame ending at present (\d+): wall ([\d.]+) ms, .*?measured ([\d.]+) ms in (\d+) calls")


def form_of(what):
    if what.startswith("compute"):
        for form in ("wave64 split in halves", "wave32", "wave64"):
            if what.endswith(", " + form):
                return "wave64 split" if "split" in form else form
        return "compute, form not known"
    return what.split()[0]


def ranking(lines):
    """The last complete GPU times ranking of a log, or None."""
    heads = [k for k, ln in enumerate(lines) if "GPU times: the " in ln and HEAD.search(ln)]
    for k in reversed(heads):
        n, programs, frames = map(int, HEAD.search(lines[k]).groups())
        rows = [m for m in map(ROW.search, lines[k + 1:k + 1 + n]) if m]
        if len(rows) != n:
            continue
        start = max([j for j, ln in enumerate(lines[:k]) if "GPU times: measuring" in ln] or [0])
        presents = [(int(m[1]), float(m[3])) for m in map(FRAME.search, lines[start:k]) if m]
        out = []
        for m in rows:
            what, calls = m[3], int(m[4])
            g = re.fullmatch(r"(\d+)x(\d+)x(\d+) groups", m[7])
            out.append({
                "rank": int(m[1]), "ms_frame": float(m[2]), "form": form_of(what), "what": what,
                "id": (re.search(r"cs ([0-9a-f]{16})", what) or [None, ""])[1],
                "hash": (re.search(r"dump hash ([0-9a-f]{16})", what) or [None, ""])[1],
                "calls": calls, "calls_frame": float(m[5]), "ms_call": float(m[2]) * frames / calls,
                "longest_ms": float(m[6]), "size": m[7], "groups": int(g[1]) * int(g[2]) * int(g[3]) if g else None,
                "xchg_call": float(m[8]) if m[8] else None, "spins_call": float(m[9]) if m[8] else None,
                "failed": int(m[10]) if m[8] else None, "counted": int(m[11]) if m[8] else None,
                "name": "", "dxil_bytes": None, "dxil_insts": None, "sites": None,
            })
        return {"frames": frames, "programs": programs, "presents": presents, "rows": out, "ranking": heads.index(k) + 1, "rankings": len(heads),
                "split": [row for row in out if row["form"] == "wave64 split"], "why": None}
    return None


COLUMNS = [
    ("rank", "rank"), ("ms/frame", "ms_frame"), ("calls/f", "calls_frame"), ("ms/call", "ms_call"), ("longest ms", "longest_ms"),
    ("groups", "groups"), ("us/group", "us_group"), ("DXIL B", "dxil_bytes"), ("DXIL insts", "dxil_insts"), ("xchg sites", "sites"),
    ("xchg/call", "xchg_call"), ("xchg/group", "xchg_group"), ("spins/xchg", "spins_xchg"), ("failed", "failed"), ("us/step", "us_step"),
    ("cs", "id"), ("dump hash", "hash"), ("name", "name"),
]
STATIC = ("dxil_bytes", "dxil_insts", "sites", "name")


def derive(row):
    g, x = row["groups"], row["xchg_call"]
    row["us_group"] = row["longest_ms"] * 1e3 / g if g else None
    row["xchg_group"] = x / g if x is not None and g else None
    row["spins_xchg"] = row["spins_call"] / x if x else None
    row["us_step"] = row["ms_call"] * 1e3 / row["xchg_group"] if row["xchg_group"] else None


def cell(v):
    return "-" if v is None or v == "" else f"{v:,.3f}" if isinstance(v, float) and v < 10 else f"{v:,.1f}" if isinstance(v, float) else f"{v:,}" if isinstance(v, int) else str(v)


def shader_tables(r):
    """(the header line, the form table, the split table, the notes), as rows of strings. `why` None:
    the caller has no static columns (the split programs translated again), and they are left out."""
    presents = r["presents"][-r["frames"]:]
    window = f"presents {presents[0][0]}-{presents[-1][0]}" if presents else "presents not logged"
    measured = sum(ms for _, ms in presents) / len(presents) if presents else None
    top = sum(row["ms_frame"] for row in r["rows"])
    head = (f"GPU times: ranking {r['ranking']} of {r['rankings']} in the log, {r['frames']} frame(s), {window}; the {len(r['rows'])} programs listed (of {r['programs']}) take "
            f"{top:.1f} ms/frame" + (f" of {measured:.1f} measured" if measured else ""))
    forms = {}
    for row in r["rows"]:
        f = forms.setdefault(row["form"], [0, 0.0, 0.0])
        f[0] += 1
        f[1] += row["ms_frame"]
        f[2] += row["calls_frame"]
    by_form = [["form", "programs", "ms/frame", "share", "calls/frame"]] + [
        [name, str(n), f"{ms:.1f}", f"{100 * ms / top:.0f} %", f"{calls:.0f}"] for name, (n, ms, calls) in sorted(forms.items(), key=lambda kv: -kv[1][1])]
    for row in r["split"]:
        derive(row)
    counted = any(row["xchg_call"] is not None for row in r["split"])
    cols = [(h, k) for h, k in COLUMNS if (counted or k not in ("xchg_call", "xchg_group", "spins_xchg", "failed", "us_step")) and (r["why"] is not None or k not in STATIC)]
    split = [[h for h, _ in cols]] + [[cell(row[k]) for _, k in cols] for row in r["split"]]
    notes = ["ms/call is ms/frame x frames / calls; groups and us/group are of the program's longest call only (- for ExecuteIndirect); a call's time is coarse (XCL's caveats line)."]
    if r["why"] is not None:
        notes.append("DXIL B, DXIL insts, xchg sites (WaveAllBitCount calls, one a spin exchange) and name: the program translated again by the run's tree with the run's XCL_ switches, --split 1 --windows 4; not read from what the run executed."
                     + (f" Missing (-): {r['why']}." if r["why"] else ""))
    if counted:
        notes.append("xchg/call: exchanges all console waves of a call ran (halves that met / 2); xchg/group: that over the longest call's groups, the exchanges one wave runs in a row; "
                     "spins/xchg: polls that found the partner half not there yet, per exchange; us/step: ms/call over xchg/group. The counting adds two atomics an exchange to the program.")
    else:
        notes.append("no exchange counts in this log (XCL_EXCHANGE_COUNTS=1 adds them).")
    return head, by_form, split, notes


def show(rows, left=()):
    widths = [max(len(r[k]) for r in rows) for k in range(len(rows[0]))]
    for r in rows:
        print("  " + "  ".join(c.ljust(w) if rows[0][k] in left else c.rjust(w) for k, (c, w) in enumerate(zip(r, widths))).rstrip())


def read_lines(path, cap=READ_CAP):
    """A log's lines; of one larger than `cap`, its start (the launch pass) and its end."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            data = f.read(cap // 4 if size > cap else cap)
            if size > cap:
                f.seek(size - 3 * cap // 4)
                data += f.read()
    except OSError:
        return []
    return data.decode(errors="replace").splitlines()


def usage_rows(path):
    num = lambda v: float(v) if v not in ("None", "") else None
    try:
        return [[num(v) for v in ln.split("\t")[:6]] for ln in Path(path).read_text().splitlines()[1:] if ln.count("\t") >= 5]
    except OSError:
        return []


STAMP = re.compile(r"\[\s*([\d.]+)\]\[\s*\d+\]\[(\w+)\s*\] ")
PROGRESS = re.compile(r"Shader preparation: (\d+) of (\d+) (.+?)(?: by (\d+) workers)? after (\d+) s")
ACTIVITY = re.compile(r"activity \((\d+) s\): (\d+) presents")
DRIVER = re.compile(r"Driver compiles of the preparation: .*")
OWNER = re.compile(r"memory by owner \(MB\): (.*)")
PRESENT = re.compile(r"present (\d+)|present: frame (\d+)")


def log_facts(lines):
    """What the page draws from XCL's log: frames over time, the launch pass, warnings and errors."""
    out = {"end": None, "fps": [], "total": [], "frames": 0, "stages": {}, "said": [], "driver": "", "owner": "", "odd": {}, "first": lines[0] if lines else ""}
    counted = seen = 0
    for ln in lines:
        m = STAMP.match(ln)
        t = None
        if m:
            t = out["end"] = float(m[1])
            if m[2] in ("WARN", "ERROR"):
                text = ln[m.end():]
                e = out["odd"].setdefault(re.sub(r"0x[0-9a-fA-F]+|\d+", "N", text)[:240], [0, m[2], t, t, text[:400]])
                e[0] += 1
                e[3] = t
        if "activity (" in ln:
            a = ACTIVITY.search(ln)
            if a:
                counted += int(a[2])
                if t is not None:
                    out["fps"].append((t, int(a[2]) / int(a[1])))
                    out["total"].append((t, counted))
        elif "Shader preparation: " in ln:
            p = PROGRESS.search(ln)
            if p:
                s = out["stages"].setdefault(p[3], {"of": 0, "workers": "", "points": [], "moved": 0})
                done, at = int(p[1]), int(p[5])
                if not s["points"] or done > s["points"][-1][1]:
                    s["moved"] = at
                s["points"].append((at, done))
                s["of"], s["workers"] = int(p[2]), p[4] or ""
            else:
                out["said"].append(ln[ln.index("Shader preparation: "):][:400])
        elif "Driver compiles of the preparation" in ln:
            out["driver"] = DRIVER.search(ln)[0]
        elif "memory by owner" in ln:
            o = OWNER.search(ln)
            out["owner"] = (t, o[1]) if o else out["owner"]
        elif "present" in ln and ("GPU times: frame ending" in ln or "present: frame" in ln):
            p = PRESENT.search(ln)
            if p:
                seen = max(seen, int(p[1] or p[2]))
    out["frames"] = max(counted, seen)
    return out


CSS = """
:root{color-scheme:light dark;--bg:#f6f6f4;--surface:#fff;--text:#191919;--text2:#666;--line:#e3e3e0;--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;
--band:#19191914;--f1:#b6d5f8;--f2:#9dc8f7;--f3:#84b9f3;--hit:#f2a600;--warn:#b25a00;--bad:#c22f30}
@media (prefers-color-scheme:dark){:root{--bg:#111;--surface:#191919;--text:#efefef;--text2:#9c9c9c;--line:#333;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;
--band:#ffffff1c;--f1:#1757ac;--f2:#0f4a96;--f3:#0e3d7e;--hit:#d28e05;--warn:#e9a04a;--bad:#eb6263}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:13px/1.45 system-ui,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--surface);border-bottom:1px solid var(--line);padding:8px 16px 0}
header h1{font-size:15px;margin:0;display:inline}header .st{color:var(--text2);margin-left:10px}
nav{display:flex;flex-wrap:wrap;gap:2px;margin-top:6px}nav a{padding:5px 11px;color:var(--text2);text-decoration:none;border-bottom:2px solid transparent}
nav a.on{color:var(--text);border-color:var(--s1)}nav a.none{opacity:.55}nav a:hover{color:var(--text)}
main{padding:14px 16px 60px;max-width:1500px}h2{font-size:14px;margin:20px 0 6px}h2:first-child{margin-top:0}p{margin:4px 0 8px;max-width:110ch}
.dim,.note{color:var(--text2)}.miss{color:var(--text2);border-left:3px solid var(--line);padding:2px 10px}
.wrap{overflow-x:auto;background:var(--surface);border:1px solid var(--line);border-radius:6px;margin:6px 0 4px}
table{border-collapse:collapse;width:100%}th,td{padding:3px 9px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap;vertical-align:top}
td.w{white-space:normal;word-break:break-word;min-width:30ch}th{cursor:pointer;user-select:none;color:var(--text2);font-weight:600;position:sticky;top:0;background:var(--surface)}
th.n,td.n{text-align:right;font-variant-numeric:tabular-nums}th[data-d="1"]::after{content:" \\25B2"}th[data-d="-1"]::after{content:" \\25BC"}
tr:last-child td{border-bottom:0}tr.cut{display:none}button,input{font:inherit;color:inherit;background:var(--surface);border:1px solid var(--line);border-radius:4px;padding:2px 8px}
dl{display:grid;grid-template-columns:max-content 1fr;gap:2px 14px;margin:0;background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:8px 12px}
dt{color:var(--text2)}dd{margin:0;word-break:break-word}
.charts{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:10px;margin:8px 0}
.chart{background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:6px 8px;position:relative}
.chart svg{display:block;width:100%;height:auto}.chart text{font-size:11px;fill:var(--text2)}.chart text.t{fill:var(--text);font-size:12px;font-weight:600}.chart text.v{fill:var(--text)}
.chart .g{stroke:var(--line);stroke-width:1}.chart .l{fill:none;stroke:var(--s1);stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.chart .a{fill:var(--s1);opacity:.1}.chart .b{fill:var(--band)}.chart .d{fill:var(--s1);stroke:var(--surface);stroke-width:2}.chart .x{stroke:var(--text2);stroke-width:1;visibility:hidden}
.tip{position:absolute;top:4px;right:8px;background:var(--surface);color:var(--text);font-size:12px;padding:0 4px;visibility:hidden}
.key{display:flex;flex-wrap:wrap;gap:4px 16px;color:var(--text2);margin:4px 0}.key i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px}
.bar{display:flex;gap:2px;height:18px;margin:6px 0 2px;max-width:900px}.bar i{display:block;height:100%;border-radius:2px;min-width:1px}
.c1{background:var(--s1)}.c2{background:var(--s2)}.c3{background:var(--s3)}.c4{background:var(--s4)}.cb{background:var(--band);border:1px solid var(--line)}
.flame{position:relative;background:var(--surface);border:1px solid var(--line);border-radius:6px;overflow:hidden;margin:6px 0}
.flame div{position:absolute;height:17px;line-height:17px;font-size:11px;padding:0 3px;overflow:hidden;white-space:nowrap;text-overflow:ellipsis;cursor:pointer;border-right:1px solid var(--surface);border-bottom:1px solid var(--surface)}
.flame .k0{background:var(--f1)}.flame .k1{background:var(--f2)}.flame .k2{background:var(--f3)}.flame .up{opacity:.55}.flame .hit{background:var(--hit);color:#191919}
.fbar{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.fbar .at{color:var(--text2);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1;min-width:20ch}
pre{background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:8px 10px;overflow-x:auto;font:12px/1.4 ui-monospace,monospace;white-space:pre-wrap;word-break:break-all;margin:6px 0}
code{font:12px ui-monospace,monospace;background:var(--band);padding:0 4px;border-radius:3px}
.WARN{color:var(--warn)}.ERROR{color:var(--bad)}.shots{display:flex;flex-wrap:wrap;gap:8px}.shots img{width:230px;border:1px solid var(--line);border-radius:4px;display:block}
.stale{color:var(--bad)}
"""

JS = r"""
(function(){
var live=LIVE,every=EVERY,built=BUILT,paused=false;
function $(q,e){return Array.prototype.slice.call((e||document).querySelectorAll(q))}
function store(k,v){try{if(v===undefined)return sessionStorage.getItem(k);sessionStorage.setItem(k,v)}catch(e){return null}}
var secs=$('section'),links=$('nav a');
function tab(){var h=location.hash.slice(1).split('@'),id=h[0];if(!document.getElementById('s-'+id))id=secs[0].id.slice(2);
 secs.forEach(function(s){s.style.display=s.id=='s-'+id?'':'none'});links.forEach(function(a){a.className=a.className.replace(/ ?on/,'')+(a.hash=='#'+id?' on':'')});
 $('#s-'+id+' .flame').forEach(function(f){if(f.draw)f.draw()});return h}
var h=tab();window.addEventListener('hashchange',function(){tab();scrollTo(0,0)});
if(h[1])scrollTo(0,+h[1]);

function val(td){var t=td.textContent.trim().replace(/,/g,'').replace(/ ?%$/,''),v=parseFloat(t);return /^-?[\d.]+( .*)?$/.test(t)&&!isNaN(v)?v:null}
function cap(t){var c=+t.dataset.cap,all=t.dataset.all=='1',rows=$('tbody tr',t);rows.forEach(function(r,i){r.className=!all&&c&&i>=c?'cut':''});
 var b=t.parentNode.nextElementSibling;if(b&&b.className=='more'){b.style.display=c&&rows.length>c?'':'none';b.textContent=all?'show the first '+c:'show all '+rows.length}}
function sort(t,i,d){var b=t.tBodies[0],rows=$('tr',b);rows.sort(function(x,y){var a=val(x.cells[i]),c=val(y.cells[i]);
 if(a===null&&c===null)return d*x.cells[i].textContent.localeCompare(y.cells[i].textContent);if(a===null)return 1;if(c===null)return -1;return d*(a-c)});
 rows.forEach(function(r){b.appendChild(r)});$('th',t).forEach(function(th,k){th.dataset.d=k==i?d:''});cap(t)}
$('table.s').forEach(function(t){var id=t.id;
 $('th',t).forEach(function(th,i){th.onclick=function(){var d=th.dataset.d?-th.dataset.d:(th.className=='n'?-1:1);sort(t,i,d);store('sort:'+id,i+','+d)}});
 var b=t.parentNode.nextElementSibling;if(b&&b.className=='more')b.onclick=function(){t.dataset.all=t.dataset.all=='1'?'':'1';store('all:'+id,t.dataset.all);cap(t)};
 if(store('all:'+id)=='1')t.dataset.all='1';var s=store('sort:'+id);if(s){s=s.split(',');if(t.rows[0].cells[+s[0]])sort(t,+s[0],+s[1])}cap(t)});

$('.chart').forEach(function(c){var s=c.querySelector('svg'),p=JSON.parse(s.dataset.p),m=JSON.parse(s.dataset.m),x=s.querySelector('.x'),tip=c.querySelector('.tip');if(!p.length)return;
 s.onmousemove=function(e){var r=s.getBoundingClientRect(),u=(e.clientX-r.left)/r.width*m.w,t=(u-m.l)/m.pw*m.x,best=0;
  p.forEach(function(q,i){if(Math.abs(q[0]-t)<Math.abs(p[best][0]-t))best=i});var q=p[best],px=m.l+q[0]/m.x*m.pw;
  x.setAttribute('x1',px);x.setAttribute('x2',px);x.style.visibility='visible';tip.textContent=q[0]+' s: '+q[1]+' '+m.u;tip.style.visibility='visible'};
 s.onmouseleave=function(){x.style.visibility='hidden';tip.style.visibility='hidden'}});

$('.flame').forEach(function(f){var data=JSON.parse(document.getElementById(f.dataset.src).textContent),unit=f.dataset.unit,root=data,path=[],q='';
 var bar=f.previousElementSibling,at=bar.querySelector('.at'),inp=bar.querySelector('input'),reset=bar.querySelector('button');
 function hash(s){var k=0;for(var i=0;i<s.length;i++)k=(k*31+s.charCodeAt(i))|0;return Math.abs(k)%3}
 f.draw=function(){var w=f.clientWidth;if(!w)return;f.innerHTML='';var deep=0,hit=0,frag=document.createDocumentFragment();
  function cell(n,x,cw,d,up,inhit){var m=q&&n[0].toLowerCase().indexOf(q)>=0;if(m&&!inhit&&!up)hit+=n[1];
   var e=document.createElement('div');e.style.left=x+'px';e.style.width=Math.max(cw,1)+'px';e.style.top=d*18+'px';e.className='k'+hash(n[0])+(up?' up':'')+(m?' hit':'');
   if(cw>36)e.textContent=n[0];e.onmouseenter=function(){at.textContent=n[0]+': '+n[1].toLocaleString()+' '+unit+', '+(100*n[1]/data[1]).toFixed(1)+' %'};
   e.onclick=function(){zoom(n)};frag.appendChild(e);if(d>deep)deep=d;return m||inhit}
  function zoom(n){path=[];(function find(a,chain){if(a===n){path=chain;return true}return a[2].some(function(c){return find(c,chain.concat([a]))})})(data,[]);root=n;f.draw()}
  path.forEach(function(n,d){cell(n,0,w,d,true,false)});
  (function walk(n,x,d,inhit){var cw=n[1]/root[1]*w;if(cw<1.5)return;var ih=cell(n,x,cw,d,false,inhit),cx=x;n[2].forEach(function(c){walk(c,cx,d+1,ih);cx+=c[1]/root[1]*w})})(root,0,path.length,false);
  f.appendChild(frag);f.style.height=(deep+1)*18+'px';if(q)at.textContent='"'+q+'": '+(100*hit/root[1]).toFixed(1)+' % of what is shown'};
 inp.oninput=function(){q=inp.value.toLowerCase();f.draw()};reset.onclick=function(){root=data;path=[];f.draw()};f.draw()});
window.addEventListener('resize',function(){$('.flame').forEach(function(f){f.draw()})});

var st=document.getElementById('st');
function age(){var s=Math.round(Date.now()/1000-built);if(live&&s>Math.max(60,4*every)){st.className='st stale';st.textContent='the watcher has stopped: this page is '+s+' s old'}}
age();if(live){var p=document.getElementById('pause');p.onclick=function(){paused=!paused;p.textContent=paused?'resume':'pause'};
 setInterval(function(){age();if(paused||document.hidden)return;try{history.replaceState(null,'','#'+(location.hash.slice(1).split('@')[0]||secs[0].id.slice(2))+'@'+Math.round(scrollY))}catch(e){}location.reload()},every*1000)}
})();
"""


def esc(v):
    return html.escape(str(v))


def fmt(c):
    return f"{c:,.1f}" if isinstance(c, float) else f"{c:,}" if isinstance(c, int) else str(c)


NUMBER = re.compile(r"-?[\d,]+(\.\d+)?( %)?")


def tab(ids, head, rows, cap=40, wide=()):
    """A sortable table; past `cap` rows the rest wait behind a button."""
    if not rows:
        return '<p class="dim">none</p>'
    ids.append(0)
    rows = [[fmt(c) for c in r] for r in rows]
    numeric = [all(NUMBER.fullmatch(r[k]) or r[k] in ("-", "never", "") for r in rows) for k in range(len(head))]
    kind = lambda k: ' class="n"' if numeric[k] else ' class="w"' if head[k] in wide else ""
    return (f'<div class="wrap"><table class="s" id="t{len(ids)}" data-cap="{cap}"><thead><tr>' + "".join(f"<th{kind(k)}>{esc(h)}</th>" for k, h in enumerate(head))
            + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td{kind(k)}>{esc(c)}</td>" for k, c in enumerate(r)) + "</tr>" for r in rows)
            + '</tbody></table></div><button class="more" style="display:none"></button>')


def nice(v):
    if v <= 0:
        return 1
    e = 10 ** len(str(int(v))) / 10 if v >= 1 else 0.1
    for m in (1, 2, 2.5, 5, 10):
        if v <= m * e:
            return m * e
    return v


def chart(title, unit, points, bands=(), xmax=None):
    """One series over seconds as inline SVG: a line on its own axis, the last value named, `bands` shaded."""
    points = [(x, y) for x, y in points if y is not None]
    w, h, l, r, t, b = 560, 150, 52, 92, 24, 20
    pw, ph = w - l - r, h - t - b
    xmax = xmax or max([x for x, _ in points] + [1])
    top = nice(max([y for _, y in points] + [0]))
    X = lambda x: l + x / xmax * pw
    Y = lambda y: t + ph - y / top * ph
    label = lambda v: f"{v:,.0f}" if v == int(v) else f"{v:g}"
    s = [f'<svg viewBox="0 0 {w} {h}" data-p="{esc(json.dumps([[round(x), round(y, 1)] for x, y in points]))}" data-m="{esc(json.dumps(dict(w=w, l=l, pw=pw, x=xmax, u=unit)))}">',
         f'<text class="t" x="{l}" y="14">{esc(title)}</text>']
    for a, z in bands:
        s.append(f'<rect class="b" x="{X(a):.1f}" y="{t}" width="{max(X(z) - X(a), 1):.1f}" height="{ph}"/>')
    for v in (0, top / 2, top):
        s.append(f'<line class="g" x1="{l}" x2="{l + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/><text x="{l - 5}" y="{Y(v) + 4:.1f}" text-anchor="end">{label(v)}</text>')
    for v in (0, xmax / 2, xmax):
        s.append(f'<text x="{X(v):.1f}" y="{h - 5}" text-anchor="middle">{v:,.0f} s</text>')
    if points:
        path = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in points)
        s.append(f'<polygon class="a" points="{X(points[0][0]):.1f},{Y(0):.1f} {path} {X(points[-1][0]):.1f},{Y(0):.1f}"/><polyline class="l" points="{path}"/>')
        x, y = points[-1]
        s.append(f'<line class="x" y1="{t}" y2="{t + ph}"/><circle class="d" cx="{X(x):.1f}" cy="{Y(y):.1f}" r="4"/><text class="v" x="{X(x) + 8:.1f}" y="{Y(y) + 4:.1f}">{label(y)} {esc(unit)}</text>')
    else:
        s.append(f'<text x="{l + pw / 2}" y="{t + ph / 2}" text-anchor="middle">no samples</text>')
    return f'<div class="chart">{"".join(s)}</svg><span class="tip"></span></div>'


def stack(parts, unit, full=None):
    """One total split into at most four named parts: a bar (as long as its share of `full`) and its key."""
    total = sum(v for _, v in parts) or 1
    bar = "".join(f'<i class="c{k + 1}" style="width:{100 * v / (full or total):.2f}%" title="{esc(n)}: {fmt(v)} {esc(unit)}"></i>' for k, (n, v) in enumerate(parts) if v)
    key = "".join(f'<span><i class="c{k + 1}"></i>{esc(n)} {fmt(v)} {esc(unit)} ({100 * v / total:.0f} %)</span>' for k, (n, v) in enumerate(parts))
    return f'<div class="bar">{bar}</div><div class="key">{key}</div>'


def flame_tree(folded):
    root = ["all", 0, {}]
    for k, v in folded.items():
        node = root
        root[1] += v
        for f in k.split(";"):
            node = node[2].setdefault(f, [f[:200], 0, {}])
            node[1] += v
    floor = root[1] / 3000

    def out(n):
        return [n[0], n[1], [out(c) for c in sorted(n[2].values(), key=lambda c: -c[1]) if c[1] >= floor]]

    return out(root)


def flame(ids, folded, unit, said):
    """A profile as a flame graph (root on top; a click zooms) and its top frames and threads."""
    total, threads, leaves, within = tops(folded, False)
    pct = lambda v: f"{100 * v / total:.1f} %"
    ids.append(0)
    src = f"f{len(ids)}"
    data = json.dumps(flame_tree(folded), separators=(",", ":")).replace("</", "<\\/")
    return (f"<p>{esc(said)}: {total:,} {esc(unit)}.</p>"
            f'<div class="fbar"><input placeholder="find a frame" size="24"><button>reset zoom</button><span class="at">click a frame to zoom into it</span></div>'
            f'<div class="flame" data-src="{src}" data-unit="{esc(unit)}"></div><script type="application/json" id="{src}">{data}</script>'
            "<h2>Top functions</h2><p class=\"note\">self: the frame was the innermost one; with callees: it was anywhere in the stack.</p>"
            + tab(ids, ["function", "self", "with callees"], [[k, pct(leaves[k]), pct(v)] for k, v in within.most_common(400)], 30, ("function",))
            + "<h2>Threads</h2>" + tab(ids, ["thread", "share", unit], [[k, pct(v), v] for k, v in threads.most_common(200)], 20))


def owner_rows(text):
    rows = []
    for group in re.split(r"; (?=[a-z])", text):
        m = re.match(r"(.*?) (\d+)(?: of a (\d+) budget)? \((.*)\)$", group)
        if not m:
            continue
        rows.append([m[1], "all", int(m[2]), int(m[3]) if m[3] else "-"])
        for part in m[4].split(", "):
            name, _, v = part.rpartition(" ")
            if re.fullmatch(r"-?\d+", v):
                rows.append([m[1], name, int(v), "-"])
    return rows


def miss(text):
    return f'<p class="miss">{text}</p>'


def page(d):
    """The page's HTML. `d` holds what the caller has; a section without its data says how to get it.

    name, live, every (s between rebuilds), state (one line), facts [(label, value)], usage (usage.tsv rows),
    underused (cores, GPU %), log (log_facts), tail (lines), cpu / off {"folded", "unit", "said"}, mem {"said", "rows"},
    vram (vram()'s result), shaders (shader_tables()'s result), shots (image paths beside the page), and
    how {"cpu", "off", "mem", "vram", "shaders", "usage"}: one line of HTML each for a section with no data."""
    ids, log, how = [], d["log"], d["how"]
    sections = []
    add = lambda key, title, body, has: sections.append((key, title, body, has))

    usage = d.get("usage") or []
    cores_under, gpu_under = d.get("underused", (4, 20))
    xmax = max([r[0] for r in usage] + [t for t, _ in log["fps"]] + [log["end"] or 0, 1])
    step = usage[1][0] - usage[0][0] if len(usage) > 1 else 10
    low = [r[0] for r in usage if r[1] is not None and r[1] < cores_under and r[4] is not None and r[4] < gpu_under]
    bands = []
    for t in low:
        if bands and t - step <= bands[-1][1] + 0.5:
            bands[-1][1] = t
        else:
            bands.append([max(t - step, 0), t])
    body = ["<dl>" + "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in d["facts"] if v not in (None, "")) + "</dl>"]
    charts = []
    if usage:
        charts += [chart("CPU cores in use", "cores", [(r[0], r[1]) for r in usage], bands, xmax), chart("Resident memory", "GB", [(r[0], r[3]) for r in usage], bands, xmax),
                   chart("GPU use", "%", [(r[0], r[4]) for r in usage], bands, xmax), chart("Video memory in use on the card", "MB", [(r[0], r[5]) for r in usage], bands, xmax)]
    if log["fps"]:
        charts.append(chart("Frames presented a second", "fps", log["fps"], bands, xmax))
        charts.append(chart("Frames presented so far", "frames", log["total"], bands, xmax))
    if charts:
        body.append("<h2>Over the run</h2>" + (f'<div class="key"><span><i class="cb"></i>underused: under {cores_under} cores and under {gpu_under} % of the card at once, {step * len(low):.0f} s in all</span></div>' if usage else "")
                    + f'<div class="charts">{"".join(charts)}</div>')
    if not usage:
        body.append(miss(how["usage"]))
    if not log["fps"]:
        body.append(miss("No frames over time yet: the log has no <code>activity</code> lines with times (<code>XCL_ACTIVITY=1</code> writes them to XCL's own log file once the title runs)."))
    if d.get("shots"):
        body.append("<h2>Last screenshots</h2><div class=\"shots\">" + "".join(f'<a href="{esc(s)}"><img loading="lazy" src="{esc(s)}" alt="{esc(s)}"></a>' for s in d["shots"]) + "</div>")
    add("overview", "Overview", "".join(body), True)

    for key, title in (("cpu", "CPU"), ("off", "Off-CPU")):
        p = d.get(key)
        add(key, title, flame(ids, p["folded"], p["unit"], p["said"]) if p else miss(how[key]), bool(p))

    body, m = [], d.get("mem")
    if m and m["rows"]:
        gb = lambda kb: round(kb / 1048576, 2)
        body.append(f"<h2>By kind, from smaps</h2><p>{esc(m['said'])}</p>")
        big = sorted(m["rows"], key=lambda r: -(r["anon"] + r["files"] + r["device"]))[:6]
        full = max(gb(r["anon"] + r["files"] + r["device"] + r["swap"]) for r in big)
        for r in big:
            if r["anon"] + r["files"] + r["device"] < 102400:
                continue
            body.append(f"<p class=\"dim\">process {r['pid']}: {gb(r['anon'] + r['files'] + r['device']):.1f} GB resident</p>" + stack([("heap and anonymous", gb(r["anon"])), ("mapped files", gb(r["files"])), ("device mappings", gb(r["device"])), ("swapped out", gb(r["swap"]))], "GB", full))
        body.append(tab(ids, ["pid", "resident GB", "heap and anonymous GB", "mapped files GB", "device mappings GB", "swapped out GB"],
                        [[str(r["pid"]), gb(r["anon"] + r["files"] + r["device"]), gb(r["anon"]), gb(r["files"]), gb(r["device"]), gb(r["swap"])] for r in m["rows"]]))
    else:
        body.append(miss(how["mem"]))
    if log["owner"]:
        t, text = log["owner"]
        body.append(f"<h2>XCL's own count, by owner (MB)</h2><p>The log's last <code>memory by owner</code> line{'' if t is None else f', at {t:,.0f} s'}.</p>" + tab(ids, ["of", "owner", "MB", "budget MB"], owner_rows(text), 60))
    if usage:
        body.append(f'<h2>Over the run</h2><div class="charts">{chart("Resident memory", "GB", [(r[0], r[3]) for r in usage], (), xmax)}</div>')
    add("mem", "Memory", "".join(body), bool(m and m["rows"]) or bool(log["owner"]))

    v = d.get("vram")
    if v:
        body = [f"<p>{esc(v['summary'])}</p><p class=\"dim\">{esc(v['head'])}</p>"]
        for title, note, head, rows in v["sections"]:
            body.append(f"<h2>{esc(title)}</h2>" + (f'<p class="note">{esc(note)}</p>' if note else "") + tab(ids, head, rows, 25))
    add("vram", "Video memory", "".join(body) if v else miss(how["vram"]), bool(v))

    s = d.get("shaders")
    if s:
        head, by_form, split, notes = s
        total = sum(float(r[2]) for r in by_form[1:])
        body = [f"<p>{esc(head)}</p><h2>GPU time by form</h2>"]
        if len(by_form) > 1:
            parts = [(r[0], float(r[2])) for r in by_form[1:4]] + ([("the other forms", round(total - sum(float(r[2]) for r in by_form[1:4]), 1))] if len(by_form) > 5 else [(r[0], float(r[2])) for r in by_form[4:5]])
            body.append(stack(parts, "ms/frame"))
        body.append(tab(ids, by_form[0], by_form[1:]) + f"<h2>Split wave64 programs ({len(split) - 1})</h2>" + tab(ids, split[0], split[1:], 30) + "".join(f'<p class="note">{esc(n)}</p>' for n in notes))
    add("shaders", "Shaders", "".join(body) if s else miss(how["shaders"]), bool(s))

    body = []
    if log["stages"]:
        rows = [[name, st["points"][-1][1], st["of"], f"{100 * st['points'][-1][1] / st['of']:.1f} %" if st["of"] else "-", st["points"][-1][0], st["moved"], st["workers"] or "-"] for name, st in log["stages"].items()]
        body.append("<h2>Progress</h2><p class=\"note\">after s: the pass's own clock at the stage's last line; last moved: when its count last rose.</p>"
                    + tab(ids, ["stage", "done", "of", "share", "after s", "last moved at s", "workers"], rows)
                    + '<div class="charts">' + "".join(chart(name, "done", st["points"]) for name, st in log["stages"].items()) + "</div>")
    if log["driver"]:
        body.append(f"<h2>The scheduler's report</h2><p>{esc(log['driver'])}</p>")
        m = re.search(r"of (\d+) worker-seconds (\d+) in the driver, (\d+) waiting for memory, (\d+) translating or with nothing left", log["driver"])
        if m:
            body.append(stack([("in the driver", int(m[2])), ("waiting for memory", int(m[3])), ("translating or with nothing left", int(m[4]))], "worker-seconds"))
    if log["said"]:
        body.append("<h2>What the pass said</h2><pre>" + esc("\n".join(dict.fromkeys(log["said"]))) + "</pre>")
    add("pass", "Shader pass", "".join(body) or miss("The log has no <code>Shader preparation:</code> lines: the launch pass did not run, or this is not XCL's log."), bool(body))

    odd = sorted(log["odd"].items(), key=lambda kv: (kv[1][1] != "ERROR", -kv[1][0]))
    body = ["<h2>Warnings and errors</h2>" + (tab(ids, ["level", "times", "first at s", "last at s", "line"], [[e[1], e[0], f"{e[2]:.1f}", f"{e[3]:.1f}", e[4]] for _, e in odd], 30, ("line",))
                                                if odd else '<p class="dim">none with a level in the log read (XCL\'s own log file marks them; its console output does not).</p>'),
            f"<h2>The last {len(d['tail'])} lines</h2><pre>" + esc("\n".join(ln[:400] for ln in d["tail"])) + "</pre>"]
    add("log", "Log", "".join(body), True)

    nav = "".join(f'<a href="#{k}" class="{"" if has else "none"}">{esc(t)}</a>' for k, t, _, has in sections)
    main = "".join(f'<section id="s-{k}">{b}</section>' for k, _, b, _ in sections)
    js = JS.replace("LIVE", "true" if d["live"] else "false").replace("EVERY", str(d.get("every", 10))).replace("BUILT", str(int(time.time())))
    state = esc(d["state"]) + (f" &middot; rebuilt at {time.strftime('%H:%M:%S')}, reloads itself <button id=\"pause\">pause</button>" if d["live"] else f" &middot; built at {time.strftime('%H:%M:%S')}")
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{esc(d["name"])}</title><style>{CSS}</style></head><body>'
            f'<header><h1>{esc(d["name"])}</h1><span class="st" id="st">{state}</span><nav>{nav}</nav></header><main>{main}</main><script>{js}</script></body></html>\n')


def write_page(path, d):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(page(d))
    os.replace(tmp, path)
