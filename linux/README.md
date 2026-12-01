# XCL on Linux: the stack

The branch that gets XCL furthest on Linux (Wine + vkd3d-proton): `main` plus the open pull requests Linux needs.
The stack's aim was to run on stock vkd3d-proton: `master` `71cae091` (2026-11-25) with its own dxil-spirv `b540c8a2`, no
patch, with every fix in XCL. This play branch now builds its own vkd3d-proton from that commit with patches (see
"The branch's own vkd3d-proton"). It moves as pull requests merge or new ones help. Measured on NVIDIA (RTX 4060 Ti 16 GB, driver
615.71.09); AMD / RADV not tested.

Updated 2026-11-30: a fix for the driver blobs of vkd3d-proton's `pipeline_library_app_cache` (#3556), what to set on
NVIDIA and why ("NVIDIA: the driver's cache"), and two tools ("What is sent to the driver").

## What it is

`main` `b49be18` with these pull requests merged, in this order, at these heads. #2477 (with #867) sits on `main` `f9a0cb80`,
so its merge brings `main` up to `f9a0cb80`.
`main` `753e8b1a` (2026-11-27, with #3057) is merged on top. Run its launch pass with `XCL_PREPARE_WORKERS=8` until #3085 is in a run here.
`main` `10d27297` (2026-11-28, with #2959, #2872, #3085, #3086 and #1809) is merged on top of that. #2959 replaced the chained
`ExecuteIndirect` of #2404 and #2633 and the allocator reclaim of #2707, so those three leave the table. A split
program's `ExecuteIndirect` now runs its pieces only once its indirect set (pieces and whole form on the CBV root, built on
one background thread) is ready; until then it runs the whole form, built on the title's thread (#2404 ran the pieces
without it). #751's commit has been in `main` since #2844 (`fa671a2f`), so it leaves the table too.
`main` `53e85fb1` (2026-11-29, with #3203: `nvidia-dev` merged into `main`) is merged on top of that. `main` now has
#1599, #2082, #1803 and #3090, and its own forms of #688 (`3842807a`), #3091 (`7e242379`) and the stack's
multidimensional-groups commit (`daae0330`, the change of #3189), so those leave the table. It has #684's
`CopyFromSubresource` argument fix in its own form (`adccb7d8`); #684's destination guard stays. It has an earlier
copy of #2229 (`41f1a85a`); the stack keeps #2229's head over it. #1520 (test only) is merged after it.
`main` `9335bc0d` (2026-11-30, with #3154 at `43902aa2`, #1082, #2694, #1192 and #1322) is merged on top of that, so
#3154 leaves the table, and #2070's new head (`86e96d09`, every offline build thread on the workers' stack) after it.
#867 and #2477 were closed by their author on 2026-11-29 ("anyone is welcome to rebase and reuse these commits"); the
stack keeps carrying them.
`main` `8ccca2a4` (2026-11-30) is merged on top of that. #3492 is our carry of #867 and #2477 onto `main`, the same
changes as here in one commit.
`main` `f97120dc` (2026-11-30, with #2753) is merged on top of that, so #2753 leaves the table; `main`'s rewritten
late-release seal keeps its raw fence.
`main` `1183cd43` (2026-11-30, with #2070) is merged on top of that, so #2070 leaves the table.
`main` `d52ff48c` (2026-11-30, with #3500) is merged on top of that. Its flat scalar reads conflicted with #2229: a load
that may read the code's constant data (`code_loads`) keeps the window path and #2229's replacement, the others take
`main`'s flat read. `main`'s new test `gpu_smem_flat_descriptor_windows_and_limits` ends in a GPU fence timeout here, on
`main` alone too (2 of 2), and the tests that run after it in the same process then time out as well.
`main` `d0832e61` (2026-11-30, with #1355, #1540, #2955, #1221, #3513, #1230, #1194, #235, #3485 and #3458) is merged on top of that, without conflicts.

| Pull request | Head | What it does on Linux |
|---|---|---|
| #684 | `e56dbc3f` | fixes the #662 crash in `xg::copy_from` |
| #1860 | `f404cfe9` | dxil-spirv crashing on XCL's direct DXIL |
| #2229 | `98a629a3` | the constant data that left the world flat grey |
| #1975 | `72960386` | (with #2229 and #1803, now in `main`) the world in place of grey (its mesh barrier guard is left out: `main`'s wider one, 2ca91276, covers it) |
| #2551 | `3567b2ef` | XCL's pipeline blob cache (the precompile builds every split program's whole form; `main` builds it only for those an earlier run used through `ExecuteIndirect`) |
| #1368 | `92ef1316` | pipelines built with `NodeMask` 0, so vkd3d-proton takes the offline pass's blobs (#2453) |
| #2762 | `496ef578` | one texture per view-by-address, not one per padding pattern (#2743) |
| #2864 | `68cce725` | `XCL_DSTORAGE_CACHE`, an opt-in cache for DirectStorage reads |
| #1479 | `70364190` | under Wine the final `report.json` is written at the title's exit (#1461) |
| (ours) `arch/window-title-commit` | `ad88ffc6` | the build's commit in XCL's window title, log and `report.json`; not a pull request yet |
| #867 (closed; now #3492) | `021b2c33` | keeps vkd3d-proton's native vtables and wraps the title's fences (#175) |
| #2477 (closed; now #3492) | `5225ddcb` | patches the assert-checked vtables in place under Wine (#175) |
| #794 | `bee31d56` | hides the title's own 1920x1080 window, which Wine does not cloak (it showed white behind XCL's) |
| #1462 | `813615c9` | the e2e title's cloak check accepts that hidden window |
| (ours) | `c49ab7c9` | compute programs with scratch get direct DXIL again past `main`'s DispatchX prologue (offered on #3154) |
| #3506 (ours) | `157fd72c` | the launch pass's workers list the cache folder once for old receipts: under Wine each of 529 missing names listed its 145,872 files (about 80 s before the first record) |
| #3507 (ours) | `8244a3ba` | the driver blob cache answers a missing name from a listing kept in memory: under Wine each missing `gfx-*.pso` listed the folder's 79,155 files (84 s of `getdents64` in 20 s of the title, 0.04 s with it) |
| #3556 (ours, draft) | `9548353d` | under Wine a pipeline loaded from its driver blob keeps that blob: with `VKD3D_CONFIG=pipeline_library_app_cache` the offline pass wrote a 112-byte blob over each full one it loaded (145 of 145 on a slice), and the pass after that compiled them all again |
| #3092 | `d40a1540` | a 2 MiB grain for allocator page size two (cherry-picked from its `nvidia-dev` branch, with `nvidia-dev`'s `Uma::block_len` for its test) |
| #1520 | `6159773d` | test only: four list_x barrier tests stop leaking imported heap resource references (a RADV suite poison) |

Merge conflicts were resolved by keeping both sides, except where `main` already does what the pull request did; see each merge commit.

## The branch's own vkd3d-proton

This branch builds its own vkd3d-proton (and with it dxil-spirv) instead of running a stock one. The source is the
submodule `third_party/vkd3d-proton` (`71cae091`, its own submodules as it pins them); our changes are the patch files in
`linux/vkd3d/`, applied in the order `linux/vkd3d/series` lists them. Each patch says in its first three lines what it
does, why, and how it was verified.

```
git submodule update --init --recursive
linux/build-vkd3d.sh [kit dir]      # default ../../xcl-deps/kits/next
```

The script exports the submodule to a clean tree (`xcl-deps/src/next-vkd3d`), applies the series (it stops at the first
patch that does not apply), builds with mingw-w64 and meson as vkd3d-proton's own release script does, and installs
`x64/d3d12.dll` and `x64/d3d12core.dll` with a `KIT.md` naming the base commit and each applied patch. Needs
`x86_64-w64-mingw32-gcc`, `meson`, `ninja`, `glslang` and `rsync`. To use the build, put the two DLLs in the prefix's
`system32` (with `d3d12,d3d12core=n` in `WINEDLLOVERRIDES`), or beside `xcl.exe`. The build stamp follows the base and the patches, so vkd3d-proton's disk cache from another
build is refused once and then rebuilt.

| Patch | What it does | Turned on by |
|---|---|---|
| `0001-accept-replaced-vtables` | objects whose vtable XCL replaced are accepted (no assert, no refused list or allocator) | always |
| `0002-command-pool-release-switch` | a command pool gives its memory back to the driver at every reset | `VKD3D_COMMAND_POOL_RELEASE=1` |
| `0003-placed-heap-mapping` | a heap's CPU mapping at an address XCL names (`VK_EXT_map_memory_placed`) | XCL's `XCL_UMA_PLACED=1` |
| `0004-spirv-blob-for-compute` | a compute shader blob with the `XSPV` header is used as SPIR-V, without dxil-spirv | a blob with that header |
| `0005-compute-pipeline-timing` | one line per compute pipeline: time in dxil-spirv and in the driver's compile | `VKD3D_PIPELINE_TIMING=<file>` |
| `0006-memory-log` | one line per device memory allocation and free, per heap and resource with the memory it got, per sparse bind range and per `SetName`; the driver's usage per heap once a second | `VKD3D_MEMORY_LOG=<file>` |

`XCL_UMA_PLACED=1` makes each coherent unified-memory window a driver heap mapped over the window itself
(`uma_driver.rs`, `remake_placed`), where `XCL_UMA_DRIVER=custom` has to release the window and hope the driver maps
into the hole, which it never did under Wine. Two limits. Wine 11.21 hides `VK_EXT_map_memory_placed` from
Windows code and passes the placed flag and address to the driver unchanged in a 64-bit process
(`dlls/win32u/vulkan.c`, `win32u_vkMapMemory2KHR`), so the feature is used without being enabled; it worked on NVIDIA
615.71.09. And a placed window is not write-watched: Wine's write watch (userfaultfd) does not follow a driver mapping,
in a probe `GetWriteWatch` on a placed mapping named 16 pages after 2 were written (a system-memory type) and none (a device-local type).

The `XSPV` blob: 32 bytes (`"XSPV"`, version 1, header size, SPIR-V size as `u32`; the workgroup size as three
`u16`, one `u16` zero; minimum, maximum and preferred wave size as `u8`, zero to 32 bytes), then the SPIR-V, which must
use the bindings vkd3d-proton gives the pipeline's root signature on that device. XCL has no SPIR-V writer; the test
`gpu_a_spirv_blob_runs_as_the_dxil_it_was_converted_from` feeds it one shader converted by hand.

Title runs on the kit with all five patches (`kits/next`), RTX 4070 12 GB, this tree, `XCL_PREPARE=0
XCL_DIRECT_DXIL=1 XCL_PSO_DISK_CACHE=1 XCL_PREPARE_WORKERS=8 VKD3D_CONFIG=ignore_shared_fence`, the first-run screens
completed once, 1 run each:

| Kit and switch | Result |
|---|---|
| `stock-master` (control) | first `#101` at 93.6 s, the device removed at 103.2 s (`0x887a0005`), 2 NVIDIA kernel messages |
| `next` | 1,763 frames, first `#101` at 80.1 s, the device removed at 163.2 s, no NVIDIA kernel message |
| `next`, `VKD3D_COMMAND_POOL_RELEASE=1` | 1,824 frames, first `#101` at 91.5 s, ran its 240 s, no device removal, exit 0, 1 NVIDIA kernel message |
| `next`, `XCL_UMA_PLACED=1` | the 4,095 MB window placed at `0xb00000000` in 441 ms; 1,389 frames, then the process ended with status 3 at 84.4 s, before `#101`, at about 48 GB resident |

With the launch pass on (no `XCL_PREPARE=0`) a first run on a new kit spent all its time in that pass: 23,992 of 26,503
records after 499 s, no frame.

### Where the memory is

Two switches and a report say, per object, what is on the card and what is in system memory:

- `VKD3D_MEMORY_LOG=<file>` (patch `0006`): own vkd3d-proton writes `<file>.<process id>`: `mem+`/`mem-` for each
  `vkAllocateMemory`/`vkFreeMemory` (memory type and heap index: on NVIDIA heap 0 is the card, heap 1 system memory),
  `heap+`/`res+` for each D3D12 heap and resource with its pointer, description, heap properties and the memory it
  got (`chunk=1`: a piece of vkd3d-proton's allocator), `bind`/`unbind` for each sparse range, `name` for each
  `SetName`, `own` for vkd3d-proton's own allocations, and `budget` once a second (`VK_EXT_memory_budget`: usage,
  budget and size of each heap). `VK_EXT_device_memory_report` is not used: Wine 11.21 does not support it.
- `XCL_MEM_MAP=<seconds>`: XCL writes `logs/mem_map_<n>.tsv` every that many seconds, when its report is written at
  the start and when the run ends: a row per resource it knows (`crates/xcl/src/hle/d3d12x/mem_map.rs`) with the same
  D3D12 pointer, what it is to the title, the bytes XCL counts for it and how it was used since the table before.
- The two are joined by that pointer: a resource's placement (card or system RAM) comes from the log, what it is from
  the table. Set both in the environment XCL starts in, e.g. `XCL_MEM_MAP=10` and
  `VKD3D_MEMORY_LOG=Z:\<a folder>\vkd3d-memory.log`; vkd3d-proton writes one `<file>.<process id>` per process.

### The profiler page

`linux/prof` puts what a run can say about itself on one page for the browser: one local HTML file, nothing loaded
from anywhere, light and dark, sortable tables. Python 3.12 or newer, standard library only (run here with 3.12 and 3.14).
Each part is optional, and a tab without its data says which switch gives it:

| Tab | From | Switch on |
|---|---|---|
| Overview: frames a second over the run | `logs/xcl.log` | `XCL_ACTIVITY=1` |
| Overview: cores, memory, GPU use, video memory over the run | `/proc`, `nvidia-smi` | `linux/prof --watch` |
| CPU: flame graph, top functions | `perf` | `--cpu <s>` or `--watch` |
| Off-CPU: where threads sleep | `bpftrace` through `sudo -n` | `--off <s>` |
| Memory: each process by kind; XCL's memory by owner | smaps, the log | `--watch` |
| Video memory: per object, on the card or in system memory | `logs/mem_map_*.tsv`, the allocation log | `XCL_MEM_MAP=10`; `VKD3D_MEMORY_LOG=Z:\<a folder>\vkd3d-memory.log` on the kit `linux/build-vkd3d.sh` builds |
| Shaders: GPU time by form, the split wave64 programs ranked | the log | `XCL_GPU_TIMES=3,120`; `XCL_EXCHANGE_COUNTS=1` adds exchanges and spins |
| Shader pass: progress, the line on its driver compiles | the log | nothing |
| Log: warnings and errors counted, the last 200 lines | the log | nothing |

```
linux/prof --logs-dir <XCL's logs folder>              # the page once, after or during a run: xcl-prof.html
linux/prof --logs-dir <XCL's logs folder> --watch      # while XCL runs: sampled and rebuilt every few seconds
x86_64-w64-mingw32-nm -C --defined-only target/x86_64-pc-windows-gnu/release/xcl.exe > xcl.syms
linux/prof --logs-dir <logs folder> --syms xcl.syms --cpu 20      # 20 s of CPU samples with XCL's frames named
```

`--watch` takes every process named `xcl.exe` (the title and the launch pass's workers; `--pid` picks), and its page
reloads itself and keeps its tab and place; when the processes are gone the last build stays. `--log <file>` reads
one log without a logs folder, `--memory-log <file>` an allocation log kept elsewhere, `--out` names the page;
`linux/prof --help` has the rest. Without `perf`, `bpftrace`, `sudo` or `nvidia-smi` that tab says so and the others
work. Frames in Windows modules other than `xcl.exe` stay addresses: Wine maps them without a file name.
The page holds the names and paths in your logs: it is for your own machine.

### Finding a GPU hang

vkd3d-proton can say which commands the GPU had begun and not finished when the device was lost (breadcrumbs, on
NVIDIA through `VK_NV_device_diagnostic_checkpoints`). It needs a trace build and patch `0007`, because XCL stops the
title as soon as the device reads as removed:

```
VKD3D_MESON_ARGS=-Denable_trace=true linux/build-vkd3d.sh <kit dir>
# run with VKD3D_CONFIG=...,breadcrumbs (or breadcrumbs_sync) and VKD3D_LOG_FILE=<file>, then
linux/crumbs.py <vkd3d-proton log> <xcl.log>
```

With `breadcrumbs` in `VKD3D_CONFIG` XCL logs each compute record's hash as vkd3d-proton prints it (FNV-1 of the DXIL),
and `crumbs.py` puts the record beside each hash in the report's crash region. Graphics and mesh pipelines are not
covered. Three things the runs of 2026-11-30 showed (RTX 4060 Ti, driver 615.71.09):

- With breadcrumbs on, vkd3d-proton itself calls the device lost when a fence wait takes 5 s (`VK_TIMEOUT`,
  `vkd3d_wait_for_gpu_timeline_semaphore`). A world frame takes seconds with a checkpoint after every command, so a
  run can end this way with no Xid. That report is usable: one run named an `ExecuteIndirect` of one compute record.
- After a real Xid 109 the driver returned two checkpoints for each of the five queues, both the end marker of one
  list (2 runs with `0008`; without it the report was empty, 1 run). No command of a command list was pending, so
  breadcrumbs did not name the hanging work.
- `XCL_GPU_PROFILE=1` did: it runs a queue's operations one after the other and logs `RUNNING for N ms and not
  finished` with the record and the size. In one run that ended in Xid 109 it named a draw of 36 vertices x 2
  instances that had run for 3 s.

### Following a shader through the log

`XCL_PSO_TRACE=1` (off by default; off, it costs one cached flag check) logs each program and pipeline from the
cache lookup to the driver's answer, in the title's process and in the launch pass's worker processes. A line a worker
writes reaches `xcl.log` as `Shader preparation: worker N: <its line>` (its own `Shader preparation: ` dropped). Every
line is with the system when its write returns (the log file has no buffer, and the parent writes a worker's line
when it reads it), so a process that is killed leaves every line it wrote: a start with no finish is what the driver
or DXC was on.

`RECORD` is the console program's hash (fnv64 of its shader container: what `xcl shaders --measure-pso` and
`--export-hlsl --record-hash` take, and what the title's `[SHADER]` and `record` fields give). `NAME` is the
pipeline's driver-blob file: `<fnv64 of its DXIL>-<DXIL bytes, hex>-<flags>[-<samplers' hash>-<count>].pso`
(`.chain.pso`, `.indirect-chain.pso` for the pieces of a split program). `STAGE` is `compute`, `vertex`, `pixel` or
`mesh`.

| Line | Written when | Fields |
|---|---|---|
| `[SHADER] STAGE RECORD from the translated cache: N B DXIL` | its DXIL is read from the translated cache (once a process) | DXIL bytes |
| `[SHADER] STAGE RECORD not in the translated cache: WHY` | before it is translated | `absent`; `absent: nothing is cached under this build's identity ID` (the translator or its switches changed, or a first run); `its entry does not match (another build's, or damaged)` |
| `[SHADER] STAGE RECORD: its translation failed before (a cached error)` | an earlier translation's error is on disk | |
| `[SHADER] STAGE RECORD translated: wave64, FORM, N B console code, [x, y, z] threads a group, M B DXIL, a chain of K pieces: [..] B, the halves meet at H places` | the direct translator made it | wave size; `FORM`: `whole waves`, `split`, `lone halves`, `folded`, `lane loop`, `per lane`; threads (compute) and chain (a split program) only when they apply |
| `[SHADER] direct DXIL fallback stage=PS reason="..." ...` | the direct translator refused it (logged without the trace too; no record) | |
| `[SHADER] STAGE RECORD to DXC: N B HLSL, the direct translator refused it: REASON` | its HLSL goes to DXC | HLSL bytes; the reason when the direct translator refused it first |
| `[SHADER] STAGE RECORD translated: HLSL, N B HLSL, M B DXIL, DXC K ms, from its cache` | DXC is back | `from its cache` when DXC's cache had it; `RECORD: DXC failed after K ms` when it failed |
| `D3D12.X: driver compile start #S: KIND PSO, N B DXIL, record RECORD, driver blob supplied` | the title (or a graphics worker) hands a pipeline to the driver | `#S` counts the process's compiles; `KIND`: `compute`, `compute retry` (the blob handed over was refused), `graphics`, `MS`, ...; `supplied` or `absent`; a graphics one adds the VS, PS and gate milliseconds before it |
| `D3D12.X: driver compile finish #S: KIND PSO, N B DXIL, M ms` | the driver is back | milliseconds in the driver; the gate it waited at, for a huge one |
| `D3D12.X: driver blob written: N B, NAME` | the title keeps a pipeline's driver blob on disk | the line follows that pipeline's finish on the same thread |
| `Shader preparation: driver compile start: compute PSO NAME, N B DXIL, record RECORD, driver blob absent` | the launch pass hands a compute pipeline to the driver | `absent` or `N B supplied` |
| `Shader preparation: driver compile finish: compute PSO NAME, N B DXIL, record RECORD, M ms, made` | the driver is back | `made` or `refused: ERROR` |
| `Shader preparation: driver gave back for compute PSO NAME: ...` | after the finish | `the blob handed over was used`, `a new blob of N B`, `no blob`, `nothing: refused` |
| `Shader preparation: driver blob of compute PSO NAME: written` | after that | or `not written: WHY` |
| `Shader preparation: driver blob of compute PSO NAME, record RECORD verified by an earlier pass: not built` | the blob on disk was checked with this driver before: no compile | |
| `pipeline library had KIND PSO NAME` | a pipeline is taken from a pipeline library: no compile | `compute` or `graphics` |

The pipeline the driver is stuck on, and what it is:

```
grep -E "driver compile (start|finish)" xcl.log | tail -20   # the last compiles: a start with no finish after it
linux/psotrace xcl.log                                        # "unfinished": every start without its finish, with its record
grep <record> xcl.log                                         # that program: its translation (form, sizes), caches, compiles
```

`linux/psotrace <log>` (Python 3.12 or newer) reads `xcl.log` or the console output and prints the records translated
by form with their DXIL sizes, the pipelines handed to the driver with their milliseconds and the slowest ten, the
starts without a finish (driver and DXC), the refused pipelines, and the driver blobs handed over, written and taken
from a library. A program translated by an earlier run has only its cache line here: `XCL_TRANSLATED_CACHE=0`
translates every program again, with its line. Not covered: the HLSL-path compiles of a geometry shader's compute
pass, and `MS PSO` compiles carry no record.

### Where the memory is

Two switches and a report say, per object, what is on the card and what is in system memory:

- `VKD3D_MEMORY_LOG=<file>` (patch `0006`): own vkd3d-proton writes `<file>.<process id>`: `mem+`/`mem-` for each
  `vkAllocateMemory`/`vkFreeMemory` (memory type and heap index: on NVIDIA heap 0 is the card, heap 1 system memory),
  `heap+`/`res+` for each D3D12 heap and resource with its pointer, description, heap properties and the memory it
  got (`chunk=1`: a piece of vkd3d-proton's allocator), `bind`/`unbind` for each sparse range, `name` for each
  `SetName`, `own` for vkd3d-proton's own allocations, and `budget` once a second (`VK_EXT_memory_budget`: usage,
  budget and size of each heap). `VK_EXT_device_memory_report` is not used: Wine 11.21 does not support it.
- `XCL_MEM_MAP=<seconds>`: XCL writes `logs/mem_map_<n>.tsv` every that many seconds, when its report is written at
  the start and when the run ends: a row per resource it knows (`crates/xcl/src/hle/d3d12x/mem_map.rs`) with the same
  D3D12 pointer, what it is to the title, the bytes XCL counts for it and how it was used since the table before.
- `harness/prof <run> --vram` (the bench folder's tool, not in this repository) joins the two by pointer.

```
gta6h --bench b start --tree <this tree> --seconds 240 --env GTA6_VKD3D=<kit dir> --env XCL_MEM_MAP=10 \
    --env VKD3D_MEMORY_LOG=Z:<the bench's logs folder>/vkd3d-memory.log …
harness/prof <run folder> --vram [--cold 30] [--tsv joined.tsv]
```

### Following a shader through the log

`XCL_PSO_TRACE=1` (off by default; off, it costs one cached flag check) logs each program and pipeline from the
cache lookup to the driver's answer, in the title's process and in the launch pass's worker processes. A line a worker
writes reaches `xcl.log` as `Shader preparation: worker N: <its line>` (its own `Shader preparation: ` dropped). Every
line is with the system when its write returns (the log file has no buffer, and the parent writes a worker's line
when it reads it), so a process that is killed leaves every line it wrote: a start with no finish is what the driver
or DXC was on.

`RECORD` is the console program's hash (fnv64 of its shader container: what `xcl shaders --measure-pso` and
`--export-hlsl --record-hash` take, and what the title's `[SHADER]` and `record` fields give). `NAME` is the
pipeline's driver-blob file: `<fnv64 of its DXIL>-<DXIL bytes, hex>-<flags>[-<samplers' hash>-<count>].pso`
(`.chain.pso`, `.indirect-chain.pso` for the pieces of a split program). `STAGE` is `compute`, `vertex`, `pixel` or
`mesh`.

| Line | Written when | Fields |
|---|---|---|
| `[SHADER] STAGE RECORD from the translated cache: N B DXIL` | its DXIL is read from the translated cache (once a process) | DXIL bytes |
| `[SHADER] STAGE RECORD not in the translated cache: WHY` | before it is translated | `absent`; `absent: nothing is cached under this build's identity ID` (the translator or its switches changed, or a first run); `its entry does not match (another build's, or damaged)` |
| `[SHADER] STAGE RECORD: its translation failed before (a cached error)` | an earlier translation's error is on disk | |
| `[SHADER] STAGE RECORD translated: wave64, FORM, N B console code, [x, y, z] threads a group, M B DXIL, a chain of K pieces: [..] B, the halves meet at H places` | the direct translator made it | wave size; `FORM`: `whole waves`, `split`, `lone halves`, `folded`, `lane loop`, `per lane`; threads (compute) and chain (a split program) only when they apply |
| `[SHADER] direct DXIL fallback stage=PS reason="..." ...` | the direct translator refused it (logged without the trace too; no record) | |
| `[SHADER] STAGE RECORD to DXC: N B HLSL, the direct translator refused it: REASON` | its HLSL goes to DXC | HLSL bytes; the reason when the direct translator refused it first |
| `[SHADER] STAGE RECORD translated: HLSL, N B HLSL, M B DXIL, DXC K ms, from its cache` | DXC is back | `from its cache` when DXC's cache had it; `RECORD: DXC failed after K ms` when it failed |
| `D3D12.X: driver compile start #S: KIND PSO, N B DXIL, record RECORD, driver blob supplied` | the title (or a graphics worker) hands a pipeline to the driver | `#S` counts the process's compiles; `KIND`: `compute`, `compute retry` (the blob handed over was refused), `graphics`, `MS`, ...; `supplied` or `absent`; a graphics one adds the VS, PS and gate milliseconds before it |
| `D3D12.X: driver compile finish #S: KIND PSO, N B DXIL, M ms` | the driver is back | milliseconds in the driver; the gate it waited at, for a huge one |
| `D3D12.X: driver blob written: N B, NAME` | the title keeps a pipeline's driver blob on disk | the line follows that pipeline's finish on the same thread |
| `Shader preparation: driver compile start: compute PSO NAME, N B DXIL, record RECORD, driver blob absent` | the launch pass hands a compute pipeline to the driver | `absent` or `N B supplied` |
| `Shader preparation: driver compile finish: compute PSO NAME, N B DXIL, record RECORD, M ms, made` | the driver is back | `made` or `refused: ERROR` |
| `Shader preparation: driver gave back for compute PSO NAME: ...` | after the finish | `the blob handed over was used`, `a new blob of N B`, `no blob`, `nothing: refused` |
| `Shader preparation: driver blob of compute PSO NAME: written` | after that | or `not written: WHY` |
| `Shader preparation: driver blob of compute PSO NAME, record RECORD verified by an earlier pass: not built` | the blob on disk was checked with this driver before: no compile | |
| `pipeline library had KIND PSO NAME` | a pipeline is taken from a pipeline library: no compile | `compute` or `graphics` |

The pipeline the driver is stuck on, and what it is:

```
grep -E "driver compile (start|finish)" xcl.log | tail -20   # the last compiles: a start with no finish after it
linux/psotrace xcl.log                                        # "unfinished": every start without its finish, with its record
grep <record> xcl.log                                         # that program: its translation (form, sizes), caches, compiles
```

`linux/psotrace <log>` (Python 3.12 or newer) reads `xcl.log` or the console output and prints the records translated
by form with their DXIL sizes, the pipelines handed to the driver with their milliseconds and the slowest ten, the
starts without a finish (driver and DXC), the refused pipelines, and the driver blobs handed over, written and taken
from a library. A program translated by an earlier run has only its cache line here: `XCL_TRANSLATED_CACHE=0`
translates every program again, with its line. Not covered: the HLSL-path compiles of a geometry shader's compute
pass, and `MS PSO` compiles carry no record.

### What a direct SPIR-V path could save

Measured with `0005` on `kits/next`, RTX 4070, 2026-11-30: XCL's offline pass (`xcl shaders <package> --precompile
--only cs --pipelines`, `XCL_DIRECT_DXIL=1`, 8 DXC threads, `XCL_PSO_DISK_CACHE=0`) over every eighth record of the
package (`XCL_PRECOMPILE_SLICE=0/8`): 336 compute programs, 1,210 pipelines, 136.8 MB of DXIL, 657.9 MB of SPIR-V. The
DXIL was made beforehand. Each number is time inside the call, summed over the threads, with about 16 calls in
flight, so it is an upper bound for each side; 1 pass per row.

| vkd3d-proton's cache | Driver's disk cache (`__GL_SHADER_DISK_CACHE_PATH`) | Pass | dxil-spirv | `vkCreateComputePipelines` | dxil-spirv's share |
|---|---|---|---|---|---|
| empty | empty | 221 s | 46.9 s | 3,559 s | 1.3 % |
| from the row above | empty | 250 s | 53.7 s | 4,042 s | 1.3 % |
| empty | a copy of the first row's | 212 s | 42.5 s | 3,083 s | 1.4 % |
| both the first row's own folders, again | | 198 s | 70.6 s | 3,482 s | 2.0 % |

- dxil-spirv: median 15 ms a pipeline, 90 % under 87 ms, the slowest 2.3 s. The driver: median 785 ms, 90 % under 8.7 s,
  the slowest 148 s. The 101 pipelines of 256 KB of DXIL and more took 61 % of the driver's time.
- vkd3d-proton's cache held 231 KB for the 1,210 pipelines: on this driver it keeps shader module identifiers, not
  SPIR-V. With the driver's cache empty every pipeline was converted and compiled again. In the last row 678 pipelines
  came back from their identifier (no conversion, 44 s in the driver summed) and 532 were converted and compiled again;
  why those missed was not found.
- So the most a direct RDNA2-to-SPIR-V path could take off is the dxil-spirv column: 43-71 s summed for an eighth of
  the package, by that about 6-9 minutes of thread time for all of it, under 2 % of the time the pipelines cost, and
  nothing for a pipeline the driver still has. It could save more only if its SPIR-V compiled faster in the driver than
  dxil-spirv's, which nothing here measures.

## vkd3d-proton

Not there yet: the results below were measured on vkd3d-proton `v3.1-90-g30b0eb9b` with three local patches.
Each one is being replaced by a change in XCL:

| Patch | What it covers | Replaced by |
|---|---|---|
| relaxed vtable checks | vkd3d-proton refuses objects whose vtable XCL replaced (#175) | #867 + #2477, merged here: on stock `master` no refusal or assertion |
| command pools release at `Reset` | without it the title ran out of RAM at about 2 minutes (#2404); 48.9 GB by 130 s on this stack | an XCL change, being measured |
| a local dxil-spirv patch | programs dxil-spirv crashed on | `master`'s dxil-spirv `b540c8a2` converts all of XCL's direct programs; v3.1's (`8b48f0e0`) crashes on most of them |

## Running it

`VKD3D_CONFIG=ignore_shared_fence` (the title's shared fences never complete under Wine) and
`XCL_DIRECT_DXIL=1 XCL_HUGE_PSO_WANTED_CONCURRENCY=6 XCL_DXC_THREADS=4 XCL_PSO_DISK_CACHE=1`. `XCL_PREPARE=0` leaves out
the launch pass `main` runs by default since #2555; the runs below had none.
Warm the driver's shader cache first (an offline `xcl shaders --precompile --only cs --pipelines` pass): on a
cold cache the title spends minutes with no picture while the driver builds pipelines.

## NVIDIA: the driver's cache

Measured on 2026-11-30 with driver 615.71.09 (RTX 4070 12 GB and RTX 4060 Ti 16 GB). The title runs below were made
on a newer test tree of ours with a patched vkd3d-proton, not on this branch. A "slice" is the offline pass over
1/64 of the title's compute programs (`XCL_PRECOMPILE_SLICE=0/64`). A "large" compile is one XCL logs a `driver compile finish` line for.

**What the driver does**

- It keeps one disk-cache file per process, and a process reads only its own. With `linux/pcache` (below): an entry
  in one process's file was not found by a process holding another file (10.1 s again), and was found by the next
  process running alone (4 ms); 1 run each. The launch pass builds in worker processes (16 here), so the title finds
  almost none of their driver work.
- Pipeline cache data handed over by the application is reused by another process (10.1 s, then 4 ms; 1 run), as long
  as the pipeline layout is the same: one more unused binding and it compiled again (10.0 s; 1 run).

**What to set**

- **`XCL_PREPARE=0`**, unless the blobs below are on. Two title runs with the launch pass and two without it, each
  pair on a driver cache folder that held no file of the title's (the first pair's held an offline pass's 2.1 GB):
  large compiles that took under 0.3 s in the title were 25 % then 83 % with the pass and 26 % then 80 % without.
  The share was the same with and without it.
- **One driver cache folder per build** (`__GL_SHADER_DISK_CACHE_PATH`). The same build had 90 % of its large
  compiles under 0.3 s and 6 draws skipped beside 283,175 drawn in one run, and 38 % and 19,594 beside 83,798 in a
  later one (each at XCL's last counter line, 1 run each), after other builds had filled the same folder to 18.7 GB
  of the 20 GB limit set then. That they pushed its entries out is our reading.
- **`VKD3D_CONFIG=pipeline_library_app_cache,no_descriptor_heap`** (beside `ignore_shared_fence`) to carry builds
  from the launch pass to the title in XCL's own driver blobs. With `pipeline_library_app_cache` vkd3d-proton's
  blobs hold the SPIR-V and the driver's cache data; without it they were 112 bytes here. With its descriptor-heap
  path, the default here, 29 of 117 compute pipelines of a slice that took over 1 s took over 0.3 s again from
  their blobs in a new process, the same 29 on each of 3 loads; with `no_descriptor_heap` all 114 were reused
  (446 s in the driver, then 1.7 s; 1 pair of passes). In the title, large compute compiles with a blob supplied
  took under 0.3 s in 173 of 176 and 178 of 181 (2 runs), against 63 of 116 with the heap path (1 run, with the
  driver's disk cache on and warm; the other two with it off, and on in a fresh folder). It needs the fix above
  (#3556), or the next pass that loads the blobs stores short ones over them. Not confirmed: why the heap path
  fails (the pipeline embeds its static samplers, one with a pointer in it; that the driver's key takes the pointer
  in is our reading), and what `no_descriptor_heap` costs when drawing. Mesh and graphics pipelines mostly had no
  blob in those runs.
- **Wine's Wayland driver, not XWayland** (start Wine with `DISPLAY` unset) against tearing. Through XWayland the
  picture tore, at times with half or a quarter of it black (NVIDIA 615.71.09, KDE Wayland); with the Wayland driver
  it did not, 2 of 2 watched runs. `VKD3D_SWAPCHAIN_PRESENT_MODE=MAILBOX` and `XCL_PRESENT_SYNC=1` made no
  difference under XWayland (1 watched run each).

**Where it stops.** None of this gets the title further yet: the 7 runs of these tests that ended by themselves stopped on XCL's queue watchdog at frames 1,340–1,580, each with draws skipped (an eighth was still running at frame 1,610 when its time ended). 3 runs in a row on one driver cache folder, the 2nd to 4th title runs on it, each logged an NVIDIA Xid 109 (GPU hang) in their last 11 s, at frames 1,430–1,730; the first of them also hit the queue watchdog and still skipped draws.

### What is sent to the driver

Two small tools for questions like "why was this pipeline compiled again":

- `linux/build-vkdump.sh` builds LunarG's API dump layer into `.vkdump/` (not into the system), at the tag that
  matches the Vulkan headers installed. `linux/vkdump OUT.txt -- COMMAND` then writes every Vulkan call of a command
  with its arguments; `--calls OUT.txt` keeps sampler, layout and pipeline creation, `--diff A.txt B.txt` compares
  two runs. Use it on something small, such as a slice: a title run writes gigabytes. Checked on a native program;
  not yet under Wine.
- `linux/pcache/` is one generated compute shader the driver takes about 10 s over, and a program that times its
  creation with a pipeline cache saved by another process, without one, or with another layout:

```
python3 linux/pcache/gen.py 2000 > s.comp && glslangValidator -V -S comp -o s.spv s.comp
cc -O1 -o pc linux/pcache/pc.c -lvulkan
__GL_SHADER_DISK_CACHE=0 ./pc save s.spv c.bin      # cold: about 10 s
__GL_SHADER_DISK_CACHE=0 ./pc load s.spv c.bin      # a new process with that cache: milliseconds
```

## How far it gets

On vkd3d-proton `v3.1-90-g30b0eb9b` with the local patches (`8df733bd`, 1 run, caches seeded from an offline pass): the world
load at 68.0 s, black from 532 s (#505's draw), the movement hint over it at 603–651 s, presents to 851 s; then a
compute pipeline build started at 843 s had not finished at 901 s.

On stock vkd3d-proton `master` (1 run, `XCL_PREPARE=0 XCL_SKIP_BINK=1`): the world load at 57.5 s and presents to
90 s, when the run was stopped at 30 GB of RSS: the command-pool memory above, still to be fixed in XCL.

Measured before #867 and #2477 came in, with the vkd3d-proton patches. On the RTX 4060 Ti: the world load at about
53 s, the intro to about 520 s (colour banding), then black frames from about 529 s, with the movement hint at about
590 s drawn over them. 2 of 3 runs of 900 s stopped late (685 and 793 s) on a compute pipeline build that never
finished; one ran to the end. The black is the tile-grid draw traced on #505: with that draw's writes turned off the
scene showed (#505, 7223345779). It peaks around 34 GB of system RAM. On an RTX 4070 12 GB the same tree stopped
drawing at the world load. Reports: #175, #505, #2404, #2899.
