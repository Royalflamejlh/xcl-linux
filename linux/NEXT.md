# `next`: a test branch for Linux

This branch is for trying things, not for merging. It is `linux/stack` (see `README.md` beside this file) plus:

- **146 open upstream pull requests merged** (140 merges; #3642 brings #3627-#3631 with it, #3656 brings #3327),
  each at its head of 2026-12-02, on `main` `078358a0` (through #3707's head). A pull request is in when a merge-check on its current head (or on one that is the
  same change rebased) says `verdict: safe to merge`, or a review approves it, and nothing later on that head says
  `not yet` or asks for changes. Also in: our own pull requests, and the ones the user chose for this branch
  (#3094, #3281, #3282, #3089, #3209, #3188, #3491, #3626, #3633, #3643, #3645, #3646, #3648, #3651, #3653,
  #3575). On 2026-11-30 this branch merged 528 at once; the 2026-12-02 sweep took out the rest (the list, with
  the evidence for each one kept, is kept beside the branch, not in it). Not each of them is tested here.
- **Ports from other projects** (provenance in each file and in `THIRD_PARTY.md`), each behind a switch unless noted:
  - driver compiles admitted by expected memory, shared across the launch pass's workers (on by default;
    `XCL_COMPILE_BUDGET_MB=0` turns it off);
  - `XCL_TEXTURE_RELEASE=1`: cold by-address textures give their video-memory pages back and get them again on use;
  - `XCL_PREPARE_TITLE_PSO_CACHE=1`: the launch pass also builds the pipelines of the title's own pipeline cache;
  - `XCL_IMAGE_PATCHES=<file>`: byte patches of the main executable from a file you supply (XCL ships none).
- **Under Wine the launch pass counts the RAM available, not commit** (from `linux/stack`): Wine's commit is RAM plus
  swap, so on a 62 GB machine with 55 GB of swap the worker count and the DXC and big-compile checks saw 74 GB free
  with 33 GB available. They now read Wine's `ullAvailPhys` (Linux's `MemAvailable`), as the compile budget above already did.
- **A profiler page**: `linux/prof` shows a run's CPU, memory, video memory, shader GPU time and launch pass on one
  local browser page (see "The profiler page" in `README.md` here).
  - `XCL_IMAGE_PATCHES=<file>`: byte patches of the main executable from a file you supply (XCL ships none).
- **Its own vkd3d-proton**: a submodule at `third_party/vkd3d-proton` with the patches in `linux/vkd3d/`, built by
  `linux/build-vkd3d.sh` (see "The branch's own vkd3d-proton" in `README.md` here). Stock vkd3d-proton `master` works too.

## Getting it

```
git clone --recurse-submodules https://github.com/Royalflamejlh/xcl-linux
cargo build --workspace --release --target x86_64-pc-windows-gnu
linux/build-vkd3d.sh <kit dir>        # optional: the patched vkd3d-proton
```

The submodules are needed: vkd3d-proton has submodules of its own (the Vulkan headers, dxil-spirv). In a clone made
without `--recurse-submodules`, or after a pull that moves the submodule, run `git submodule update --init --recursive`.

## Where it stands (RTX 4060 Ti 16 GB and RTX 4070 12 GB, Wine 11.21, NVIDIA 615.71, 2026-11-30)

- **This branch draws the world with the switch set below (2026-12-02, 1 run, RTX 4060 Ti):** buildings, cars and
  mesh-drawn objects show. Started without these switches it shows only the sky and distant lights (the log says
  `0 view window(s)`; see the 16-window point below):
  ```
  XCL_UMA_WINDOWS=16 XCL_HEAP_WINDOWS=1 XCL_COHERENT_HEAPS=sparse-wc XCL_COHERENT_MB=3027 XCL_PAIR_PAGES=1
  XCL_ALIAS_COPY=1 XCL_TEXTURE_LEVEL_PAGES=1 XCL_DEVICE_TYPE=lockhart XCL_WAVE64_SPIN_LOG2=14
  VKD3D_CONFIG=ignore_shared_fence,pipeline_library_app_cache,no_descriptor_heap,single_queue
  ```
- **`XCL_NATIVE_MESH=1` (#3656 with #3327) draws models with whole triangles missing (2026-12-02, RTX 4060 Ti,
  NVIDIA 615.71.09).** About 220 mesh programs go native and 2 stay two-pass. Characters and props come out in
  patches with straight-edged gaps; without the switch (two passes, the default) the same scenes draw solid. With
  #3656's newer fix (`f722bcdc5`, here since `21503f81b`) the gaps stay and long vertical streaks appear (1 run).
  In the afternoon 3 of 3 runs ended between 118 and 751 s with the NVIDIA driver faulting inside `vkQueueSubmit2`
  (`Exception 0xc0000005 in Unix call`, a read at 0x58; status 0x3); none of the 3 runs since (577, 1,385 and over
  1,800 s) did, nor any of 4 runs under a GFXReconstruct capture. Keep it off.

The runs below were made on the wider branch of 2026-11-30 to 2026-12-02, before the sweep. Of what they name,
#3625, #3340, #3652 and #3654 are no longer in.

- **The world is lit with `XCL_ALIAS_COPY=1 XCL_PAIR_PAGES=1` (2026-12-01, 1 run each, RTX 4060 Ti).** Without them
  everything past the intro was black but for lit windows: the title packs light as R9G9B9E5 into R32_UINT textures
  it writes and samples the same memory as R9G9B9E5, and here the sampled texture was never written (#505).
  #3094's copy and #3282's shared pages (with #3281) are both needed: with either alone the world stayed dark.
  With both, a dot grid covered part of the lit picture until #3209 (the console's pixel-shader export patches:
  a 32-bit target got its values as FP16) and #3188 were merged; the run with them showed none. #3209 is on by
  default and changes pixel shaders' translation, so the first launch after it translates them again.
  #3340 / #3491 (`XCL_CAST_LIST=1`, one texture with both formats instead of the copy) are in too, off by default:
  with them the light looked right but a fine checkerboard covered the sky (1 run), so the copy stays the default.
- **Buildings, cars and poles draw with `XCL_UMA_WINDOWS=16 XCL_HEAP_WINDOWS=1`** (#3565, 1 run, 2026-12-01). With the
  default 4 memory windows there are no view windows, so the title's GPU views of its CPU memory read 0, the mesh
  programs read empty meshlet lists and draw nothing: only the sky, clouds and lights showed. With 16 (and the
  alias copy, pair pages and #3209) everything drew, with visible glitches still to name; that run reached frame
  1,520 and ended at 884 s on a breakpoint in the title (`+0x3bf4`, its own assertion), no NVIDIA messages.
  `XCL_HEAP_WINDOWS` changes how every shader is translated: the first launch with it translates them again.
- **Ray tracing builds now (2026-12-01, 1 run).** The title's acceleration structures came out empty: their
  descriptors held a BVH image layout where its shaders read a plain address, and bottom levels unpacked in GPU
  views lost their unpacked bytes. Four changes from Jockerino/xcl-fork fix those: one top level now has 194,385
  nodes and 217 bottom levels (before: about 1,000 at most). Interiors still look mostly dark; `XCL_BVH_LOG=1` logs
  the structures after their builds (node counts, bottom levels by window, CPU-cast ray hits) to settle it.
- **Where the time goes now (2026-12-01, 1 run each).** Past the memory-lock fix the card is the limit: 91 % busy, 2.6
  CPU cores, 1.5 frames a second in the world, about 4,600 draws and 4,500 dispatches a frame. `XCL_GPU_TIMES=3,120`
  measured 230 to 400 ms of GPU work a frame: three wave32 compute programs dispatched indirectly take about 69 ms,
  one wave64 program the split form runs (5x3 groups; folding it gave too large a program, so it does not fold) 31 ms,
  and dozens of two-pass mesh draws, each cheap and called 50 to 300 times a frame, add up beside them. Frames are
  uneven: one took 2.5 s of wall time for 406 ms of GPU work, while the title's physical-page calls took 1.5 s of a
  2 s window. The black or stale 128x128 squares are the title's screen-probe light where its rays miss (more of
  them with `XCL_BVH_EMPTY=1`), not textures.
- **The split program's cost is its meetings, not its form (2026-12-01).** Folded (one 32-lane wave per console
  wave) it ran slower, 27.4 against 25.0 ms a frame; translated with no meetings at all (wrong results) one dispatch
  took 0.4 ms against 10.2. #3625's group barrier (`XCL_WAVE64_SPIN=0`) in place of the counters changed it by
  nothing (25.9 against 26.4 ms), made a 4x4x4 program 4.7x slower and the frame 1.5-2x slower here (1 run each):
  not taken.
- **#3655 ended every run under Wine until #3707 (2026-12-02).** main's #3655 writes the split-wave helpers as DXIL
  functions with groupshared pointer parameters; dxil-spirv terminates on those (exit 0x3 in `d3d12core.dll`, 2.4 s
  in). #3707 writes every helper into its callers; with it next runs again (frame 2,100 at 3.8 fps, 1 run). Writing
  in only the pointer-taking helpers was not enough (1 run). Eleven of #3654's tests check outlined helpers and fail
  until they count the written-in form.
- **The squares are stale 64 KiB tiles of the R32_UINT light target (2026-12-02, one run each).** Every block edge
  lies on the 128-pixel grid (one 64 KiB tile of a full-resolution 4-byte target; the larger blocks are groups of
  them), and an earlier target dump shows the block already in that target. They stay on the same cells whether every
  ray misses (`XCL_BVH_EMPTY=1`) or every ray hits (`XCL_BVH_FULL=1`): the rays change what is inside a square, not
  which tiles go wrong, so the ray-tracing data is not the cause. The title writes that target as R32_UINT and reads
  the same memory as R9G9B9E5, which next serves with #3094's copy over #3282's paired pages; tiles that copy misses
  would look like this, and the temporal passes then fade them in and out. Twelve other causes were ruled out
  before (counter resets, placements, spin limit, `sparse-wc`, `single_queue`, #3313, the wave64 forms, mapping waits).
- **The same run reached frame 2,390 and ended at 802 s on the title writing to its own memory** (an access
  violation in the range whose GPU view the view windows serve; upstream #2140 reports a failfast a few bytes away,
  on Linux). Being looked into.
- It boots and gets into the title, about 4,300 frames in a 15 minute run, at 3 to 5 frames a second in the world. It is not
  playable. A black ellipse over the middle of one night shot came from one pixel shader on the direct translator:
  32-lane waves whose pixels all took one side of a branch drew the other side's values on NVIDIA (a synthetic
  shader of the same shape shows it: `gpu_direct_ps_waves_that_skip_a_branch_keep_the_other_branch_values`). A pixel
  shader now runs straight through such a skip when the skipped region samples with implicit derivatives and
  nothing after it reads what it writes. Whether the fault is the driver's or vkd3d-proton's is not settled.
- **How far it gets depends on the driver's shader cache more than on anything in this branch.** With
  `XCL_PSO_WAIT_MS` set, a pipeline that is not built when it is first used has its draws and dispatches left out,
  and on a cold cache that was tens of thousands of each in every run (XCL prints the two counts apart and at
  powers of two, so no exact share: for example 19,594 draws left out beside 83,798 drawn). An older build that
  left out 6 draws in the morning left out 19,594 in the afternoon, unchanged: of the large pipelines the title
  builds as it runs, the driver had 90 % ready in the morning and 38 % in the afternoon, after about ten
  different builds had shared one cache folder (`__GL_SHADER_DISK_CACHE_PATH`) up to its size limit. Give each
  build its own folder. Without `XCL_PSO_WAIT_MS` nothing is left out and the title waits instead (1 run: 0 of
  65,536 draws left out, 24 waits of up to 5.9 s).
- **Only what the title's own process compiled in an earlier run is ready the next time** (NVIDIA 615.71, 6 runs): of
  the large compute pipelines an earlier title run had compiled, 731 of 763 took under 0.3 s; of those met for the
  first time, 57 of 297, also right after the launch pass or the offline pass (`xcl shaders --precompile`) had
  built every one of them. The driver keeps one cache file a process (`linux/README.md`, "What is sent to the
  driver").
- **Runs still end at frames 1,340 to 1,730**, at the start of the world, and two things in a row stop them there
  (`XCL_GPU_PROFILE=1` names the work the GPU has not finished; 4 runs on 2026-11-30):
  - a small split wave64 compute program (64 threads a group, 13 groups) that spins at an exchange: 16 s without
    finishing, then NVIDIA Xid 109 and device removal. With the spin limit lowered from 2^20 to 2^14 polls (a local
    change, not on this branch) it no longer shows, in 3 of 3 runs;
  - then one draw (42 vertices, 10 instances) whose pixel shader, a wave64 console program of about 8,600
    instructions on the HLSL path, does not finish: 29 s in one run, until the title's own stall watchdog. The same
    draw took 1.5 ms earlier in that run. Upstream #3519 names the same draw on Windows. Cutting that shader's
    loop budget from 65,536 to 512 passes did not help (1 run).
  - **`XCL_DIRECT_DXIL=1` was the cause of the second: do not set it.** It keeps vertex and pixel shaders on the
    HLSL path, and every run here had it. Without it (the default: all three stages direct), with the spin limit
    at 2^14 and the lone halves below, 1 run went past frame 2,060 with no work reported unfinished, the furthest
    here. It shows a black dome over the middle of the picture that the HLSL path did not; not traced.
- **A wave64 compute program on a 32-lane card takes the first of four forms that fits** (`docs/wave64-on-wave32.md`;
  one cold pass on 2026-12-01, 2,682 compute records, 1,151 of them wave64):
  1. lone halves (Prime1997's: proved independent of how its waves are cut, the halves never meet;
     `XCL_NATIVE_WAVE32=0` turns it off): 351 programs;
  2. folded (ported from VIctory-NVIDIA: one host lane runs two console lanes, nothing is exchanged;
     `XCL_WAVE64_FOLD=0`): 734 programs, their DXIL 1.11 times the split form's at the median;
  3. the lane loop (one thread runs a wave's 64 lanes; small programs the fold refuses; `XCL_WAVE64_LANE_LOOP`):
     none in that pass;
  4. split, its exchanges cut down where a vote or a first-lane read needs none (`XCL_WAVE64_IDIOMS=0`): 66.
  `XCL_WAVE64_SPIN_LOG2` sets the split halves' spin limit (default 20; the runs here use 14).
  With all of it on and `XCL_GPU_PROFILE=1`, 1 run of 855 s reached frame 1,820 with no crash, no device removal
  and no work reported unfinished. GPU time of the folded form against the split form is not measured here; a port of the same idea
  upstream measured 1.27 times the split form's time (xcl-dev/xcl#3529).
- **What holds the frame rate down is waiting on Wine's virtual-memory lock, not GPU work** (2026-12-01, the title
  in its world with `single_queue`, 0.4 to 1.5 frames a second): the title's threads use about 4 cores in all and
  the card stands at a median of 1 %. 16 % of all CPU samples are in Wine's `get_vprot_range_size` under
  `NtQueryVirtualMemory` on the title's threads, and of 60 thread-seconds blocked on a mutex in 20 s, 42 were title
  threads waiting for that lock in the same call (`linux/prof a` and `linux/prof a --off`). The title's
  `VirtualQuery` is XCL's (`hle/kernelx.rs`), whose shortcut covers a committed coherent window only; XCL's own
  `readable` checks and the title's physical-page calls (0.3 to 1.5 s of every 2 s late in a run) go the same way.
  Upstream has open work on it: xcl-dev/xcl#3575 (merged here), #3021, #647, issue #2389.
  **`XCL_LOOK_STATS=2` names the caller** (a line every 10 s for each call site that asks the system about
  memory): in one run of 1,026 s, one site of XCL's own, the Wine path of the function that reads a title's
  memory for a texture (`title_textures::read_committed_into`), made 150,000 to 195,000 `VirtualQuery` calls a
  second for 2.3 to 3.6 s of thread time a second. On Windows that function makes one `ReadProcessMemory` for the
  range; under Wine it asks region by region, and with per-level texture pages the regions are small. Then: the
  write-watch reads (0.44 s a second), the sum of the process's commit over the whole address space (0.6 s a
  walk, 0.25 s a second), the title's physical-page calls (0.18 s a second).
  **Fixed here (2026-12-01):** the calls came from the check for superseded render targets, which after the first
  one read each declared descriptor slot of every draw and dispatch (32 bytes at a time, about 41 a bind) through
  that path. It now copies slots inside a registered view heap directly; under Wine a read of up to 16 resident
  pages is one working-set question and one read; the memory report reuses its commit sum for 10 s. Same build
  options, 1 run each, 15 minutes: **3.7 frames a second in the world against 1.2**, frame 4,280 against 2,030;
  the listed memory call sites together 0.75 s of thread time a second against 1.9. What is left at the top: the
  write-watch reads and resets (0.37 s a second), working-set questions (0.09), the title's physical-page calls
  (0.07).
- **A run without a time limit ended at 1,030 s** (frame 2,150): the GPU stood at 100 % for over 30 s on work
  that did not finish (XCL: "the queue has not reached fence value ... after 5000 ms", three times), nothing was
  presented, and the title's own stall watchdog ended it. No device removal, no NVIDIA message; RAM peaked at
  31 GB and video memory at 13.9 of 16 GB. Which program held the card is not known (the profile was off).
- **Every long run here had `XCL_GPU_PROFILE=1`, and that switch is not passive**: its timestamp pairs make a queue
  run its draws and dispatches one after the other. On the same build (2026-12-01) the title died at the world
  start without it (device removed at frames 1,400 and 1,460, 2 of 2 runs, with the folded form on and off) and
  ran its 10 minutes with it (1 of 1). So what the notes above say got the title past the world start (the spin
  limit, pixel shaders on the direct translator) was only ever seen with the GPU's work serialized.
- **`VKD3D_CONFIG=...,single_queue` gets through the world start without the profile** (2026-12-01, 2 of 2 runs:
  658 s to frame 2,158 and 736 s to frame 2,030, no crash; in the first, 520 s in the world at 1.5 frames a second
  after the world start against 0.4 to 1.0 in four runs with the profile
  on this and nearby builds). It puts every title queue on one Vulkan queue: work no longer overlaps across queues,
  and still does within a command list. Use it in place of `XCL_GPU_PROFILE=1`. Without either, the device was lost 16
  to 117 s into the world in 8 of 8 runs, also with each of these: a UAV barrier after every op of the compute lists,
  or of the direct lists; a barrier from all work to all work after every op of the compute lists; the console's
  flushes as such barriers in place of UAV barriers; vkd3d-proton's `memory_allocator_skip_clear`. NVIDIA logged one
  Xid 109 in those 8 runs (in a run that had paused 57 s just before); in the other 7 the GPU stood idle for about 16
  s before the loss, and in the 4 that followed each queue's progress, every queue had work unfinished. XCL's wait
  watchdog (`XCL_GPU_WAIT_TIMEOUT_MS=10000`, 1 run) found no cycle in what XCL waits for: the async compute queues
  waited for the direct queue's signals of the frame, and the direct queue had stopped first, on none of XCL's waits
  and on no title fence. What it waits on is not known. A guess, not tested: the first binding of a reserved resource,
  which vkd3d-proton makes on a queue of its own that can share a Vulkan queue with a copy queue on NVIDIA, and then
  makes every queue wait for; under `single_queue` that queue has a Vulkan queue to itself.
- `XCL_PSO_TRACE=1` follows every shader through the log: its translation (stage, record, form, sizes), each cache
  decision, each pipeline handed to the driver by the title or a launch-pass worker and what came back.
  `linux/psotrace <log>` sums it up; `linux/README.md`, "Following a shader through the log". It found a folded
  program of 4.35 MB of DXIL that the driver's compiler did not finish in ten minutes: folding had cost it its
  compact form. Such a program is no longer folded.
- The launch pass's driver compiles are long: in that cold pass 1,362 compute pipelines took 9,297 s in all across
  16 workers (median 1.0 s, 95th percentile 29.5 s, the slowest 117 s). A chained program is built whole first and
  in pieces only if that fails.
- Runs end in one of three ways, none solved (the notes are in `linux/README.md`, "Finding a GPU hang"):
  - indirect compute dispatches whose group counts grow every frame (one from 248 to 274,608 groups in 36 s, 2.7 ms
    to over 2 s), until XCL's queue watchdog ends the run. This is the default. `XCL_INDIRECT_MAX_GROUPS=32768`
    refuses the large ones: 273 s in the world against 44 s, 1 run, with whatever those passes draw missing;
  - with `XCL_COMPACT_TABLE_WORDS=32768` (one large program in its compact form), NVIDIA Xid 109 at the first world
    frames in 2 of 4 runs, 0 of 3 at the default; its first driver compile took more than 28 GB in one worker;
  - once at the default, Xid 109 after 273 s in the world with one draw running for 3 s.
- Programs split in halves for 32-lane cards are the next cost: about a third of the measured GPU time on an
  earlier build. `XCL_EXCHANGE_COUNTS=1` counts their exchanges; a run with it on is several times slower in those
  programs, so its timings are not to be compared with a run without it.
- The launch pass with a cold cache takes 12 to 22 minutes. With the compile scheduler (on by default,
  `XCL_COMPILE_SCHED=0` for the old way) 16 workers got through it in 743 s on the 12 GB card without running out
  of memory; 1 run, not compared like for like.
- With `XCL_DEVICE_TYPE=lockhart XCL_TEXTURE_LEVEL_PAGES=1` the card holds 9 to 10 GB; `XCL_PSO_WAIT_MS=8` stops
  draws waiting on pipelines that are still being built.
- `linux/prof` puts a run's time and memory in one browser page (see `linux/README.md`); every profiler is off
  until its switch is set. Leave them off for an ordinary run: with all of them on the process took 45 GB.
- Tearing, at times with half or a quarter of the picture black: seen with the window going through XWayland
  (NVIDIA 615.71, KDE); gone with Wine's Wayland driver (start Wine with `DISPLAY` unset), 2 runs watched.
  `VKD3D_SWAPCHAIN_PRESENT_MODE=MAILBOX` and `XCL_PRESENT_SYNC=1` made no difference under XWayland.
- Single black frames in the title's intro films are XCL's own: sampled frames that are empty between whole ones,
  first at a change of film. Not understood yet.
- Not tested: AMD, Windows, anything past those first frames.

Reports are welcome as issues on this repository: the commit, card, driver, Wine and vkd3d-proton build, the switches,
and what happened.
