# `next`: a wide test branch for Linux

This branch is for trying things, not for merging. It is `linux/stack` (see `README.md` beside this file) plus:

- **528 open upstream pull requests merged at once** (every one that still merged and compiled on 2026-11-30:
  the ready and queued ones of the merge queue, then the rest, smallest first). They are not individually
  tested here. A regression may come from any of them.
- **Ports from other projects** (provenance in each file and in `THIRD_PARTY.md`), each behind a switch unless noted:
  - driver compiles admitted by expected memory, shared across the launch pass's workers (on by default;
    `XCL_COMPILE_BUDGET_MB=0` turns it off);
  - `XCL_TEXTURE_RELEASE=1`: cold by-address textures give their video-memory pages back and get them again on use;
  - `XCL_PREPARE_TITLE_PSO_CACHE=1`: the launch pass also builds the pipelines of the title's own pipeline cache;
  - `XCL_IMAGE_PATCHES=<file>`: byte patches of the main executable from a file you supply (XCL ships none).
- **A profiler page**: `linux/prof` shows a run's CPU, memory, video memory, shader GPU time and launch pass on one
  local browser page (see "The profiler page" in `README.md` here).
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

- It boots and gets into the title, about 1,500 to 1,800 frames, at 1 to 5 frames a second. It is not playable.
- **A regression in this branch, not found yet:** in 6 of 6 runs it skipped 25 to 75 % of the title's draws and 55
  to 70 % of its compute dispatches, because their pipelines were still being built when they were first used
  (`XCL_PSO_WAIT_MS=8`: a late pipeline's work is left out). The same settings on the first two merge tiers skipped
  under 0.1 % in 5 of 5 runs and got to frame 2,090 at 22 to 29 frames a second. The ways a run ends below were all
  seen on the skipping build, so read them as its symptoms until they are seen without it.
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
- Not tested: AMD, Windows, anything past those first frames.

Reports are welcome as issues on this repository: the commit, card, driver, Wine and vkd3d-proton build, the switches,
and what happened.
