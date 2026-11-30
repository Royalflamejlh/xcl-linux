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

## Where it stands (RTX 4060 Ti 16 GB, Wine 11.21, 2026-11-30)

- It boots and reaches the title's world. The launch pass with 16 workers no longer runs out of memory.
- With `XCL_DEVICE_TYPE=lockhart XCL_TEXTURE_LEVEL_PAGES=1` the card holds about 10 of 16 GB in the world.
- In the world it runs at about 1 to 2 frames a second: the translated shaders take 400 to 900 ms of GPU time a
  frame (`XCL_GPU_TIMES`), and most runs end within a few minutes in a GPU hang (NVIDIA Xid 109) and a device removal.
  Neither is solved.
- `XCL_PSO_WAIT_MS=8` stops draws waiting on pipelines that are still being built.
- Not tested: AMD, Windows, anything past the first minutes of the world.

Reports are welcome on xcl-dev/xcl#3067: the commit, card, driver, Wine and vkd3d-proton build, the switches, and what happened.
