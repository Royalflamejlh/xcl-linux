#!/bin/bash
# Builds the branch's own vkd3d-proton: third_party/vkd3d-proton + linux/vkd3d/series, into a kit dir.
# usage: linux/build-vkd3d.sh [kit dir]     (env: NEXT_VKD3D_SRC, JOBS, SERIES, VKD3D_MESON_ARGS)
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)
sub=$repo/third_party/vkd3d-proton
deps=${XCL_DEPS:-$(cd "$repo/../.." && pwd)/xcl-deps}
kit=${1:-$deps/kits/next}
src=${NEXT_VKD3D_SRC:-$deps/src/next-vkd3d}
series=${SERIES:-$here/vkd3d/series}
jobs=${JOBS:-8}

[ -e "$sub/meson.build" ] || { echo "build-vkd3d: $sub is empty: git submodule update --init --recursive" >&2; exit 1; }
base=$(git -C "$sub" rev-parse HEAD)
if [ -n "$(git -C "$sub" status --porcelain --ignore-submodules=none)" ]; then
    echo "build-vkd3d: $sub has local changes; changes belong in linux/vkd3d/ as patches" >&2; exit 1
fi

rm -rf "$src"
mkdir -p "$src"
git -C "$sub" ls-files --recurse-submodules -z | rsync -a --from0 --files-from=- "$sub/" "$src/"

# the build stamp (vkd3d_build, which keys vkd3d-proton's disk cache) is `git describe` of this export:
# fixed names and dates make it a function of the base and the patches alone
export GIT_AUTHOR_NAME=xcl GIT_AUTHOR_EMAIL=xcl@localhost GIT_COMMITTER_NAME=xcl GIT_COMMITTER_EMAIL=xcl@localhost
export GIT_AUTHOR_DATE='2000-01-01T00:00:00Z' GIT_COMMITTER_DATE='2000-01-01T00:00:00Z'
g() { git -C "$src" -c core.autocrlf=false -c commit.gpgsign=false "$@"; }
g init -q
g add -A -f
g commit -q -m "vkd3d-proton $base"

applied=()
while read -r p; do
    case $p in ''|'#'*) continue ;; esac
    [ -f "$here/vkd3d/$p" ] || { echo "build-vkd3d: series names $p, which is not in linux/vkd3d/" >&2; exit 1; }
    if ! g apply --index --whitespace=nowarn "$here/vkd3d/$p"; then
        echo "build-vkd3d: PATCH DOES NOT APPLY: $p" >&2; exit 1
    fi
    g commit -q -m "$p"
    applied+=("$p")
done < "$series"
stamp=$(g describe --always --exclude='*' --abbrev=15)

meson setup "$src/build" "$src" --cross-file="$src/build-win64.txt" -Dbuildtype=release -Db_ndebug=true \
    -Dstrip=true -Dprefix="$kit" -Dbindir=x64 -Dlibdir=x64 ${VKD3D_MESON_ARGS:-} > "$src/meson.log" 2>&1 ||
    { tail -30 "$src/meson.log" >&2; echo "build-vkd3d: meson setup failed ($src/meson.log)" >&2; exit 1; }
ninja -j"$jobs" -C "$src/build" install > "$src/ninja.log" 2>&1 ||
    { tail -40 "$src/ninja.log" >&2; echo "build-vkd3d: build failed ($src/ninja.log)" >&2; exit 1; }

{
    echo "# Kit \`$(basename "$kit")\`: the play branch's own vkd3d-proton"
    echo
    echo "Built $(date '+%Y-%m-%d %H:%M') by \`linux/build-vkd3d.sh\` from XCL \`$(git -C "$repo" rev-parse --short=9 HEAD)\`"
    echo "$([ -z "$(git -C "$repo" status --porcelain -- linux/vkd3d)" ] || echo '(with uncommitted changes in `linux/vkd3d/`)')."
    echo
    echo "## Base"
    echo
    echo "- vkd3d-proton \`$base\` (\`third_party/vkd3d-proton\`), submodules as it pins them:"
    git -C "$sub" submodule status --recursive | awk '{printf "  - `%s` `%s`\n", $2, substr($1,1,12)}'
    echo "- Assertions off (\`-Db_ndebug=true\`). Build stamp \`vkd3d_build = 0x$stamp\`: vkd3d-proton's disk cache"
    echo "  from a build with other patches is refused."
    echo
    echo "## Patches (\`linux/vkd3d/series\`)"
    echo
    if [ ${#applied[@]} -eq 0 ]; then echo "None."; fi
    for p in "${applied[@]}"; do
        echo "- \`$p\`: $(sed -n 's/^What: *//p' "$here/vkd3d/$p" | head -1)"
    done
    echo
    echo "## Build"
    echo
    echo '```'
    echo "${VKD3D_MESON_ARGS:+VKD3D_MESON_ARGS='$VKD3D_MESON_ARGS' }linux/build-vkd3d.sh $kit"
    echo "# which runs, in a clean export of the submodule with the series applied:"
    echo "meson setup build --cross-file=build-win64.txt -Dbuildtype=release -Db_ndebug=true \\"
    echo "    -Dstrip=true -Dprefix=<kit dir> -Dbindir=x64 -Dlibdir=x64${VKD3D_MESON_ARGS:+ $VKD3D_MESON_ARGS} && ninja -j$jobs -C build install"
    echo '```'
    echo
    echo "## Result"
    echo
    echo "| File | Bytes | sha256 |"
    echo "|---|---|---|"
    for f in x64/d3d12core.dll x64/d3d12.dll; do
        echo "| \`$f\` | $(stat -c %s "$kit/$f") | \`$(sha256sum "$kit/$f" | cut -d' ' -f1)\` |"
    done
    echo
    echo "## Run it"
    echo
    echo "the DLLs of $kit/x64 beside xcl.exe"
} > "$kit/KIT.md"
echo "build-vkd3d: $kit (vkd3d_build 0x$stamp, ${#applied[@]} patches)"
