#!/bin/bash
# Build LunarG's API dump layer for linux/vkdump, into a folder of your own: nothing is installed in the
# system. The layer has to match the Vulkan headers on this machine, so their version picks the tag.
#
#   linux/build-vkdump.sh [DIR]       DIR: where it goes (default: .vkdump beside this checkout's linux/)
#
# Needs git, cmake, ninja, a C++ compiler and the Vulkan headers (vulkan-headers / libvulkan-dev).
# Fetches LunarG/VulkanTools and the three libraries its layers need, at the versions VulkanTools names.
set -euo pipefail
here=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
out=$(readlink -f "${1:-$here/../.vkdump}")
core=$(echo '#include <vulkan/vulkan_core.h>' | ${CC:-cc} -E -x c - 2>/dev/null | awk -F'"' '/vulkan_core\.h"/ && !seen {print $2; seen=1}')
[ -n "$core" ] || { echo "build-vkdump: the Vulkan headers are not installed" >&2; exit 1; }
patch=$(sed -n 's/^#define VK_HEADER_VERSION \([0-9]*\)$/\1/p' "$core")
minor=$(sed -n 's/^#define VK_HEADER_VERSION_COMPLETE VK_MAKE_API_VERSION(0, 1, \([0-9]*\),.*/\1/p' "$core")
tag=v1.$minor.$patch
src=$out/src; mkdir -p "$src"
fetch() { [ -d "$src/$1" ] || git clone -q --depth 1 --branch "$3" "$2" "$src/$1"; }
fetch VulkanTools https://github.com/LunarG/VulkanTools "$tag" || {
    echo "build-vkdump: LunarG/VulkanTools has no tag $tag for the installed headers" >&2; exit 1; }
want() { python3 -c "import json,sys;print(next(r['commit'] for r in json.load(open(sys.argv[1]))['repos'] if r['name']==sys.argv[2]))" "$src/VulkanTools/scripts/known_good.json" "$1"; }
fetch Vulkan-Utility-Libraries https://github.com/KhronosGroup/Vulkan-Utility-Libraries "$(want Vulkan-Utility-Libraries)"
fetch valijson https://github.com/tristanpenman/valijson "$(want valijson)"
fetch jsoncpp https://github.com/open-source-parsers/jsoncpp "$(want jsoncpp)"
build() {
    local name=$1; shift
    cmake -S "$src/$name" -B "$src/$name/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$out" \
        -DCMAKE_PREFIX_PATH="$out" -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_TESTS=OFF "$@" > "$src/$name.log" 2>&1 \
        && ninja -C "$src/$name/build" install >> "$src/$name.log" 2>&1 \
        || { tail -20 "$src/$name.log" >&2; echo "build-vkdump: $name did not build ($src/$name.log)" >&2; exit 1; }
}
build Vulkan-Utility-Libraries
build valijson -Dvalijson_BUILD_TESTS=OFF -Dvalijson_BUILD_EXAMPLES=OFF
build jsoncpp -DJSONCPP_WITH_TESTS=OFF -DJSONCPP_WITH_POST_BUILD_UNITTEST=OFF -DBUILD_SHARED_LIBS=OFF
# only the API dump layer: no window-system code, no configurator
build VulkanTools -DUPDATE_DEPS=OFF -DBUILD_MONITOR=OFF -DBUILD_SCREENSHOT=OFF -DBUILD_LAYERMGR=OFF \
    -DBUILD_WSI_XCB_SUPPORT=OFF -DBUILD_WSI_XLIB_SUPPORT=OFF -DBUILD_WSI_WAYLAND_SUPPORT=OFF
manifest=$(find "$out" -name VkLayer_api_dump.json | head -1)
lib=$(find "$out" -name libVkLayer_api_dump.so | head -1)
[ -n "$manifest" ] && [ -n "$lib" ] || { echo "build-vkdump: the layer was not installed under $out" >&2; exit 1; }
sed -i "s#\"library_path\": \"[^\"]*\"#\"library_path\": \"$lib\"#" "$manifest"
echo "build-vkdump: $tag in $out; use it with: VKDUMP_DIR=$out linux/vkdump OUT.txt -- COMMAND"
