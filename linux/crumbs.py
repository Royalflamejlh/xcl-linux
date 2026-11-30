#!/usr/bin/env python3
"""The commands vkd3d-proton's breadcrumb report says the GPU had begun and not finished at a device loss,
with XCL's record id beside each compute shader hash.
usage: linux/crumbs.py <vkd3d-proton log> [XCL log]     (see linux/README.md, "Finding a GPU hang")"""
import re
import sys

records = {}
if len(sys.argv) > 2:
    for line in open(sys.argv[2], errors="replace"):
        m = re.search(r"compute record ([0-9a-f]{16}) is shader hash ([0-9a-f]{16})", line)
        if m:
            records[m.group(2)] = m.group(1)

inside, args, shaders, fresh, shown = False, [], [], True, 0
for line in open(sys.argv[1], errors="replace"):
    m = re.search(r"vkd3d_breadcrumb_tracer_report\w*: ?(.*)", line)
    if not m:
        continue
    text = m.group(1).strip()
    if text.startswith("Found pending") or text.startswith("Done analyzing") or "End of command buffer" in text:
        print(text)
    elif "crash region BEGIN" in text:
        inside, args = True, []
        print("--- begun and not finished:")
    elif "crash region END" in text:
        inside = False
        print("--- end")
    elif text.startswith("hash:"):
        h = text.split()[1].rstrip(",")
        if not fresh:
            shaders, fresh = [], True
        shaders.append(f"{h} ({'record ' + records[h] if h in records else 'no record logged'}), {text.split('stage: ')[1]}")
    elif text.startswith("Set arg:") or text.startswith("Cookie:"):
        args.append(text.split()[-2] if text.startswith("Set arg:") else "resource " + text.split()[1])
    elif text.startswith("Command:"):
        name = text.split(": ", 1)[1]
        if name in ("top_marker", "bottom_marker"):
            continue
        if name == "set_shader_hash":
            continue
        fresh = False
        state = name in ("root_table", "root_desc", "root_const", "vbo", "ibo")
        if inside and not state:
            shown += 1
            print(f"  {name}({', '.join(args)})" + "".join(f"\n      shader {s}" for s in shaders[-3:]))
        args = []
if not shown:
    print("no command inside a crash region (no breadcrumb report in this log?)")
#!/usr/bin/env python3
"""The commands vkd3d-proton's breadcrumb report says the GPU had begun and not finished at a device loss,
with XCL's record id beside each compute shader hash.
usage: linux/crumbs.py <vkd3d-proton log> [XCL log]     (see linux/README.md, "Finding a GPU hang")"""
import re
import sys

records = {}
if len(sys.argv) > 2:
    for line in open(sys.argv[2], errors="replace"):
        m = re.search(r"compute record ([0-9a-f]{16}) is shader hash ([0-9a-f]{16})", line)
        if m:
            records[m.group(2)] = m.group(1)

inside, args, shaders, fresh, shown, done = False, [], [], True, 0, False
for line in open(sys.argv[1], errors="replace"):
    m = re.search(r"vkd3d_breadcrumb_tracer_report\w*: ?(.*)", line)
    if not m:
        continue
    text = m.group(1).strip()
    m = re.match(r"Found pending command list context (\d+), TOP_OF_PIPE marker 4294967295, .*context (\d+), marker 4294967295", text)
    if m and m.group(1) == m.group(2):
        done = True
        print(f"a queue whose last list (context {m.group(1)}) is complete: nothing of a command list pending on it")
    elif text.startswith("Command list context") and "is complete" in text:
        print(text)
    elif done:
        done = not text.startswith("Done analyzing")
    elif text.startswith("Found pending") or text.startswith("Done analyzing") or "End of command buffer" in text:
        print(text)
    elif "crash region BEGIN" in text:
        inside, args = True, []
        print("--- begun and not finished:")
    elif "crash region END" in text:
        inside = False
        print("--- end")
    elif text.startswith("hash:"):
        h = text.split()[1].rstrip(",")
        if not fresh:
            shaders, fresh = [], True
        shaders.append(f"{h} ({'record ' + records[h] if h in records else 'no record logged'}), {text.split('stage: ')[1]}")
    elif text.startswith("Set arg:") or text.startswith("Cookie:"):
        args.append(text.split()[-2] if text.startswith("Set arg:") else "resource " + text.split()[1])
    elif text.startswith("Command:"):
        name = text.split(": ", 1)[1]
        if name in ("top_marker", "bottom_marker"):
            continue
        if name == "set_shader_hash":
            continue
        fresh = False
        state = name in ("root_table", "root_desc", "root_const", "vbo", "ibo")
        if inside and not state:
            shown += 1
            print(f"  {name}({', '.join(args)})" + "".join(f"\n      shader {s}" for s in shaders[-3:]))
        args = []
if not shown:
    print("no command inside a crash region")
