#!/usr/bin/env bash
# check-ramfuncs.sh: the functions marked //go:section .ramfuncs must run from RAM and call nothing that lives in flash.
#
# The RP2040 turns XIP off while core 0 erases or programs the flash, so code that must keep running then (an audio core that polls the I2S
# port) may not fetch from flash. This builds an image (or takes a linked ELF), finds every //go:section .ramfuncs function of the module in
# SRC_ROOT in it, disassembles each and fails when one
#   - is linked below 0x20000000 (not in RAM);
#   - calls (bl, blx, a tail branch to another symbol) anything but another checked function, whether directly or through the linker's long
#     thunk (which sits in RAM): a runtime panic (nilPanic, slicePanic, lookupPanic), Gosched, memclr, memmove and every other callee is one
#     of those, because it is linked in flash;
#   - loads from its literal pool an address that lies inside the image's flash-resident sections (a pointer into flash read as data, or
#     called as a function pointer), except a typecode (reflect/types.type:...): the type word of an interface value built from a constant,
#     such as an error, which RAM code returns and never reads.
# A pragma function that the image does not link is listed, not failed (the other images of the module have it). It exits 0 when every
# function that is linked passes, 1 when one fails, 2 when it could not run (no build, no llvm tools, nothing to check). Nothing is allowed:
# a runtime panic, Gosched or memclr called from a checked function fails like any other call into flash. After the per-function lines it
# prints every call into flash as "caller -> callee" (with the number of call sites when more than one) and a one-line count.
#
#   scripts/check-ramfuncs.sh drivers/i2slpf [drivers/i2spass ...]   builds each with tinygo, then checks it
#   scripts/check-ramfuncs.sh path/to/image.elf                       checks a linked ELF
#
# Environment: TARGET (tinygo target, default waveshare-rp2040-zero), TAGS (tinygo -tags), SRC_ROOT (the source tree to scan for the
# pragma and to build in; default the repository this script is in), LLVM_OBJDUMP and LLVM_NM (default: llvm-objdump and llvm-nm on PATH or
# in /opt/homebrew/opt/llvm/bin). Run it with the same GOTOOLCHAIN, GOFLAGS and GOPROXY as a normal build.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
root=${SRC_ROOT:-$here}
target=${TARGET:-waveshare-rp2040-zero}
tags=${TAGS:-}
objdump=${LLVM_OBJDUMP:-$(command -v llvm-objdump || true)}
nm=${LLVM_NM:-$(command -v llvm-nm || true)}
[ -z "$objdump" ] && [ -x /opt/homebrew/opt/llvm/bin/llvm-objdump ] && objdump=/opt/homebrew/opt/llvm/bin/llvm-objdump
[ -z "$nm" ] && [ -x /opt/homebrew/opt/llvm/bin/llvm-nm ] && nm=/opt/homebrew/opt/llvm/bin/llvm-nm
if [ -z "$objdump" ] || [ -z "$nm" ]; then echo "check-ramfuncs: llvm-objdump and llvm-nm not found" >&2; exit 2; fi
if [ $# -eq 0 ]; then echo "usage: $0 <image dir or .elf>..." >&2; exit 2; fi
command -v python3 >/dev/null || { echo "check-ramfuncs: python3 not found" >&2; exit 2; }
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT

status=0
for arg in "$@"; do
	case "$arg" in
	*.elf) elf=$arg ;;
	*)
		elf=$tmp/$(echo "$arg" | tr '/' '_').elf
		if ! (cd "$root" && tinygo build -target "$target" ${tags:+-tags "$tags"} -o "$elf" "./$arg") 2>"$tmp/build.log"; then
			cat "$tmp/build.log" >&2
			exit 2
		fi
		;;
	esac
	echo "== $arg"
	OBJDUMP=$objdump NM=$nm ROOT=$root IMGDIR=${arg%/} python3 - "$elf" <<'PY'
import os, re, struct, subprocess, sys

elf_path = sys.argv[1]
root = os.environ['ROOT']
RAM_LO, RAM_HI = 0x20000000, 0x30000000

# --- the pragma functions of the module, as the linker names them
mod = ''
with open(os.path.join(root, 'go.mod'), encoding='utf-8') as f:
    for l in f:
        if l.startswith('module '):
            mod = l.split()[1]
            break
names = {}  # linker symbol -> 'file:line'
for dirpath, dirs, files in os.walk(root):
    dirs[:] = [d for d in dirs if d not in ('.git', 'node_modules', 'vendor')]
    for fn in files:
        if not fn.endswith('.go') or fn.endswith('_test.go'):
            continue
        path = os.path.join(dirpath, fn)
        try:
            lines = open(path, encoding='utf-8').read().split('\n')
        except OSError:
            continue
        pkg = next((m.group(1) for m in (re.match(r'package\s+(\w+)', l) for l in lines) if m), None)
        if pkg is None:
            continue
        rel = os.path.relpath(dirpath, root)
        if pkg == 'main':
            if os.path.relpath(dirpath, root) != os.environ.get('IMGDIR', ''):
                continue  # a main package is one image: only the one that was built has symbols named main.*
        imp = 'main' if pkg == 'main' else mod + ('' if rel == '.' else '/' + rel)
        for i, l in enumerate(lines):
            if l.strip() != '//go:section .ramfuncs':
                continue
            for j in range(i + 1, min(i + 6, len(lines))):
                m = re.match(r'func\s+(?:\((?:\w+\s+)?(\*?)(\w+)(?:\[[^\]]*\])?\)\s*)?(\w+)\s*[(\[]', lines[j])
                if m:
                    star, recv, name = m.groups()
                    if recv:
                        sym = ('(*%s.%s).%s' % (imp, recv, name)) if star else ('%s.%s.%s' % (imp, recv, name))
                    else:
                        sym = '%s.%s' % (imp, name)
                    names[sym] = '%s:%d' % (os.path.relpath(path, root), j + 1)
                    break

# --- the image
elf = open(elf_path, 'rb').read()
shoff = struct.unpack_from('<I', elf, 32)[0]
shentsize, shnum = struct.unpack_from('<HH', elf, 46)
flash = []  # (lo, hi) of the allocated sections that live in flash
ramsec = []  # (addr, file offset, size) of every section with a file image, to read literal pools
for i in range(shnum):
    name, typ, flags, addr, off, size = struct.unpack_from('<IIIIII', elf, shoff + i * shentsize)
    if typ == 1 and addr and size:
        ramsec.append((addr, off, size))
        if flags & 2 and 0x10000000 <= addr < 0x20000000:
            flash.append((addr, addr + size))


def word(a):
    for addr, off, size in ramsec:
        if addr <= a < addr + size:
            return struct.unpack_from('<I', elf, off + a - addr)[0]
    return None


def in_flash(v):
    return any(lo <= v < hi for lo, hi in flash)


syms = {}
for l in subprocess.run([os.environ['NM'], '-n', '-S', elf_path], capture_output=True, text=True).stdout.splitlines():
    p = l.split(None, 3)
    if len(p) == 4 and p[2] in 'tTwW':
        syms.setdefault(p[3], (int(p[0], 16), int(p[1], 16)))

allsyms = []  # every symbol with an address, to name what a literal points at
for l in subprocess.run([os.environ['NM'], '-n', '-S', elf_path], capture_output=True, text=True).stdout.splitlines():
    p = l.split(None, 3)
    if len(p) == 4:
        allsyms.append((int(p[0], 16), p[3]))


def owner(a):
    best = '?'
    for addr, name in allsyms:
        if addr > a:
            break
        best = name
    return best


dis = subprocess.run([os.environ['OBJDUMP'], '-d', elf_path], capture_output=True, text=True).stdout
body = {}
cur = None
for l in dis.splitlines():
    m = re.match(r'^[0-9a-f]+ <(.+)>:$', l)
    if m:
        cur = m.group(1)
        body[cur] = []
    elif cur is not None:
        body[cur].append(l)

linked = {s: v for s, v in syms.items() if s in names}
fail = 0
checked = 0
edges = {}  # (caller, callee) -> call sites: every call out of a checked function to anything not checked
for s in sorted(names):
    if s not in linked:
        print('--   %s (%s): not linked in this image' % (s, names[s]))
        continue
    checked += 1
    addr, size = linked[s]
    why = []
    if not RAM_LO <= addr < RAM_HI:
        why.append('linked at 0x%08x: in flash, not RAM' % addr)
    for l in body.get(s, []):
        m = re.search(r'\t(blx|bl|bx|b\.w|b[a-z]{1,2}(?:\.w)?)\s+(.*)$', l)
        if m:
            op, arg = m.group(1), m.group(2)
            if op in ('bx', 'blx') and re.match(r'r(\d|1[0-2])\b', arg):
                why.append('indirect: ' + l.strip())
                continue
            t = re.match(r'0x([0-9a-f]+) <([^>]+)>', arg)
            if t:
                target = re.sub(r'\+0x[0-9a-f]+$', '', t.group(2)).replace('__Thumbv6MABSLongThunk_', '')
                if target == s:
                    continue
                if target in linked and RAM_LO <= linked[target][0] < RAM_HI:
                    continue
                why.append('calls %s (0x%s): %s' % (target, t.group(1), l.strip()))
                edges[(s, target)] = edges.get((s, target), 0) + 1
                continue
        m = re.search(r'ldr\s+r\d+, \[pc, #0x[0-9a-f]+\]\s+@ 0x([0-9a-f]+)', l)
        if m:
            w = word(int(m.group(1), 16))
            if w is not None and in_flash(w):
                where = owner(w)
                if where.startswith('reflect/types.type:'):
                    continue  # a typecode: an interface value built from a constant (an error) carries it; RAM code passes it on, never reads it
                why.append('literal 0x%08x at 0x%s points into flash (%s)' % (w, m.group(1), where))
    if why:
        fail = 1
        print('FAIL %s (%s, 0x%08x, %d bytes)' % (s, names[s], addr, size))
        for w in why:
            print('       ' + w)
    else:
        print('ok   %s (%s, 0x%08x, %d bytes)' % (s, names[s], addr, size))
if checked == 0:
    print('FAIL: no //go:section .ramfuncs function of the module is linked in this image')
    sys.exit(2)
if edges:
    print('calls into flash, caller -> callee:')
    for (a, b), n in sorted(edges.items()):
        print('    %s -> %s%s' % (a.split('/')[-1], b.split('/')[-1], ' (x%d)' % n if n > 1 else ''))
print('%d functions checked, %d call sites into flash from %d callers to %d callees, %s' % (
    checked, sum(edges.values()), len({a for a, _ in edges}), len({b for _, b in edges}), 'FAILED' if fail else 'all ok'))
sys.exit(fail)
PY
	rc=$?
	[ $rc -gt $status ] && status=$rc
done
exit $status
