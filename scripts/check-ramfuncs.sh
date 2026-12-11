#!/usr/bin/env bash
# check-ramfuncs.sh: the audio core's code must run from RAM. Builds an RP2040 image and, in the linked ELF:
#   1. finds the functions marked `//go:section .ramfuncs` in this repo (by the pragma) and takes those linked into RAM (0x20000000 and up)
#      as the roots; none linked is a failure;
#   2. follows every call from them into other RAM functions, and lists each function they call that is in flash. Allowed: failure paths
#      (runtime panics), runtime.Gosched (the non-polled branch of RP2040I2S.Next, unreachable with a polled port) and the compiler's memclr (a
#      window reset once a second, and a dropped block). Anything else, such as a helper that lost its pragma, is a fetch from flash in the
#      audio core's path and fails.
# It prints what it found and exits 1 on a failure. llvm-nm/llvm-objdump are looked for on PATH and in /opt/homebrew/opt/llvm/bin.
#   scripts/check-ramfuncs.sh [drivers/i2slpf]
set -u
cd "$(dirname "$0")/.."
IMG=${1:-drivers/i2slpf}
TARGET=${TARGET:-waveshare-rp2040-zero}
for t in llvm-nm llvm-objdump; do
	p=$(command -v "$t" || true)
	[ -z "$p" ] && [ -x "/opt/homebrew/opt/llvm/bin/$t" ] && p="/opt/homebrew/opt/llvm/bin/$t"
	[ -z "$p" ] && { echo "check-ramfuncs: $t not found" >&2; exit 2; }
	export "$(echo "$t" | tr a-z- A-Z_)=$p"
done
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
tinygo build -target "$TARGET" -o "$tmp/img.elf" "./$IMG" 2>"$tmp/build.log" || { cat "$tmp/build.log"; exit 2; }
"$LLVM_OBJDUMP" -d --no-show-raw-insn "$tmp/img.elf" >"$tmp/all.s"
python3 - "$tmp/all.s" <<'PY'
import collections, os, re, sys
ALLOWED = re.compile(r'^(runtime\.\w*[Pp]anic\w*|runtime\.Gosched|__aeabi_memclr\d*)$')
addr, calls, cur = {}, collections.defaultdict(set), None
for l in open(sys.argv[1]):
    m = re.match(r'([0-9a-f]{8}) <(.+)>:', l)
    if m:
        cur = m.group(2); addr[cur] = int(m.group(1), 16); continue
    m = re.match(r'\s*[0-9a-f]+:\s+(?:bl|b|b\.w)\s+0x[0-9a-f]+ <([^>+]+)>', l)
    if m and cur: calls[cur].add(re.sub(r'^__Thumbv6MABSLongThunk_', '', m.group(1)))
ram = lambda f: addr.get(f, 0) >= 0x20000000
# the functions with the pragma, by their Go name (a method is (*pkg.Type).Name or pkg.Type.Name in the symbol table)
names = set()
for root in ('x', 'drivers'):
    for d, _, files in os.walk(root):
        for f in files:
            if not f.endswith('.go') or f.endswith('_test.go'): continue
            lines = open(os.path.join(d, f), encoding='utf-8').read().split('\n')
            for i, l in enumerate(lines):
                if l.strip() == '//go:section .ramfuncs':
                    for m in lines[i + 1:i + 6]:
                        mm = re.match(r'func\s+(?:\([^)]*?(\w+)\)\s*)?(\w+)', m)
                        if mm: names.add(mm.group(2)); break
fail = 0
linked = {n for n in addr if re.search(r'(?:^|[.)])(\w+)$', n) and re.search(r'(?:^|[.)])(\w+)$', n).group(1) in names}
roots = sorted(n for n in linked if ram(n))
if not roots:
    print('FAIL: no function with the .ramfuncs pragma is linked into RAM'); sys.exit(1)
seen, flash = set(), collections.defaultdict(set)
st = list(roots)
while st:
    f = st.pop()
    if f in seen: continue
    seen.add(f)
    for c in calls.get(f, ()):
        if ram(c): st.append(c)
        else: flash[c].add(f)
for f in sorted(seen): print('RAM    %08x %s' % (addr[f], f.split('/')[-1]))
for c, by in sorted(flash.items()):
    ok = bool(ALLOWED.match(c))
    print('%s flash  %s  <- %s' % ('allowed' if ok else 'FAIL   ', c.split('/')[-1], ', '.join(sorted(b.split('/')[-1] for b in by))))
    fail += not ok
print('check-ramfuncs: %d RAM functions, %d flash callees, %d not allowed' % (len(seen), len(flash), fail))
sys.exit(1 if fail else 0)
PY
