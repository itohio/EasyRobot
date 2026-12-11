#!/usr/bin/env bash
# check-dma-owner.sh: the DMA controller has one owner, x/devices/dma. No other Go file of the module names its registers.
#
# A land gate, in the convention of check-clock-owner.sh. It fails (exit 1) when any Go file outside x/devices/dma, tests and files of every
# build tag included, names, outside a comment,
#   - the device package's DMA registers or fields: rp.DMA, rp.DMA_..., rp.IRQ_DMA_...;
#   - the controller's base address, 0x50000000 (the form the RAM loop of the port once used).
# A device that moves data with DMA claims channels from x/devices/dma (dma.Chip) and uses their methods: Setup, Trigger, SetRead, SetWrite,
# SetCount, Count, Busy, Pending, ClearPending, Abort, EnableInterrupt, DisableInterrupt.
# It exits 0 when none is found, 1 when one is, 2 when it could not run (no python3, nothing to scan).
#
# What it does not prove: that nothing reaches the controller by another route (an address computed from another constant, the machine
# package's own DMA types). It catches the ways this code base has reached it.
#
#   scripts/check-dma-owner.sh
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
cd "$here" || exit 2
command -v python3 >/dev/null || { echo "check-dma-owner: python3 not found" >&2; exit 2; }
python3 - "$here" <<'PY'
import re, sys, pathlib

def code(src):
    """src without its comments; each comment is replaced by spaces and newlines so line numbers hold (strings and runes keep their // and /*)."""
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if c == '/' and src.startswith('//', i):
            j = src.find('\n', i)
            j = n if j < 0 else j
            out.append(' ' * (j - i)); i = j
        elif c == '/' and src.startswith('/*', i):
            j = src.find('*/', i + 2)
            j = n if j < 0 else j + 2
            out.append(re.sub(r'[^\n]', ' ', src[i:j])); i = j
        elif c == '`':
            j = src.find('`', i + 1)
            j = n if j < 0 else j + 1
            out.append(src[i:j]); i = j
        elif c in '"\'':
            j = i + 1
            while j < n and src[j] != c and src[j] != '\n':
                j += 2 if src[j] == '\\' else 1
            out.append(src[i:j + 1]); i = j + 1
        else:
            out.append(c); i += 1
    return ''.join(out)

root = pathlib.Path(sys.argv[1])
owner = root / 'x' / 'devices' / 'dma'
pattern = re.compile(r'\brp\.(IRQ_)?DMA\w*|\b0[xX]5000_?0000\b')
files = [f for f in sorted(root.rglob('*.go')) if '.git' not in f.parts and owner not in f.parents]
if len(files) < 100 or not list(owner.glob('*.go')):  # a wrong directory would make the check vacuous
    print(f"check-dma-owner: {len(files)} Go files outside the owner, {len(list(owner.glob('*.go')))} in it: nothing to check", file=sys.stderr)
    sys.exit(2)
bad = 0
for f in files:
    for no, line in enumerate(code(f.read_text(errors='replace')).split('\n'), 1):
        m = pattern.search(line)
        if m:
            print(f"FAIL: {f.relative_to(root)}:{no}: names the DMA controller: {m.group(0)}")
            bad = 1
if not bad:
    print(f"check-dma-owner: ok ({len(files)} Go files outside x/devices/dma name no DMA register and no DMA base address)")
sys.exit(bad)
PY
