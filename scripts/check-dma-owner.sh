#!/usr/bin/env bash
# check-dma-owner.sh: the DMA controller and the PIO block each have one owner, x/devices/dma and x/devices/pio. No other Go file of the module
# names their registers.
#
# - GDMA of the ESP32-S3 (owner x/devices/esp32s3/gdma): esp.DMA, esp.DMA_..., esp.IRQ_DMA_..., the controller's clock gate and reset
#   esp.SYSTEM_PERIP_CLK_EN1_DMA_CLK_EN / esp.SYSTEM_PERIP_RST_EN1_DMA_RST and their SYSTEM setters and getters, and the base address 0x6003F000.
#   A package that has not moved to it yet is listed in WAIVERS below with the ticket that removes it; the script says how many files it skipped.
# A land gate, in the convention of check-clock-owner.sh. It fails (exit 1) when any Go file outside the owner's directory, tests and files of
# every build tag included, names, outside a comment,
#   - DMA (owner x/devices/dma): the device package's DMA registers or fields rp.DMA, rp.DMA_..., rp.IRQ_DMA_..., its peripheral reset
#     rp.RESETS_RESET_DMA, and the controller's base address 0x50000000;
#   - PIO (owner x/devices/pio): rp.PIO0, rp.PIO1, rp.PIO0_..., rp.IRQ_PIO..., the peripheral resets rp.RESETS_RESET_PIO0/1, the pin function
#     machine.PinPIO0/1, and the base addresses 0x50200000 and 0x50300000.
# A device that moves data with DMA claims channels from x/devices/dma (dma.Chip) and a device that runs a PIO program claims state machines and
# instruction slots from x/devices/pio (pio.PIO0), and both use the claim's methods.
# It exits 0 when none is found, 1 when one is, 2 when it could not run (no python3, nothing to scan).
#
# What it does not prove: that nothing reaches a block by another route (an address computed from another constant, the machine package's own
# types). It catches the ways this code base has reached them.
#
#   scripts/check-dma-owner.sh [ROOT]        ROOT defaults to the repository this script is in (a test passes a fixture tree)
#   CHECK_DMA_MIN_FILES=N                    below this many Go files outside an owner the check refuses to run (default 100: a wrong ROOT
#                                            would make it vacuous); a fixture tree lowers it
set -u
here=$(cd "${1:-$(dirname "$0")/..}" && pwd)
cd "$here" || exit 2
command -v python3 >/dev/null || { echo "check-dma-owner: python3 not found" >&2; exit 2; }
python3 - "$here" "${CHECK_DMA_MIN_FILES:-100}" <<'PY'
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
min_files = int(sys.argv[2])
# Packages that still name a controller's registers, by owner, until the ticket named in the reason moves them. Each entry is a directory.
WAIVERS = {
    'x/devices/esp32s3/gdma': [('x/devices/camera/esp32s3cam', 'ER-S3SPLIT-D3: the camera is handed a channel')],
}
owners = [
    ('x/devices/dma', 'DMA', re.compile(r'\brp\.(IRQ_)?DMA\w*|\brp\.RESETS_RESET_DMA\b|\b0[xX]5000_?0000\b')),
    ('x/devices/esp32s3/gdma', 'GDMA', re.compile(r'\besp\.(IRQ_)?DMA\w*|\besp\.SYSTEM\.\w*DMA_(CLK_EN|RST)\w*|\besp\.SYSTEM_\w*DMA_(CLK_EN|RST)\b|\b0[xX]6003_?[fF]000\b')),
    ('x/devices/pio', 'PIO', re.compile(r'\brp\.(IRQ_)?PIO\d?\w*|\brp\.RESETS_RESET_PIO\d\b|\bmachine\.PinPIO\d\b|\b0[xX]50[23]0_?0000\b')),
]
allfiles = [f for f in sorted(root.rglob('*.go')) if '.git' not in f.parts]
bad = 0
summary = []
for pkg, what, pattern in owners:
    owner = root.joinpath(*pkg.split('/'))
    waived = [root.joinpath(*w.split('/')) for w, _ in WAIVERS.get(pkg, [])]
    files = [f for f in allfiles if owner not in f.parents and not any(w in f.parents for w in waived)]
    skipped = len([f for f in allfiles if any(w in f.parents for w in waived)])
    if len(files) < min_files or not list(owner.glob('*.go')):  # a wrong directory would make the check vacuous
        print(f"check-dma-owner: {len(files)} Go files outside {pkg}, {len(list(owner.glob('*.go')))} in it: nothing to check", file=sys.stderr)
        sys.exit(2)
    for f in files:
        for no, line in enumerate(code(f.read_text(errors='replace')).split('\n'), 1):
            m = pattern.search(line)
            if m:
                print(f"FAIL: {f.relative_to(root)}:{no}: names the {what} block outside {pkg}: {m.group(0)}")
                bad = 1
    summary.append(f"{len(files)} Go files outside {pkg} name no {what} register, reset or base address" + (f" ({skipped} waived: " + "; ".join(f"{w} until {r}" for w, r in WAIVERS[pkg]) + ")" if skipped else ""))
if not bad:
    print("check-dma-owner: ok (" + "; ".join(summary) + ")")
sys.exit(bad)
PY
