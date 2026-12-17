#!/usr/bin/env bash
# check-clock-owner.sh: the I2S port reads the system clock and writes none of it; the clock has one owner, x/devices/sysclock.
#
# A land gate, in the convention of check-ramfuncs.sh. It fails (exit 1) when
#   - the dependencies of ./x/devices/i2s contain x/devices/sysclock, on the host or in the TinyGo build (-target pico), where the files that
#     touch the chip are compiled: the port may import x/devices/sysfreq, which only reads, and nothing that can write a clock;
#   - any Go file in x/devices/i2s, tests and files of every build tag included, names CLOCKS, PLL_SYS or sysclock outside a comment (an
#     import path is a name, so an aliased or blank import of sysclock is caught, as is a register of the clock block);
#   - any Go file in x/devices/sysfreq calls .Set, .SetBits, .ClearBits or .ReplaceBits outside a comment: sysfreq only reads;
#   - the dependencies of ./x/devices/esp32i2s contain x/devices/sysclock (host, and the TinyGo builds for the S3 and the C6): the ESP port reads
#     the CPU clock through sysfreq and writes none;
#   - any Go file outside x/devices/sysclock, anywhere in the repository, tests included, names SetCPUFrequency or a register of the ESP clock
#     tree (CPU_PER_CONF, SYSCLK_CONF, any *_FREQ_CONF: SYSTEM on the S3, PCR on the C6) outside a comment: on the ESP, as on the RP2040, the clock
#     has one owner.
# It exits 0 when none of that is found, 1 when one is, 2 when it could not run (no go, no python3, no tinygo, nothing to scan).
#
# What it does not prove: that nothing moves the clock by another route (a pointer arithmetic into the register block, a package it
# depends on that does). The dependency check covers the second; the registers' writers are in x/devices/sysclock.
#
#   scripts/check-clock-owner.sh
# Environment: TINYGO_TARGET (default pico), SKIP_TINYGO=1 to check the host only. Run it with the same GOTOOLCHAIN, GOFLAGS and GOPROXY as a
# normal build.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
cd "$here" || exit 2
command -v go >/dev/null || { echo "check-clock-owner: go not found" >&2; exit 2; }
command -v python3 >/dev/null || { echo "check-clock-owner: python3 not found" >&2; exit 2; }
status=0
fail() { echo "FAIL: $*"; status=1; }

# 1. the dependencies
deps=$(go list -deps ./x/devices/i2s 2>&1) || { echo "$deps" >&2; exit 2; }
if echo "$deps" | grep -q '^github.com/itohio/EasyRobot/x/devices/sysclock$'; then fail "go list -deps ./x/devices/i2s (host) contains x/devices/sysclock"; fi
if [ "${SKIP_TINYGO:-0}" != 1 ]; then
	command -v tinygo >/dev/null || { echo "check-clock-owner: tinygo not found (SKIP_TINYGO=1 checks the host only)" >&2; exit 2; }
	tdeps=$(tinygo list -target "${TINYGO_TARGET:-pico}" -deps ./x/devices/i2s 2>&1) || { echo "$tdeps" >&2; exit 2; }
	echo "$tdeps" | grep -q '^github.com/itohio/EasyRobot/x/devices/i2s$' || { echo "check-clock-owner: tinygo list did not list x/devices/i2s" >&2; exit 2; }
	if echo "$tdeps" | grep -q '^github.com/itohio/EasyRobot/x/devices/sysclock$'; then fail "tinygo list -deps ./x/devices/i2s contains x/devices/sysclock"; fi
fi

# 1b. the ESP port's dependencies
edeps=$(go list -deps ./x/devices/esp32i2s 2>&1) || { echo "$edeps" >&2; exit 2; }
if echo "$edeps" | grep -q '^github.com/itohio/EasyRobot/x/devices/sysclock$'; then fail "go list -deps ./x/devices/esp32i2s (host) contains x/devices/sysclock"; fi
if [ "${SKIP_TINYGO:-0}" != 1 ]; then
	for t in esp32s3-generic xiao-esp32c6; do
		td=$(tinygo list -target "$t" -deps ./x/devices/esp32i2s 2>&1) || { echo "$td" >&2; exit 2; }
		echo "$td" | grep -q '^github.com/itohio/EasyRobot/x/devices/esp32i2s$' || { echo "check-clock-owner: tinygo list ($t) did not list x/devices/esp32i2s" >&2; exit 2; }
		if echo "$td" | grep -q '^github.com/itohio/EasyRobot/x/devices/sysclock$'; then fail "tinygo list -target $t -deps ./x/devices/esp32i2s contains x/devices/sysclock"; fi
	done
fi

# 2 and 3. the names, outside comments (a small Go lexer: strings, raw strings and runes keep their // and /*)
python3 - "$here" <<'PY'
import re, sys, pathlib

def code(src):
    """src without its comments; each comment is replaced by spaces and newlines so line numbers hold."""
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
bad = 0
def scan(pkg, pattern, what, minfiles):
    global bad
    files = sorted((root / pkg).glob('*.go'))
    if len(files) < minfiles:  # a wrong directory would make the check vacuous
        print(f"check-clock-owner: {pkg} has {len(files)} Go files, want at least {minfiles}", file=sys.stderr)
        sys.exit(2)
    for f in files:
        for no, line in enumerate(code(f.read_text()).split('\n'), 1):
            m = re.search(pattern, line)
            if m:
                print(f"FAIL: {f.relative_to(root)}:{no}: {what}: {m.group(0)}")
                bad = 1
scan('x/devices/i2s', r'\b(CLOCKS\w*|PLL_SYS\w*|sysclock\w*)', 'names the clock owner or its registers', 8)
scan('x/devices/sysfreq', r'\.(Set|SetBits|ClearBits|ReplaceBits)\s*\(', 'sysfreq writes a register', 2)

# 4. the ESP clock tree has one writer: no Go file outside x/devices/sysclock names TinyGo's setter or the registers it writes
def scan_tree(pattern, what, skip, minfiles):
    global bad
    files = [f for f in sorted(root.rglob('*.go')) if '.git' not in f.parts and skip not in f.relative_to(root).parents]
    if len(files) < minfiles:
        print(f"check-clock-owner: {len(files)} Go files scanned, want at least {minfiles}", file=sys.stderr)
        sys.exit(2)
    for f in files:
        for no, line in enumerate(code(f.read_text()).split('\n'), 1):
            m = re.search(pattern, line)
            if m:
                print(f"FAIL: {f.relative_to(root)}:{no}: {what}: {m.group(0)}")
                bad = 1
scan_tree(r'\b(SetCPUFrequency|CPU_PER_CONF\w*|SYSCLK_CONF\w*|\w*_FREQ_CONF\w*)', 'names the ESP clock setter or its registers', pathlib.Path('x/devices/sysclock'), 100)
sys.exit(bad)
PY
rc=$?
[ $rc -eq 2 ] && exit 2
[ $rc -ne 0 ] && status=1

if [ $status -eq 0 ]; then echo "check-clock-owner: ok (i2s and esp32i2s import no clock writer; i2s names no clock register; sysfreq calls no register write; nothing outside sysclock sets the ESP clock)"; fi
exit $status
