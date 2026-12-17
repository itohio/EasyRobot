#!/usr/bin/env bash
# Proves that a clean `go get` of a PUSHED EasyRobot revision builds, the way a user who imports it finds it: a fresh module that depends on
# nothing but the module proxy, with no go.work, no replace and an empty module cache.
#
#   scripts/check-goget.sh [rev]
#
# rev is a commit hash or a branch or tag name on github.com/itohio/EasyRobot; the default is the hash of origin's main, from `git ls-remote`.
# WORKDIR is where the module and its module cache go (default: a fresh directory under $TMPDIR); the script deletes it when it ends, unless KEEP=1.
# The probe imports x/math/nav/mahony: it is pure Go (`go list -deps` shows no cgo file and no import of machine, device or any firmware
# package; the only third-party import is github.com/chewxy/math32), so it builds for the host and for TinyGo, and it is a package of EasyRobot's
# own module, so resolving it needs the module's go.mod (dndm and tinygui by version) to resolve as well.
# Prints the resolved EasyRobot, dndm and tinygui versions, and exits non-zero on the first failure.
# Fetches: the Go module proxy (proxy.golang.org) and, for modules it does not serve, the sources' GitHub repositories, read-only.
set -euo pipefail

repo=github.com/itohio/EasyRobot
rev=${1:-$(git ls-remote "https://$repo" refs/heads/main | cut -f1)}
[ -n "$rev" ] || { echo "check-goget: cannot resolve the revision" >&2; exit 1; }
work=${WORKDIR:-$(mktemp -d "${TMPDIR:-/tmp}/goget.XXXXXX")}
mkdir -p "$work"
cleanup() { if [ "${KEEP:-0}" = 1 ]; then echo "check-goget: kept $work"; else chmod -R u+w "$work" 2>/dev/null || true; rm -rf "$work"; fi; }
trap cleanup EXIT

export GOWORK=off GOFLAGS='' GOMODCACHE="$work/modcache" GOPATH="$work/gopath"
mkdir -p "$work/mod" && cd "$work/mod"

echo "== go get $repo@$rev"
go mod init example.com/goget
go get "$repo@$rev"
cat > main.go <<'GO'
package main

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/nav/mahony"
)

func main() { fmt.Printf("%T\n", mahony.Filter{}) }
GO
go mod tidy

echo "== host build"
go build -o "$work/goget" .
"$work/goget"

echo "== tinygo build (waveshare-rp2040-zero)"
tinygo build -target=waveshare-rp2040-zero -o "$work/x.uf2" .
echo "uf2 $(wc -c < "$work/x.uf2" | tr -d ' ') bytes"

echo "== resolved versions"
go list -m all | grep itohio
echo "check-goget: ok ($rev)"
