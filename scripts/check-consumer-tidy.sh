#!/usr/bin/env bash
# Proves that a module which requires THIS working tree can run `go mod tidy`, the way a consumer does it after a bump.
#
#   scripts/check-consumer-tidy.sh
#
# A scratch module (outside the repo; EasyRobot's go.mod is never touched) requires EasyRobot through a local `replace` to this tree and
# blank-imports every importable package of it: not `main`, not under `internal/`. `go mod tidy` resolves the imports of every file of every
# package it reaches under ALL build tags, so a stale import behind a tag (use_mt, linux, tinygo ...) fails here although the default build is
# green. Exits non-zero, with go's message, on the first failure.
# WORKDIR is where the scratch module goes (default: a fresh directory under $TMPDIR, deleted when the script ends unless KEEP=1).
# Module downloads use the normal module cache and GOPROXY; set GOFLAGS=-mod=mod only if your environment needs it.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
mod=$(cd "$root" && go list -m)
work=${WORKDIR:-$(mktemp -d "${TMPDIR:-/tmp}/consumertidy.XXXXXX")}
mkdir -p "$work"
cleanup() { if [ "${KEEP:-0}" = 1 ]; then echo "check-consumer-tidy: kept $work"; else chmod -R u+w "$work" 2>/dev/null || true; rm -rf "$work"; fi; }
trap cleanup EXIT

export GOWORK=off
pkgs=$(cd "$root" && go list -e -f '{{.ImportPath}} {{.Name}}' ./... | awk '$2 != "main" && $2 != "" && $1 !~ /\/internal(\/|$)/ {print $1}')
[ -n "$pkgs" ] || { echo "check-consumer-tidy: no importable package found" >&2; exit 1; }

cd "$work"
go mod init example.com/consumer >/dev/null 2>&1
go mod edit -require "$mod@v0.0.0" -replace "$mod=$root"
{
	echo "package consumer"
	echo
	echo "import ("
	for p in $pkgs; do printf '\t_ "%s"\n' "$p"; done
	echo ")"
} > consumer.go

echo "== go mod tidy in a consumer of $mod ($(echo "$pkgs" | wc -l | tr -d ' ') packages)"
go mod tidy
echo "check-consumer-tidy: ok"
