---
type: module
group: "IO, camera, vision"
status: partial
tags: [easyrobot, crypto, deleted]
workstream: [W1]
packages: [x/crypto]
test_result: none
evidence: "x/store, x/plugin, x/options, x/logger and internal/concurrency deleted in ER-cleanup (approved); crypto probe → zero-length keys (2026-11-09)"
---
# store-and-plugin — what remains: `x/crypto`

**History.** This note covered the support packages of the deprecated `x/pipeline`: `x/store` (a typed-key value bag), `x/plugin` (a name → builder registry), `x/options` (`func(interface{})` options), `x/logger` (a zerolog wrapper) and `internal/concurrency` (a `go f()` shim). They were deleted in ER-cleanup (deletion approved). The deletion followed `x/pipeline/DEPRECATED.md` ("Pipeline, Plugin, Store will be replaced by dndm package and associated patterns"), after a grep found no importer outside the deleted cluster. Their defects (FQDN code collision, ignored patterns, a registry deadlock, stale tests) went with them.

**What remains:** `x/crypto` (55 lines, no tests, no importers): ed25519 `New`, `FromSeed`, `FromReader`, base58 `PubKey.String`, redacted `PrivKey.String`.

## Algorithms

<!-- vault:algorithms h=f56d515d3b10 -->

No algorithm notes belong to this module.

<!-- /vault:algorithms -->

## Defects

- **`crypto.FromSeed` returned empty keys** (`copy` into nil slices) and `New()` discarded the error — fixed in ER-READ-CODE-7 (`FromSeed` converts the generator's keys, `New` panics on an error); `PrivKey` now prints `PrivKey(redacted, N bytes)` under every fmt verb. Still open: `FromReader` uses single `Read` calls instead of `io.ReadFull` and checks nothing about the pair.

## API notes (ease of use, composability)

- `x/crypto` looks like an identity/signing helper for dndm-style peers but is unused (its key generation now works). Either wire it in or delete it together with a decision on dndm's identity layer ([[dndm-and-protobuf]]).

## TODOs

Module-level items only.

- [ ] Fix `FromSeed` (allocate or return the generated keys directly) and propagate the error from `New`, or delete `x/crypto` — x/crypto/crypto.go:17-31 #p1 #backlog
