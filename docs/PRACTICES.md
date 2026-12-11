# EasyRobot practices (hand-written era)

Extracted from the owner's own hand-written commits (ER-PRACTICES-1, branch `er-practices-1`, from `main` 15cdea3e). Every rule cites a file and line at a named commit. Nothing here is invented: where the hand-written history is silent, the section says so. Commit hashes are full-tree states; line numbers were read with `git show <commit>:<path>` or `git grep -n <commit>`.

## 0. The boundary

**Hand-written set (used for every rule below):** commits authored by the owner (`Andrius Mikonis`, and `FoxIS` under the same address `andrius.mikonis@gmail.com`) up to and including `514e6d94` (2022-01-22), plus `6d2f6407` (2025-01-20). Each is taken as hand-written because its message carries no AI marker and its style matches the rest of that era; I did not verify each commit's authorship beyond that. The first commit of the 2021 sequence is `d13120b9` (2021-08-10).

**Boundary:** the last hand-written commit before AI tooling is `6d2f6407` (2025-01-20, `add: misc`, 28 lines, a comment in `cmd/reader/main.go`). The first commit that sets up an AI tool is `633f9d78` (2025-11-02, FoxIS, `add: cursor specs`: 7 `SPEC.md` files, 2070 insertions), followed by `4af0cf22` (2025-11-02, `add: cursor rules`: `.cursorrules`, `DESIGN.md`, two `SPEC.md`, 960 insertions). That they are AI-assisted is inferred from the Cursor rules and specs, not stated in either message. Between `6d2f6407` and `633f9d78` sits one other commit, `6bb163ad` (2025-11-02, `chore: remove vendor`, 675 files, 267,793 deletions); it is neither hand-written nor AI-set-up and is excluded. From 2025-11-03 the owner's own messages say so: `63bba32b` "chore: ai does mundane code generation" (1079 deletions: `pkg/core/math/gen/mat.tpl`, `vec.tpl`, and their `.json`, removing the hand-written generator inputs), `ceaeec1c` "add: cursor vector/matrix primitives" (11 files, 1364 insertions), `e7834960` "fix: cursor kinematics". The tree is marked AI-assisted by a `Co-authored-by: Cursor <cursoragent@cursor.com>` trailer on `abb5c9cc` (2026-05-12, FoxIS, CRSF library); from then on most of the 2026-11 history is ticket-driven.

**Uncertain, excluded:** `0b4db604` "chore: port teniu" (2025-11-02, 23 files, 4132 insertions, no body, dated after `4af0cf22`). Its message says it is a port of a repository called teniu; git cannot tell me whether that source was hand-written or AI-written. It is not in the hand-written set.

**Gap:** between `6d2f6407` (2025-01-20) and `633f9d78` (2025-11-02) the only commit in this repository is `6bb163ad` (vendor removal, above). The hand-written set is therefore small: 35 commits to 2022-02-01 and one in 2025. Its evidence is the 2021–2022 tree.

**Evidence, hand side (4+ commits):** `794af2d1` (2021-08-12, FoxIS, `ADD: PID controller`), `8ccbcfbc` (2022-01-02, `FIX: Many changes`, the tree at this point is the reference for the rules below), `514e6d94` (2022-01-22, `ADD: Examples`), `6d2f6407` (2025-01-20, `add: misc`), `d13120b9` (2021-08-10, `Initial commit`).

**Evidence, AI side (4+ commits):** `4af0cf22`, `633f9d78` (2025-11-02, `add: cursor specs`), `ceaeec1c`, `63bba32b`, `e7834960` (2025-11-03), `abb5c9cc` (2026-05-12, Cursor trailer).

## 1. Package layout and layering

Packages live under `pkg/`, split by layer; programs under `cmd/`; hidden helpers under `internal/`. Layering as of `8ccbcfbc`:

- `pkg/core/` — maths (`math/vec`, `math/mat`, `math/filter/...`), `pipeline`, `transport`, `store`, `options`, `plugin`, `logger`, `crypto`.
- `pkg/robot/` — `kinematics`, `actuator` (with `servos`), `transport`, `proto`.
- `pkg/vision/` — `reader`, `writer`, `transform`, `extract`, `display`.
- `pkg/backend/` — optional backends (`gocv.go`, `image.go`).
- `cmd/fw/<device>/main.go` — firmware for one board, e.g. `cmd/fw/manipulator/main.go` (`cmd/fw/limb/main.go` in `17f8b12b`).
- `cmd/<tool>/main.go` — host programs (`cmd/nats/` in `514e6d94`, `cmd/reader/main.go` in `6d2f6407`).

Examples: `8ccbcfbc:pkg/core/pipeline/step.go:1` (core pipeline does not import robot code); `8ccbcfbc:cmd/fw/manipulator/main.go:5-16` (firmware imports `pkg/robot/...` and `pkg/core/math/...`, nothing else from `cmd/`).

## 2. Naming

- **Packages:** one lower-case word, no underscores: `mat`, `vec`, `pid`, `ahrs`, `options`, `pipeline`, `servos`. Example: `794af2d1:pkg/core/math/filter/pid/pid.go:1`.
- **Constructors:** `New<Type>` returns the value type, with a dimension or variant suffix when there are several: `pid.New(...) PID` (`pid.go:17`), `New1D(...) PID1D` (`pid/pid1d.go`), `New3x3(...)` for `Matrix3x3` (used at `8ccbcfbc:pkg/core/math/mat/mat3x3_full_test.go:26`), `NewMadgwick(opts ...Option) AHRS` (`8ccbcfbc:pkg/core/math/filter/ahrs/madgwick.go:15`).
- **Types:** exported CamelCase with the dimension as a suffix: `Matrix3x3`, `VAJ1D`, `PID1D`, `AHRS`.
- **Files:** lower-case with underscores where needed: `mat3x3_full_test.go`, `pid1d.go`, `madgwick.go`, `schemapb_test.go`.
- **Sentinel errors:** `Err` + CamelCase, package-level `var`: `ErrEOS`, `ErrDrop` (`8ccbcfbc:pkg/core/pipeline/step.go:12-13`), `ErrNilOutput`, `ErrTooFew` (`pipeline.go:13-14`).
- **Test names:** `Test<Type>_<Method>`: `TestMatrix3x3_Flat` (`mat3x3_full_test.go:10`).

## 3. Interface style

- Interfaces are declared in the package that owns the concept, next to the implementations: `Step` in `pipeline/step.go:17-22` (four methods), `AHRS` in `ahrs/ahrs.go:5` with its methods listed in the body, `Filter` and `Filter1D` in `filter/filter.go:5,13`.
- Keep them small: `Step` has four methods (`In`, `Out`, `Run`, `Reset`); optional capabilities are separate small interfaces: `NamedStep` (`Name()`), `MarshallableStep` (embeds `Step`), `StepConfigurator` (`step.go:24-38`).
- Functions take concrete types where the parameter is data (`vec.Vector`, `mat.Matrix3x3`); interfaces are returned by constructors (`NewMadgwick` returns `AHRS`).

## 4. Devices and drivers

**Not in the hand-written set:** there is no `drivers/` and no `x/devices/` directory in `8ccbcfbc` or `6d2f6407` (checked with `git ls-tree`). I found no hand-written device driver, bus, buffer or lifetime rules. The only hand-written hardware code is firmware and an actuator option set:

- **Configuration by option funcs:** `servos.NewMotorConfig(opts ...options.Option) Motor` (`8ccbcfbc:pkg/robot/actuator/servos/servos.go:34`) and `WithPin(pin uint32) options.Option` (`servos/option.go:7`). Pins are passed as `uint32`, converted from `machine.Pin` at the call site: `cmd/fw/manipulator/main.go:20-22`.
- **Firmware is a `main` package** in `cmd/fw/<device>/`, with a `go:generate` line that flashes it: `//go:generate tinygo flash -target=xiao -tags logless` (`8ccbcfbc:cmd/fw/manipulator/main.go:3`).
- **Firmware state** is package-level `var`s guarded by a plain `sync.Mutex` (`manipulator/main.go:18-32`, `motionLock` at line 31).

## 5. Options and configuration

Two forms exist in the hand-written tree; both use functional options named `Option` with `With<Field>` helpers.

- **Generic:** `type Option func(cfg interface{})` plus `ApplyOptions(ptr, opts...)` (`8ccbcfbc:pkg/core/options/options.go:3,6`).
- **Typed, per package:** `type Option func(cfg *Options)` (`8ccbcfbc:pkg/core/math/filter/ahrs/options.go:10`), used by `NewMadgwick` and `NewMahony`.

Both forms are in use. The hand-written tree does not say which to prefer: the typed form appears where a package has one config struct (`ahrs`), the generic form in `pipeline` steps (`8ccbcfbc:pkg/core/pipeline/example.processor.embed/example.go:19`). Which one applies is a finding for ER-AUDIT-1, not a rule.

## 6. Error handling

- **Invariants by panic:** constructors and `Init`/`Update` panic on length mismatch, with the bare constant `panic(-1)`: `794af2d1:pkg/core/math/filter/pid/pid.go:20,33,45`. This is the practice as written; the message-less value is a finding for ER-AUDIT-1.
- **Errors as values for I/O and pipelines:** functions return `error` (`8ccbcfbc:pkg/core/pipeline/pipeline.go:13-14` sentinels; `cmd` generators return `error`). Sentinels are compared, not wrapped.
- **`panic(err)` in tests and setup**, not in library code: `8ccbcfbc:pkg/core/transport/schemapb_test.go:91,105`.

## 7. Tests

- **Location:** in the same package (`package mat`, not `mat_test`): `8ccbcfbc:pkg/core/math/mat/mat3x3_full_test.go:1`.
- **Style:** table-driven, one struct slice per test with `name`, `init`, `inspect`, `args`, `want` fields: `mat3x3_full_test.go:14-` (23 of 25 `Test`-bearing files in `8ccbcfbc` use `tests := []struct`).
- **Comparison:** `reflect.DeepEqual` on the result (`mat3x3_full_test.go:4` imports `reflect`).
- **Benchmarks:** separate `benchmark_test.go` files next to the package: `pkg/core/math/vec/benchmark_test.go`, `pkg/core/math/mat/benchmark_test.go`.
- **Target:** host only in the hand-written set. No hardware-in-the-loop tests exist there; not measured for `6d2f6407`.

## 8. Comments and docs

- **Package and directory READMEs** describe architecture in prose and name the layers: `8ccbcfbc:README.md` (sections "Architecture", "Plugin system", "Backend implementations"), `pkg/core/README.md`, `pkg/robot/README.md`.
- **Design proposals** are block comments inside the code they concern, with headers in `*****` style: `6d2f6407:cmd/reader/main.go:108-132` ("Feedback proposal", "API Proposal", "Extreme proposal").
- **Generator source is kept next to the output:** `//go:generate go run ../../../cmd/codegen -i gen/vec.tpl -c gen/vec.json` (`8ccbcfbc:pkg/core/math/math.go:5-6`). The generator itself is `a442b8d5` (2021-08-12, `ADD: Code generation tool`). The owner removed the templates in `63bba32b`; `git ls-tree HEAD pkg/core/math/gen/` is empty.
- Doc comments on exported identifiers were not sampled systematically; no rule is stated for them.

## 9. Not found in the hand-written set

- Device driver lifecycle (open/close, `Stop`, re-entrancy), bus configuration structs, DMA or buffer ownership, and pin maps as data. These first appear after the boundary (`961bc38d`, 2025-11-12, creates `drivers/`; `df5e378c`, 2025-11-13, creates `x/devices/`) and are AI-era material, so they cannot be a hand-written practice.
- Concurrency rules beyond the single `sync.Mutex` in `manipulator/main.go`.

## Method and limits

- Commits enumerated with `git log --format` on `main` 15cdea3e; authors counted with `git log --format='%an'` (530 `Andrius Mikonis`, 97 `FoxIS`, one email for both).
- Line numbers from `git show <commit>:<path>` and `git grep -n <commit>`; the shown `794af2d1` lines for `pid.go` are the commit where it was added.
- The hand-written set is small (about 35 commits, of which four carry code of substance). Rules marked "as written" describe that code, not a judgement that it is good.
- No code changed. The worktree holds this file alone.
