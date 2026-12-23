# Fast table trig, exp and log: specification (x/math/fast)

## Overview

Package `fast` replaces `math32.Sin/Cos/Exp/Log` in hot loops with table lookups, in float32 and in fixed point, built at run time by default or read from generated flash arrays under one build tag. Nothing is memoised. Package path `x/math/fast/`: `fast.go`, `fixed.go`, `build.go`, `source_rt.go`, `source_flash.go`, `tables_gen.go`, `gen.go`, `fast_test.go`, this file. Base: EasyRobot origin/main `07699ffc`. No code exists yet.

Decisions from the owner's answers (2026-12-17 14:01):
1. Table (nearest), Lerp, Angles, Exp and Log with lerp; no memo. Exp and Log are therefore lerp only: the sketch's nearest exp and log rows are not carried.
2. Size configurable; default 1024.
3. float32 and fixed point, both.
4. Run-time build by default, generated flash tables by a flag, both without boilerplate.
5. Concrete types in hot paths.
6. The ray-cast switch comes after the board numbers; kinematics only if the board shows the need.

Method and figures: the host sketch ( 4,194,304-point sweep, md5 `e85c536d0752a52b477ab566663bf851`). Labels: [S] sketch figure, host arm64; [R] read in the repo; [inf] inference, not measured.

## 1. Types (all concrete)

Float32 (input radians, or the value for Exp and Log):
```go
type Size int                                                 // table entries: a power of two >= 4
const (Size64 Size = 64; Size256 Size = 256; Size1024 Size = 1024; Size4096 Size = 4096; SizeDefault = Size1024)
type Table struct{ /* t []float32; mask, q int32; k float32 */ }   // nearest
func NewTable(n Size) *Table
func (t *Table) Sin(x float32) float32;  func (t *Table) Cos(x float32) float32;  func (t *Table) SinCos(x float32) (s, c float32)
type Lerp struct{ Table }                                     // linear interpolation, same methods
func NewLerp(n Size) *Lerp
type Angles struct{ Sin, Cos []float32 }                      // sin and cos of start+i*step, float64 inside
func NewAngles(n int, start, step float32) *Angles
type Exp struct{ /* lerp */ };  func NewExp(n Size) *Exp;  func (e *Exp) Call(x float32) float32
type Log struct{ /* lerp */ };  func NewLog(n Size) *Log;  func (l *Log) Call(x float32) float32
```
Fixed point (`fixed.go`), each with one doc comment naming its format:
```go
type AngleQ16 = int32      // radians in Q16.16: 1.0 = 65536
type Q15 = int32           // 1.0 = Q15One = 1<<15, the format of every gain in x/math/dsp/noise
type Q16 = int32           // 1.0 = 1<<16, the format of AngleQ16 and of ExpQ16/LogQ16 values
type TableQ15 struct{...}; func NewTableQ15(n Size) *TableQ15; Sin, Cos (a AngleQ16) Q15; SinCos
type LerpQ15  struct{ TableQ15 };  func NewLerpQ15(n Size) *LerpQ15       // same methods
type AnglesQ15 struct{ Sin, Cos []Q15 };  func NewAnglesQ15(n int, start, step float32) *AnglesQ15
type ExpQ16 struct{...};  func NewExpQ16(n Size) *ExpQ16;  func (e *ExpQ16) Call(x Q16) Q16
type LogQ16 struct{...};  func NewLogQ16(n Size) *LogQ16;  func (l *LogQ16) Call(x uint32) Q16   // x is Q16.16, > 0
```
Why each format (callers found by the desk read at a801fd20):
- **Q15 sin and cos:** every gain in `x/math/dsp/noise` is Q15 (`doc.go:6,66` `Q15One`; `Scale` takes a Q15 gain, `doc.go:83` [R]), so a result feeds `Scale` with no shift. A Q15 value cannot hold +1.0: sin of pi/2 is stored as 32767 (`Q15One-1`), error 3.05e-5. Stored as `int16` (half the flash of `int32`); returned as `int32`.
- **Q16.16 radians for the angle:** the §4 callers hold radians (ray-cast heading `raycast.go:151-152,391-392`; kinematics `legged.go:84-86`, `planar2dof.go:85-89`; `ease.go:57`) [R]. One quantum is 2^-16 rad = 1.53e-5 rad, half a Q15 step at slope 1, so angle rounding does not dominate. Range +-32768 rad, covering every int32; the wrap is a mask, so there is no domain limit in fixed point. A phase accumulator in turns (uint32) is not provided: no caller found [nc].
- **Q16.16 for Exp and Log:** the only fixed-point exp caller is `noise/events.go:41` (`expTab`, `-ln((i+0.5)/256)` in Q10, 256 entries [R]). Q16.16 covers u down to 2^-16 and ln to -11.09 at 2^-16 resolution, finer than that table; a caller needing Q10 shifts by 6. `ExpQ16(x)` returns `e^x` saturated: 0 when x < -11.09, `MaxInt32` when x >= 10.40 (result < 32768.0 in Q16.16). `LogQ16(0)` returns `MinInt32`.
- **Interface:** none exported. The sketch measured an interface call at 1.53 ns against 0.73 ns concrete for `Table.Sin` [S]. No caller swaps an implementation at run time (every caller found picks a size once, at construction); a caller that wants to swap defines its own one-method interface at its end.

## 2. Sizes, with maximum error
A size is a power of two >= 4; any other value panics in the constructor. Maximum error over [-4pi, 4pi] for sin and cos (cos within 1e-6 of sin), exp in [-80, 80] (relative), log in [1e-3, 1e3] (absolute) [S]:

| Size | doc comment: caller class | Table sin abs | Lerp sin abs | Exp lerp rel | Log lerp abs |
|---|---|---|---|---|---|
| `Size64` | UI, LED, sprites | 4.91e-2 | 1.21e-3 | 1.59e-5 | 3.04e-5 |
| `Size256` | control loops, gait | 1.23e-2 | 7.54e-5 | 2.08e-6 | 2.29e-6 |
| `Size1024` (default) | audio LFO, rays | 3.07e-3 | 4.79e-6 | 1.22e-6 | 5.95e-7 |
| `Size4096` | float32 noise floor | 7.68e-4 | 5.57e-7 | 1.18e-6 | 5.18e-7 |

Table error is pi/N and Lerp error is (2 pi/N)^2/8 [S]. The Lerp and Exp floors at 4096 are float32 rounding of `x*k` and `y-k` at |x| up to 4 pi and 80, not table error. Fixed point, measured by a throwaway sweep program (`go run .` in its scratch directory; its output is kept beside it and quoted in the ticket report), rounded UP to two significant digits. Angles: every int32 angle in [-4 pi, 4 pi] (1,647,099 points) and 2^22 evenly strided over the whole int32 range, against `math.Sincos(a/65536)`; `ExpQ16`: every int32 x from -726,819 to 681,394, against `math.Exp`; `LogQ16`: every x below 2^17 and 2^17 evenly spaced points in each higher binade, against `math.Log(x/65536)`. Each threshold is the larger of the sin and cos maxima:

| Size | TableQ15 abs | LerpQ15 abs | ExpQ16 rel, x >= 0 | ExpQ16 abs, x < 0 (result quanta) | LogQ16 abs |
|---|---|---|---|---|---|
| `Size64` | 5.0e-2 (measured 4.9087e-2) | 1.3e-3 (1.2378e-3) | 2.2e-5 (2.1960e-5) | 1.5 (1.425443) | 4.6e-5 (4.5389e-5) |
| `Size256` | 1.3e-2 (1.2291e-2) | 1.1e-4 (1.0804e-4) | 8.4e-6 (8.3842e-6) | 1.0 (0.999992) | 2.3e-5 (2.2714e-5) |
| `Size1024` | 3.1e-3 (3.0926e-3) | 5.0e-5 (4.9040e-5) | 7.6e-6 (7.5897e-6) | 1.0 (0.999992) | 2.3e-5 (2.2236e-5) |
| `Size4096` | 8.0e-4 (7.9951e-4) | 5.0e-5 (4.9040e-5) | 7.6e-6 (7.5897e-6) | 1.0 (0.999992) | 2.2e-5 (2.1908e-5) |

The `ExpQ16` rows measure relative error where the result is at least 1.0 (x >= 0) and absolute error in result quanta (1 quantum = 1.53e-5) where it is below 1.0 (x < 0, down to the saturation to 0 at x < -11.0904, which is where the 1.0 comes from); the 7.6e-6 floor is half a result quantum at x = 0. The 4096-entry `LerpQ15` figure is the Q15 rounding of the stored value and of the fraction, and the angle rounding at large angles (4.9e-5 over the whole int32 range, 3.1e-5 in [-4 pi, 4 pi]); the sweep figures are inside the analytic bounds above.

## 3. Run-time or flash tables (one constructor call either way)
- The caller writes `fast.NewLerp(fast.Size1024)` in both modes. **Default build:** `New*` builds the table once, on the heap, by `build.go` (float64 `math.Sin/Exp/Log`, rounded to the stored type).
- **`-tags fasttables`:** `source_flash.go` replaces `source_rt.go`; `New*` returns a struct whose slice points at the array in `tables_gen.go`: no heap, no boot-time computation, no copy.
- `tables_gen.go` is untagged, so one host test compares both sources without tags. It is written by `go generate ./x/math/fast` (`gen.go`, calling the same `build.go`), committed, and holds all four named sizes: per size N, float sin (4 N bytes), Q15 sin (2 N), exp and log (4 (N+1) each), ExpQ16 (4 (N+1)), LogQ16 (2 (N+1)). Unused arrays are expected to be dropped by the linker [inf]; item 6 measures it.
- **A size outside the generated set** (for example 512) under the tag: `New*` panics at construction with the size in the message. A run-time fallback would silently put a boot-time soft-float build and heap use back into the image the tag was chosen to avoid, and a build error is not possible for a run-time value. The default build accepts every power of two.
- **What a caller adds:** 0 files and 0 lines; one build flag, `-tags fasttables`, in the build command. A maintainer adds a size by editing the size list in `gen.go` and running `go generate`, with no change to callers.
- **Contract between the modes:** the same `build.go` function feeds `New*` (default) and `go generate`; item 5.3 is the test that keeps them equal.

## 4. Accuracy contract
Each row of §2 is a test threshold: the measured maximum of the sweep above, rounded up in the third digit, over the same 4,194,304 points and the same references. Table, Lerp, Exp and Log fail the test if any point exceeds it. Further thresholds:
- `Angles`: |sin - float32(math.Sin)| <= 6e-8 and the same for cos at every index [S: 3.0e-8].
- `AnglesQ15`: |value - round(32768 sin(start+i step))| <= 1 (a correctly rounded float64 value, off by at most one step because it is saturated at 32767).
- Fixed-point `TableQ15`, `LerpQ15`, `ExpQ16`, `LogQ16`: the thresholds of the §2 fixed-point table, over the sweep points described there; a point above its threshold fails the test.

## 5. Invariants (each a test)
1. **0 allocations per call** (`testing.AllocsPerRun`) for every method and constructor result, in both modes.
2. **Allocation only in `New*`**, and none at all under `fasttables` for a named size.
3. **Run-time and flash tables are bit-identical** for every named size and every format: `bytes.Equal` over the stored values of `build.go`'s output and `tables_gen.go`, plus one md5 over all arrays recorded in the test. The test runs under `GOARCH=arm64` and `GOARCH=amd64` with the same md5 (arm64 `math.Exp` is assembly, the TinyGo build is pure Go [inf]); a mismatch is a failing test, and a TinyGo table is compared on the board by the same md5 (item 6).
4. **Domain.** Float trig: |x| < 2^20 gives the §2 error. Outside it, or for NaN and +-Inf, the result is some entry of the table (the index is masked), never a panic, never outside [-1, 1]. `Exp.Call` is +Inf for x > 88.72 and 0 for x < -87.34 (float32 range); NaN gives NaN. `Log.Call` for 0, a negative, a denormal, Inf or NaN calls `math.Log` (exact, slow path). Fixed point: all `int32` angles are valid; `ExpQ16` and `LogQ16` saturate as in §1.
5. **Symmetry and range:** `Cos(x)` equals `Sin(x + pi/2)` entry-for-entry at every size (index offset N/4); sin and cos stay within [-1, 1] (Q15: [-32767, 32767]).

## 6. Platforms and measurements
- Host benchmarks (`go test -bench`, minimum of 25 runs) are labelled host arm64, as in the sketch; they are not MCU numbers.
- TinyGo builds of a probe program that calls every type, for `-target=waveshare-rp2040-zero` and `-target=esp32s3-generic`, with `-print-allocs`, in both modes (default and `-tags fasttables`): only the `New*` lines may allocate, and none under the tag. The report gives flash and RAM per target, mode and size (64 to 4096).
- Boot time per mode (the cost of the first `New*` for each size, in microseconds) and cycles per call (soft-float `math` against Table, Lerp, Exp, Log): needs a board; the probe also prints the table md5 of item 5.3.
- Until a board run exists, no cycle or boot-time figure is claimed.

## 7. Out of scope
- The kinematics switches: a later ticket, after the board numbers of item 6. The ray-cast switch is an option of `x/math/grid` (`NewRayDirectionsFast`, `RayCastFast`); the exact cast stays the default and the pinned one.
- Memoisation (`Memo`): dropped by the owner's answer 1; the host figures are in the sketch (hit 1.78 ns, miss 5.06 ns against 3.30 ns for `math.Sin`).
- A phase accumulator in turns, an `atan2` or `sqrt` table, and any type other than float32 and the Q formats above.
- The fixed-point sweep itself (ER-FAST-FIXED-SWEEP), and the board run.
