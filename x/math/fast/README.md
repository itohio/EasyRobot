# fast: table-based sin, cos, exp and log

`fast` replaces `math.Sin`, `math.Exp` and the like in hot loops with a table lookup, in float32 and in fixed point, with no
allocation per call. The method, the types and the accuracy contract are in `SPEC.md`; this file is the table to choose from.

## Pick a size

A size is the number of table entries for one period of sin (a power of two, 4 or more): `Size64`, `Size256`, `Size1024` (the
default, `SizeDefault`) or `Size4096`. A bigger table is more accurate and costs more memory; in the host runs below the time per call showed no trend with size.

| Size | Use | Why |
|---|---|---|
| `Size64` | UI, LED and sprite angles | `Lerp` sin error 1.2e-3; a 256-byte table |
| `Size256` | control loops and gait | `Lerp` sin error 7.5e-5; the table is 1 KiB |
| `Size1024` | audio LFOs and ray casts | `Lerp` sin error 4.8e-6, a 4 KiB table; the default |
| `Size4096` | where float32 rounding is the limit | `Lerp` error 5.6e-7; 16 KiB per sin table |

- **`Table` or `Lerp`.** `Table` returns the nearest entry (error about pi/N); `Lerp` interpolates linearly (error about
  (2 pi/N)^2/8), which at 1024 is 640 times smaller for a few ns more per call on the host. `Exp` and `Log` are lerp only.
- **Float or fixed point.** The fixed-point types take angles in Q16.16 radians (`AngleQ16`) and return Q15 (`TableQ15`,
  `LerpQ15`) or Q16.16 (`ExpQ16`, `LogQ16`), the formats of `x/math/dsp/noise`. They use `int16` tables, half the memory of the float ones.
- **Angles.** `Angles` and `AnglesQ15` precompute the sin and cos of `start + i*step`, once, for a scan or a ray fan; a frame
  then reads two numbers per angle.
- **Concrete types.** Call the concrete type in a loop; a call through an interface costs about twice a lookup (SPEC §1).
- **Range.** Float trig is accurate for |x| below 2^20 radians; beyond it, or for NaN and Inf, the result is some table entry,
  never a panic (SPEC §4). `ExpQ16` is 0 below x = -11.09 and `MaxInt32` from x = 10.40.

## Run-time tables or flash tables

By default each constructor builds its table on the heap when it runs: soft-float `math.Sin` calls at start-up (a filter table built this way
took 4.8 s to boot on the RP2040 before it was generated). Build with `-tags fasttables` and the
constructor points at a generated array in flash instead: no heap, no boot-time computation, no copy.

    tinygo build -target=waveshare-rp2040-zero -tags fasttables -o out.uf2 ./your/firmware

- The call in your code is the same in both modes: `fast.NewLerp(fast.Size1024)`. Only the four named sizes have a generated
  table; any other size panics under the tag with the size in the message (SPEC §3).
- `go generate ./x/math/fast` rewrites `tables_gen.go` from the same builders the default build uses; a test fails if the file is stale or
  if any generated entry differs from the run-time one by a bit.
- **Flash cost.** The tables of one size cost, in bytes, 20 N + 14 for all eight table kinds (N = 1024: 20,494); the last column
  of the accuracy table gives each. A linked image keeps only the arrays a constructor can reach: for one `NewLerp(Size1024)` the table is 4,096 B and the whole
  image gets smaller, 22,860 B to 19,004 B of flash, because the soft-float builder is no longer linked; `example/bench` (all eight types at 1024) adds 18,288 B on the RP2040 (the tables, less the 2,300 B of
  soft-float builder code that is no longer linked). If the size is chosen at run time, the image keeps the arrays of all four
  sizes: 108,856 B of tables (115,017 B of rodata in the probe, against 8,713 B in the default build), and no RAM.
- The arrays carry `//go:section .rodata.fasttables`. Without it TinyGo put them in `.data`, a copy in RAM, when the size was not a
  constant (108,988 B of data in the probe). Checked on the RP2040 and the ESP32-S3, not on other targets. On the ESP32-S3 the ELF has the arrays in `.rodata`
  (address 0x3c001bc8) and an empty `.data`, but TinyGo's `-size short` still counts them as data and RAM there (39,808 B against 11,608 B); read the ELF's sections, not that column.

## Accuracy and table memory

Error limits are the SPEC §2 thresholds the tests enforce, the measured maxima rounded up. "Measured" is the maximum over the
same sweeps (4,194,304 points for float; every angle in [-4pi, 4pi] plus 2^22 strided over int32, every x of ExpQ16's range, and every x below 2^17 plus 2^17 per binade for LogQ16), taken from a
run on host arm64 with the code of this commit. Cos is within 1e-6 of sin; the larger of the two is given.

| Type | Size | Error limit (SPEC) | Error measured | Table bytes: heap (run-time), flash (tag) |
|---|---|---|---|---|
| `Table` (abs, sin and cos, [-4pi, 4pi]) | 64 | 4.91e-02 | 4.91e-02 | 256 |
| `Table` (abs, sin and cos, [-4pi, 4pi]) | 256 | 1.23e-02 | 1.23e-02 | 1024 |
| `Table` (abs, sin and cos, [-4pi, 4pi]) | 1024 | 3.07e-03 | 3.07e-03 | 4096 |
| `Table` (abs, sin and cos, [-4pi, 4pi]) | 4096 | 7.68e-04 | 7.67e-04 | 16384 |
| `Lerp` (abs, sin and cos, [-4pi, 4pi]) | 64 | 1.21e-03 | 1.20e-03 | 256 |
| `Lerp` (abs, sin and cos, [-4pi, 4pi]) | 256 | 7.54e-05 | 7.53e-05 | 1024 |
| `Lerp` (abs, sin and cos, [-4pi, 4pi]) | 1024 | 4.79e-06 | 4.78e-06 | 4096 |
| `Lerp` (abs, sin and cos, [-4pi, 4pi]) | 4096 | 6.06e-07 | 6.06e-07 | 16384 |
| `Exp` (rel, [-80, 80]) | 64 | 1.59e-05 | 1.58e-05 | 260 |
| `Exp` (rel, [-80, 80]) | 256 | 2.08e-06 | 2.07e-06 | 1028 |
| `Exp` (rel, [-80, 80]) | 1024 | 1.22e-06 | 1.22e-06 | 4100 |
| `Exp` (rel, [-80, 80]) | 4096 | 1.18e-06 | 1.17e-06 | 16388 |
| `Log` (abs, [1e-3, 1e3]) | 64 | 3.04e-05 | 3.03e-05 | 260 |
| `Log` (abs, [1e-3, 1e3]) | 256 | 2.29e-06 | 2.28e-06 | 1028 |
| `Log` (abs, [1e-3, 1e3]) | 1024 | 5.95e-07 | 5.95e-07 | 4100 |
| `Log` (abs, [1e-3, 1e3]) | 4096 | 5.18e-07 | 5.18e-07 | 16388 |
| `TableQ15` (abs, sin and cos, all int32 angles) | 64 | 5.00e-02 | 4.91e-02 | 128 |
| `TableQ15` (abs, sin and cos, all int32 angles) | 256 | 1.30e-02 | 1.23e-02 | 512 |
| `TableQ15` (abs, sin and cos, all int32 angles) | 1024 | 3.10e-03 | 3.09e-03 | 2048 |
| `TableQ15` (abs, sin and cos, all int32 angles) | 4096 | 8.00e-04 | 8.00e-04 | 8192 |
| `LerpQ15` (abs, sin and cos, all int32 angles) | 64 | 1.30e-03 | 1.24e-03 | 128 |
| `LerpQ15` (abs, sin and cos, all int32 angles) | 256 | 1.10e-04 | 1.08e-04 | 512 |
| `LerpQ15` (abs, sin and cos, all int32 angles) | 1024 | 5.00e-05 | 4.90e-05 | 2048 |
| `LerpQ15` (abs, sin and cos, all int32 angles) | 4096 | 5.00e-05 | 4.90e-05 | 8192 |
| `ExpQ16` (rel (x >= 0) / quanta (x < 0)) | 64 | 2.20e-05 / 1.5 | 2.20e-05 / 1.425 | 260 |
| `ExpQ16` (rel (x >= 0) / quanta (x < 0)) | 256 | 8.40e-06 / 1.0 | 8.38e-06 / 1.000 | 1028 |
| `ExpQ16` (rel (x >= 0) / quanta (x < 0)) | 1024 | 7.60e-06 / 1.0 | 7.59e-06 / 1.000 | 4100 |
| `ExpQ16` (rel (x >= 0) / quanta (x < 0)) | 4096 | 7.60e-06 / 1.0 | 7.59e-06 / 1.000 | 16388 |
| `LogQ16` (abs, x > 0) | 64 | 4.60e-05 | 4.54e-05 | 130 |
| `LogQ16` (abs, x > 0) | 256 | 2.30e-05 | 2.27e-05 | 514 |
| `LogQ16` (abs, x > 0) | 1024 | 2.30e-05 | 2.22e-05 | 2050 |
| `LogQ16` (abs, x > 0) | 4096 | 2.20e-05 | 2.19e-05 | 8194 |

## Speed

Host arm64 (Apple M5), `go test -run '^$' -bench Ops -benchmem`, nanoseconds per call, "minimum of 25 runs (median of 5 runs)":
the minimum is SPEC §6's method, the median is the ticket's. **The machine was loaded** (load average 32 to 119 over the
runs, on 10 cores), so both are noisy: the 25 runs of `Table.SinCos` at 1024 ranged from 1.2 to 7.8 ns, and
several medians are not monotone in size. Read the `math` column against the others for the order of magnitude (by the minimum, a
float64 `math` call is about 7 to 12 ns, a `Table` lookup 1 to 3 ns and a `Lerp` 2 to 6 ns), not for a third digit. Every row allocates 0 bytes
and 0 times per call, in the default and the `fasttables` build (`-benchmem`). Each figure includes the loop's own indexed load and add. These are not microcontroller numbers: the RP2040 has no float64 hardware, so `math` costs far
more there, and the boards' cycle counts come later (the "Board cycles" column).

| Op | `math` call | 64 | 256 | 1024 | 4096 | Board cycles |
|---|---|---|---|---|---|---|
| `Table.Sin` | `math.Sin` 9.8 (21.9) | 1.8 (1.8) | 1.3 (2.7) | 1.5 (3.8) | 1.2 (3.8) | pending slot |
| `Table.Cos` | `math.Cos` 6.9 (6.8) | 1.1 (4.1) | 0.9 (6.2) | 1.1 (4.5) | 0.9 (2.0) | pending slot |
| `Table.SinCos` | `math.Sincos` 10.7 (18.1) | 1.5 (2.2) | 1.4 (1.3) | 1.2 (1.4) | 1.0 (1.2) | pending slot |
| `Lerp.Sin` | `math.Sin` 9.8 (21.9) | 2.8 (4.1) | 2.3 (9.9) | 2.0 (7.2) | 2.7 (4.7) | pending slot |
| `Lerp.Cos` | `math.Cos` 6.9 (6.8) | 2.8 (8.5) | 6.4 (10.0) | 4.2 (14.3) | 3.4 (20.2) | pending slot |
| `Lerp.SinCos` | `math.Sincos` 10.7 (18.1) | 5.0 (17.5) | 2.7 (41.5) | 3.8 (32.9) | 4.9 (31.5) | pending slot |
| `Exp.Call` | `math.Exp` 7.2 (13.3) | 4.2 (20.0) | 4.3 (4.9) | 3.8 (6.2) | 3.9 (11.9) | pending slot |
| `Log.Call` | `math.Log` 11.8 (9.6) | 1.8 (10.3) | 1.8 (7.2) | 1.7 (5.5) | 1.8 (8.7) | pending slot |
| `TableQ15.Sin` | `math.Sin` 9.8 (21.9) | 0.8 (5.8) | 0.8 (6.8) | 0.8 (6.1) | 1.1 (4.5) | pending slot |
| `TableQ15.Cos` | `math.Cos` 6.9 (6.8) | 0.9 (3.4) | 0.9 (7.1) | 1.0 (6.0) | 1.0 (5.5) | pending slot |
| `TableQ15.SinCos` | `math.Sincos` 10.7 (18.1) | 1.1 (4.7) | 1.1 (6.9) | 1.1 (7.1) | 1.1 (8.5) | pending slot |
| `LerpQ15.Sin` | `math.Sin` 9.8 (21.9) | 1.5 (14.0) | 1.6 (9.6) | 1.4 (8.5) | 1.4 (7.3) | pending slot |
| `LerpQ15.Cos` | `math.Cos` 6.9 (6.8) | 2.2 (11.3) | 2.3 (11.4) | 2.4 (7.8) | 3.0 (5.2) | pending slot |
| `LerpQ15.SinCos` | `math.Sincos` 10.7 (18.1) | 2.9 (6.9) | 2.8 (9.0) | 2.6 (10.1) | 2.2 (16.9) | pending slot |
| `ExpQ16.Call` | `math.Exp` 7.2 (13.3) | 2.1 (34.1) | 2.1 (38.9) | 2.1 (37.2) | 2.0 (53.0) | pending slot |
| `LogQ16.Call` | `math.Log` 11.8 (9.6) | 1.9 (47.8) | 1.8 (12.5) | 3.3 (75.6) | 4.3 (85.9) | pending slot |
| `Angles` (read of one sin and cos, no size) | - | 1.1 (3.3) | | | | pending slot |
| `AnglesQ15` (read, no size) | - | 0.5 (3.8) | | | | pending slot |

## The board program

`example/bench` times every type on a target and prints one line per type, `name calls microseconds`:

    tinygo flash -target=waveshare-rp2040-zero ./x/math/fast/example/bench
    tinygo flash -target=waveshare-rp2040-zero -tags fasttables ./x/math/fast/example/bench

It times with `time.Now`, so the same file builds for the ESP32-S3 (`-target=esp32s3-generic`); `-size short` and
`-print-allocs=fast` give flash, RAM and allocations. Nothing allocates after the setup at the top of `main`. Change `size` in the
file to compare sizes. Board numbers are not in this table yet (pending slot).
