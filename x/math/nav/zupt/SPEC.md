# zupt: a no-feedback rest wrapper around eskf

Package `x/math/nav/zupt`. Status: spec, 2026-12-17 [ER-ZUPT-2]. Replaces the design of ER-ZUPT-1 (branch `er-zupt`, kept as reference only), which wrote eskf's `V` and `P` from outside.

## Why

`eskf` is pure dead reckoning (ce789015): "it decides nothing... nothing fed back from outside". A body held still drifts: its position has no fix, an acceleration error δa moves it by ½·δa·t². The owner's answer (desk/2026-12-17-tufty-rest.md, 15:55): the rest logic lives in a brick **outside** the filter, and the filter never receives anything back. zupt is that brick, in the shape of the owner's `x/math/nav/estimator` (ce789015): an `estimator.Motion`, so a consumer that holds a `Motion` can hold a zupt wrapper instead of an eskf.

## Interface

```go
type Filter struct{ ... }                      // a value; no allocation after Init

func DefaultConfig() Config
func Init(z *Filter, inner estimator.Motion, c Config) error   // ErrConfig: invalid c, or inner nil; *z is left as it was
func New(inner estimator.Motion, c Config) (Filter, error)

// estimator.Motion:
func (z *Filter) Update(dt float32, acc, gyro [3]float32) error // forwards the sample to inner.Update; its error (estimator.ErrSample) is returned, nothing here touched
func (z *Filter) Attitude() [4]float32          // inner's
func (z *Filter) Ready() bool                   // inner's
func (z *Filter) Velocity() [3]float32          // the output rule below
func (z *Filter) Position() [3]float32          // the output rule below
func (z *Filter) Resting() bool
```

zupt **reads** `inner` through the `estimator.Motion` interface only: `Update` (the same sample the caller gave it, not zupt's output), `Velocity()`, `Position()`, `Attitude()`, `Ready()`. It never writes a field of the wrapped filter, never takes the concrete `*eskf.Filter`, and does not import package `eskf`. The caller holds the inner filter and may read it directly; the wrapper's `Update` is what feeds it.

## Rest

Rest is judged from the sample and from the wrapped estimator's public output. A body is at rest after it has looked still for `StillTime`; the rest ends on the first sample that does not.

Looks still = all of:

1. **quiet:** the rate, less `Config.GyroBias`, low-passed with time constant `GyroTime`, has a norm under `StillGyro`;
2. **steady** (the instant test): the force low-passed over `ForceTime` (a tremor average) is within `StillForce` of the force low-passed over `AvgTime`;
3. **windowed** (the window test), over the last `Window` seconds, in two halves, the older and the newer:
   - (i) the **world acceleration** a = R(q)·f − g·ẑ, with q the wrapped `Attitude()`, f the sample's force and g = `Config.Gravity`: the mean over the newer half differs from the mean over the older half by less than `StepAccel`. A constant bias (a tilt error, an accelerometer offset) is in both means and cancels; a stroke's two lobes, of opposite sign, are not. (An absolute mean test cannot be set from the noise: the wrapped filter's own bias leaves 0.04 m/s² of residual acceleration at rest, the size of a gentle stroke.)
   - (ii) the **velocity change**: the wrapped velocity's second difference v(now) − 2·v(half a window ago) + v(a window ago) is under `StepVel`: the integral of (i)'s difference, from the wrapped estimator's own integration, with a constant drift's slope removed;
4. **slow, or long enough:** the output speed is at most `MoveSpeed`; a body faster than that that merely looks still is a stroke's middle, so rest then needs `MaxGlide` of looking still instead of `StillTime`.

The rest also ends on 1 or 2 failing (a push, a turn, a stroke's strong part: at once) or on 3 failing (a gentle stroke: after the window has seen enough of its lobes).

`Config.GyroBias` is the calibration's gyro bias (zero without one), not learnt at rest: a slow turn would be learnt as bias. `Config.Gravity` is the local gravity as the accelerometer reads it at rest, the same number `eskf.Config.Gravity` takes (eskf's doc: the calibration's mean |f| at rest, StandardGravity without one). The tests set both from the sensor model's |f| at rest: `Gravity = sqrt(off_x² + off_y² + (g + off_z)²)`, the accelerometer offset in it, for the "calibrated" runs, and leave `StandardGravity` for the "uncalibrated" ones.

## Output rule

Let vE and pE be the wrapped `Velocity()` and `Position()` after this sample. zupt keeps vOff (a velocity offset), pOut (its position) and pPrev (the wrapped position at the last sample).

- **At rest:** `Velocity()` is 0 and `Position()` is held at pOut. vOff follows vE.
- **In motion:** `Velocity()` = vE − vOff. `Position()`: pOut moves each sample by the wrapped position's change over the sample, less the offset's own integration: `pOut += (pE − pPrev) − vOff·dt`. That is the wrapped position less the position offset accumulated since the rest ended.
- **When the rest ends,** the stroke has been under way for a while without the tests seeing it. The offsets are taken from the wrapped values `lag` samples ago, before it: vL, pL. `lag` is `ExitLag` when the instant tests ended the rest and the whole window when the window test did (a gentle stroke is seen late), at most the samples the rest has lasted. The wrapped drift in the rest before that, aD = (vL − v(a window before vL)) / window, is read from the ring, and the offsets become: `vOff = vL + aD·lag·dt`; `pOut += (pE − pL) − vL·lag·dt − ½·aD·(lag·dt)²`. aD is only used across the lag, not carried on: with a noise-only wrapped velocity (a random walk, no drift) a carried slope was wrong by as much as the stroke (measured: 21 % mean error on 10 cm in 2 s).
- Before the first rest vOff is zero and pOut follows inner.

Nothing of this goes back into inner: inner's own velocity and position keep drifting inside it.

## Code

`Filter.Update` reads as detect, then correct. The rest test is `restDetector` (rest.go: the low-passes, the hold, the quiet and steady tests and the verdict); the window test and the last `Window` seconds of the wrapped estimator's output are `window` (window.go); the output rule above is `Filter.endRest`, `Filter.follow` and the held branch in zupt.go. All three are unexported; the interface above is the only API.

## Constants (named, with doc comments in the code)

| Name | Default | Meaning |
|---|---|---|
| `GyroBias` | 0 | the calibration's gyro bias, rad/s |
| `Gravity` | 9.80665 | local gravity as read at rest, m/s² |
| `StillGyro` | 0.05 rad/s | quiet gyro |
| `GyroTime` | 0.1 s | the rate's low-pass |
| `StillForce` | 0.1 m/s² | steady force (instant test): short average within this of the long |
| `ForceTime` | 0.05 s | the short average |
| `AvgTime` | 0.5 s | the long average |
| `StillTime` | 0.3 s | the hold: looking still this long is rest |
| `MoveSpeed` | 0.1 m/s | faster than this, looking still is not rest yet |
| `MaxGlide` | 1 s | looking still this long is rest whatever the speed |
| `Window` | 1.5 s | the window (at most ringLen/2 − 1 = 159 samples) |
| `StepAccel` | 0.05 m/s² | the window's mean world acceleration, newer half less older half |
| `StepVel` | 0.04 m/s | the window's velocity second difference |
| `ExitLag` | 0.2 s | the lag when the instant tests end a rest |

**The noise model the thresholds come from** (the still-hand model: white noise 0.016 m/s² and 0.0006 rad/s per sample, a translational tremor of 0.031 m/s² (a damped 8 Hz oscillator) and a rotational tremor of 0.016 rad/s (a real rotation, tilt mean-reverting over about 1 s), an accelerometer offset and a gyro bias): over 4 seeds × 60 s the newer-half minus older-half mean of the world acceleration has a 99th percentile of 0.021 and a maximum of 0.029 m/s² at a 1.5 s window (0.019 / 0.024 at 2 s; 0.025 / 0.033 at 1 s); the velocity second difference 0.016 / 0.022 at 1.5 s. That is dominated by the rotational tremor and the wrapped attitude's lag, not by the white noise (0.016/√75 = 0.002 would give a threshold of 0.01), so the thresholds are set above the maximum, not from σ/√N. A 3 cm stroke in 2 s has lobes of 0.028 m/s² mean over a second, so its halves differ by up to 0.056 at best alignment: only a 2 s window sees it clear of the noise; at 1.5 s it sits at the edge (see the table).

All must be above zero, `ForceTime` under `AvgTime`, `StillTime` not above `MaxGlide`, `ExitLag` not above `Window`, none NaN or infinite.

## The bound (tufty's still-badge tests, HEAD 45e6ad2; BOUND.md)

Measured on zupt's **output** (`Position()`), with eskf drifting inside, at 100 Hz, as the largest distance from where the body began (after the boot):

- **10 mm in 30 s**, desk noise (accel sd 0.02 m/s², gyro sd 0.003 rad/s, a gyro bias): `app/motionstate_test.go:213-244`;
- **25 mm in 60 s**, a still hand (white noise 0.016 / 0.0006, tremor 0.031 m/s² and 0.016 rad/s, accel offset, gyro bias): `app/math1_test.go:308-329`, limit at :328.

If the wrapper cannot meet it without writing into eskf, the ticket stops with the numbers; the bound is not loosened.

## Conformance

The wrapper passes `estimatortest.Motion`, with no exception and no loosened bound. Its `TranslationResponse` is one fixed noise draw (`noisy(7)`); over 40 draws on the same strokes the wrapper's error is larger than eskf's own, see Limits.

## Limits

- **Rest-entry latency:** a window is needed before the first rest and after each stroke. Measured (a 5 cm stroke in 0.7 s, the still-hand model): rest entered 168 samples (1.7 s) after the stroke ends with gravity calibrated, 238 (2.4 s) uncalibrated. During it the output follows the wrapped estimator, with the offsets taken at the stroke.
- **What the output holds after a stroke is the weak spot.** After that 5 cm stroke and 8 s still, the output is 4-21 cm from the start with gravity calibrated (8 seeds: 19.3, 5.3, 19.9, 7.3, 8.5, 8.2, 21.0, 4.1 cm) and 25-32 cm uncalibrated. The wrapped estimator's velocity after a hand's stroke is off by 5-15 cm/s, and during the latency the output moves with it. ER-ZUPT-1, which zeroed the wrapped state, had the rest in 0.3 s. The still bounds hold because they are about a body that does not move; a body that has just moved is shown where the wrapped estimator, offset at the stroke, puts it until the rest is entered. Rolling the output back to where it was half a window ago at the entry was tried and cut the 21 cm case to 10 cm but broke a conformance stroke (3 cm in 2 s); dropped.
- **Stroke error against eskf alone: the known limit.** Measured over 40 noise draws of the conformance model (seeds 7-46), the axis cycling over the draws, stroke minus its no-stroke twin, error as a share of the stroke:

  | Stroke | wrapper mean | wrapper worst | eskf alone mean | eskf alone worst |
  |---|---|---|---|---|
  | 3 cm in 1 s | 14.7 % | 30.5 % | 3.0 % | 5.7 % |
  | 10 cm in 1 s | 4.5 % | 9.4 % | 0.9 % | 1.8 % |
  | 3 cm in 2 s | 32.4 % | 62.2 % | 14.4 % | 33.9 % |
  | 10 cm in 2 s | 17.2 % | 43.2 % | 3.8 % | 8.4 % |

  `estimatortest.Motion`'s `TranslationResponse` is one noise draw (`noisy(7)`): all twelve strokes pass at 20 % on it. eskf's own `TestConformance` states a known limit for the same reason (eskf_test.go:236-241: its 3 cm strokes over 2 s pass with 15-20 % on that draw and are off by 0-41 % across draws). The wrapper carries that limit on 3 cm in 2 s (worst 62.2 % against eskf's 33.9 %), and is worse than eskf alone on every case; on 3 cm in 1 s and 10 cm in 2 s its worst draw is over 20 % too (30.5 %, 43.2 %). The extra error is the stroke's start, which the tests see late.
- **Why a gentle stroke is at the noise edge: the window residuals** (the still-hand model, 1.5 s window, 4 seeds x 60 s, after a 10 s boot):
  - the **mean** world acceleration over the window, norm: gravity calibrated p50 0.0071, p99 0.0381, max 0.0470 m/s2; uncalibrated p50 0.0512, p99 0.0654, max 0.0691. The tremor's own mean goes to near zero; the rest is the wrapped attitude's tilt error and the accelerometer offset, a constant;
  - the **half-window difference** (`StepAccel`'s statistic): p99 0.021, max 0.029 m/s2; the velocity second difference (`StepVel`'s): p99 0.016, max 0.022 m/s.
  A 3 cm stroke in 2 s has a lobe of 0.028 m/s2 mean over a second: under the still window mean (0.047 max), so an absolute mean test cannot see it, and at the edge of the half-window difference (its halves differ by up to 0.056 at best alignment, against a noise maximum of 0.029). Hence the wrapper sees it late or not at all on some draws.
- A stroke whose lobes stay under about 0.03 m/s² over a second (3 cm in 2 s at the edge, 3 cm in 3 s below) may not be seen.
- A coast at constant velocity longer than `MaxGlide` is taken for rest.
- The wrapper tightens no covariance: eskf's `Sigma` is not hers to change.
- The ring costs 3 × 320 × 12 B = 11.5 kB in the value.
- Thresholds are from the deleted code and a synthetic hand; a recorded hold is not tested. Nothing was measured on a board.
