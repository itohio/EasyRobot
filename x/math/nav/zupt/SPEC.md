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

Rest begins after the body has looked still for `StillTime`, and ends on the first sample that does not look still. Looks still = all of:

1. quiet: the rate, less `Config.GyroBias`, low-passed with time constant `GyroTime`, has a norm under `StillGyro`;
2. steady: the force low-passed over `ForceTime` (a tremor average) is within `StillForce` (norm of the difference) of the force low-passed over `AvgTime`;
3. slow, or long enough: the output speed `|Velocity()|` is at most `MoveSpeed`; a body faster than that that merely looks still is a stroke's middle, so rest then needs `MaxGlide` of looking still instead of `StillTime`.

`Config.GyroBias` is the calibration's gyro bias (zero without one). It is not learnt at rest: a slow turn would be learnt as bias.

## Output rule

Let vE and pE be inner's `Velocity()` and `Position()` after this sample. zupt keeps vOff (a velocity offset), pOut (its position) and pPrev (inner's position at the last accepted sample).

- **At rest:** `Velocity()` is 0 and `Position()` is held at pOut. vOff is set to vE on every sample of the rest, so at the moment rest ends it is eskf's velocity then: the velocity eskf drifted by while the body rested. pPrev follows pE.
- **In motion:** `Velocity()` = vE − vOff (inner's velocity less the last rest's velocity offset). `Position()`: pOut moves each sample by inner's position change over the sample less the offset's own integration: `pOut += (pE − pPrev) − vOff·dt`. That is inner's position less the position offset accumulated since the rest began (the held position, plus vOff·t for the time since the rest ended).
- Before the first rest vOff is zero and pOut follows inner.

Nothing of this goes back into inner: inner's own velocity and position keep drifting inside it.

## Constants (named, with doc comments in the code)

| Name | Default | Meaning |
|---|---|---|
| `GyroBias` | 0 | the calibration's gyro bias, rad/s |
| `StillGyro` | 0.05 rad/s | quiet gyro: the low-passed rate, less the bias, under this |
| `GyroTime` | 0.1 s | the rate's low-pass |
| `StillForce` | 0.1 m/s² | steady force: its short average within this of its long average |
| `ForceTime` | 0.05 s | the short average (averages a hand's 8 Hz tremor out) |
| `AvgTime` | 0.5 s | the long average (the reference) |
| `StillTime` | 0.3 s | looking still for this long is rest |
| `MoveSpeed` | 0.1 m/s | faster than this, looking still is not rest yet |
| `MaxGlide` | 1 s | looking still this long is rest whatever the speed |

The values are the ones of ER-ZUPT-1 (the deleted eskf's, with MoveSpeed and MaxGlide retuned on a hand's tremor). All must be above zero, `ForceTime` under `AvgTime`, `StillTime` not above `MaxGlide`, none NaN or infinite.

## The bound (tufty's still-badge tests, HEAD 45e6ad2; BOUND.md)

Measured on zupt's **output** (`Position()`), with eskf drifting inside, at 100 Hz, as the largest distance from where the body began (after the boot):

- **10 mm in 30 s**, desk noise (accel sd 0.02 m/s², gyro sd 0.003 rad/s, a gyro bias): `app/motionstate_test.go:213-244`;
- **25 mm in 60 s**, a still hand (white noise 0.016 / 0.0006, tremor 0.031 m/s² and 0.016 rad/s, accel offset, gyro bias): `app/math1_test.go:308-329`, limit at :328.

If the wrapper cannot meet it without writing into eskf, the ticket stops with the numbers; the bound is not loosened.

## Conformance

The wrapper passes `estimatortest.Motion`. Its `TranslationResponse` runs 3 cm in 2 s strokes (peak force 0.043 m/s², under `StillForce`); how the wrapper meets that is part of the red/green record.

## Limits (carried from ER-ZUPT-1, to be re-measured)

- A stroke whose peak acceleration stays under `StillForce` may be taken for rest.
- A coast at constant velocity longer than `MaxGlide` is taken for rest.
- The wrapper tightens no covariance: eskf's `Sigma` is not hers to change.
- Thresholds are from the deleted code and a synthetic hand; a recorded hold is not tested.
