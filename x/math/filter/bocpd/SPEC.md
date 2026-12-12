# Bayesian Online Changepoint Filter Specification

## Overview

Package `bocpd` is a float32 filter that follows the level of a noisy signal like an exponential moving average, but whose memory is chosen by probability: a long average while the signal is calm, a short one right after a step. It keeps a posterior over the **run length** (samples since the last change) and reports the posterior-weighted mean, the probability that a change happened in the last few samples, and the most probable run length.

Method: Bayesian Online Changepoint Detection, R. P. Adams and D. J. C. MacKay, 2007 (arXiv:0710.3742), with a Normal-Gamma model per run (unknown mean and unknown variance) and a constant hazard.

Decisions taken from the owner's answers (desk file `2026-12-12-er-bocpd`):
1. float32 only; no fixed-point variant.
2. Default hazards are named constants, each with a doc comment naming the applications.
3. Outputs as in the desk text (Mean, PRecent, RunLength), with doc comments and named constants for use cases.
4. Composition is the hand-built `[]filter.Processor[float32]` slice; no chain type.
5. Beta is learned from the first N samples, overridable, and there are named Beta constants per scenario.

Package path: `x/math/filter/bocpd/` (`bocpd.go`, `constants.go`, `bocpd_test.go`, this file). It follows the house layout of `fir/`, `ma/`, `kalman/` (one directory per filter, a SPEC.md beside).

## Interfaces implemented

Both from `x/math/filter/filter.go`, asserted at compile time in the package (not only in tests):

- `filter.Processor[float32]` (filter.go:18-21): `Reset()`, `Process(float32) float32`. `Process` returns the posterior mean, so the filter drops in wherever `ma.Exponential` (ma/ma.go:87) does.
- `filter.Filter[float32, Estimate]` (filter.go:11-16): `Update(timestep, input)`, `Reset()`, `Input()`, `Output() Estimate`. `timestep` is ignored: the hazard is per sample (doc comment says so).

## Mathematical model

Per run (hypothesis "the last change was n samples ago") the data are Normal with unknown mean and precision, conjugate prior Normal-Gamma with parameters (mu, kappa, alpha, beta). After n samples of the run:

- kappa_n = kappa0 + n
- alpha_n = alpha0 + n/2
- the predictive density of the next sample x is Student-t with 2 alpha_n degrees of freedom, location mu_n and squared scale beta_n (kappa_n + 1) / (alpha_n kappa_n):

  ln p(x) = c_n - 1/2 ln(2 pi) - 1/2 ln( beta_n (kappa_n+1) / kappa_n ) - (alpha_n + 1/2) ln( 1 + kappa_n d^2 / (2 beta_n (kappa_n+1)) ), with d = x - mu_n and c_n = lnGamma(alpha_n + 1/2) - lnGamma(alpha_n).

- the update with x: mu_{n+1} = mu_n + d / (kappa_n + 1); beta_{n+1} = beta_n + kappa_n d^2 / (2 (kappa_n+1)); n+1.
- c needs lnGamma once only: c_0 = lnGamma(alpha0+1/2) - lnGamma(alpha0) (`math32.Lgamma`, math32 lgamma.go:5), then c_{n+1} = ln(alpha_n) - c_n, because lnGamma(a+1) = lnGamma(a) + ln a.

Per-run state (20 bytes): `n int32`, `mu`, `beta`, `c`, `w` (float32), where `w` is the run's probability. kappa_n and alpha_n follow from n.

One sample, for every live run i with hazard H:
1. `pr = w_i * exp(lnp_i)` (growth times predictive).
2. `cp += pr * H` (mass saying "a change happened now"); `w_i = pr * (1 - H)` (mass saying "no change"); `sum += pr`.
3. Update run i's statistics with x as above.
4. Pruning to K runs: the slot with the smallest `w` (or any unused slot) is overwritten by the fresh run: n = 0, mu0, beta0, c_0, `w = cp`. No shifting, no allocation; K slots are all the state.
5. Normalise: every `w` divided by `sum`. The new run's weight is `cp / sum`.
6. Outputs: `Mean = sum w_i mu_i`; `PRecent = sum of w_i with n_i <= Recent`; `RunLength` = n of the largest `w` (the lowest n on a tie).

Why P(change now) equals H, and so why PRecent: with a constant hazard the new run's weight before normalisation is `sum_i pr_i * H = H * sum`, and after dividing by `sum` it is exactly H, whatever the data. The probability of a change *exactly now* therefore carries no information. What the data do change is how the weight of the runs shorter than m compares to the rest, so the filter reports `PRecent` = P(a change in the last `Recent` samples). It is a pulse about `Recent` samples wide after a change, not a latch.

Numerical guards (each is a test):
- If `sum` is zero or not finite (an outlier so far out that every run underflows) the filter treats it as a change: every run is dropped and the fresh run gets weight 1.
- A non-finite input (NaN, Inf) is ignored: state unchanged, the last Mean returned, `Input()` returns it as given.
- `n` saturates at 1<<24 (kappa_n and alpha_n are float32; beyond 2^24 an increment is lost). `RunLength` saturates with it.

## Type definitions

```go
package bocpd

// Prior is the Normal-Gamma belief a fresh run starts from.
type Prior struct {
	Mu    float32 // level before any data. Learned if Beta is learned (see Learning)
	Kappa float32 // samples' worth of belief in Mu; > 0
	Alpha float32 // with Beta, belief about the noise: sigma^2 is about Beta/Alpha; > 0
	Beta  float32 // 0 = learn from the first LearnN samples; > 0 = used as given
}

type Config struct {
	Hazard float32 // chance of a change at any one sample, 1/expected run length; in (0,1)
	Prior  Prior
	K      int     // run lengths kept; >= 2
	Recent int     // m: PRecent is P(change within the last m samples); >= 1
	LearnN int     // samples used to learn Beta when Prior.Beta == 0; >= 8
}

// Estimate is everything one sample gives.
type Estimate struct {
	Mean      float32 // posterior-weighted mean (what Process returns)
	PRecent   float32 // P(run length <= Recent), in [0,1]
	RunLength int     // most probable run length: samples since the last change
}
```

## API

```go
func New(cfg Config) *Filter     // panics on a bad config, like ma.New (ma.go:21) and ma.NewEMA (ma.go:72)
func DefaultConfig() Config      // HazardSensor, learned Beta, K=32, Recent=RecentDefault, LearnN=LearnSamples

func (f *Filter) Reset()                              // filter.Resetter; learning starts again if Beta was 0
func (f *Filter) Process(x float32) float32           // filter.Processor[float32]: the Mean
func (f *Filter) Update(timestep, x float32)          // filter.Updater[float32]; timestep ignored
func (f *Filter) Input() float32                      // filter.Filter
func (f *Filter) Output() Estimate                    // filter.Filter[float32, Estimate]
func (f *Filter) Learning() bool                      // true while Beta is being learned
func (f *Filter) Prior() Prior                        // the prior in use (learned values filled in)
```

Reading the extras while staying on the standard interface: keep the `*Filter` beside the interface value and read `Output()` after `Process`, or use `filter.Filter[float32, bocpd.Estimate]` and call `Update` then `Output`.

## Beta learning

When `Config.Prior.Beta == 0` (the default) the filter learns the noise scale from its first `LearnN` samples (default `LearnSamples` = 64, the least that meets the tolerance below; minimum 8):
- **Estimator.** sigma^2 = 1/2 * (the mean of the N-1 squared successive differences (x_i - x_{i-1})^2 of a window of N samples; the divisor is N-1) (the von Neumann estimator). It uses successive differences so that a slow drift cancels and a single step in the window adds one large term instead of inflating every term. `Mu` is set to the mean of the window. `Beta = Alpha * sigma^2`. Kappa and Alpha are as given.
- **What it outputs while learning.** `Mean` = the running mean of the samples so far; `PRecent` = 0; `RunLength` = the number of samples seen; `Learning()` is true. No hypotheses are run: the window is calibration only and its samples are not filtered (a change inside the window biases the estimate up; documented in the doc comment of `LearnN`). At sample `LearnN` the filter starts one fresh run with the learned prior, the next sample is the first one filtered.
- **Override.** `Prior.Beta > 0` is used exactly as given: `Learning()` is false from the first sample, `Mu` is the given one, and the first sample is filtered. `Reset()` after learning with `Beta == 0` learns again (the learned value is not kept); a caller who wants to keep it sets `Prior.Beta = f.Prior().Beta` in a new Config.

## Predefined constants (`constants.go`)

Constants only (no code), each with a doc comment naming the application and the source of the value; `go vet ./x/math/filter/bocpd/` passes on it alone. Hazard = 1 / (sample rate x seconds between real changes); Beta = Alpha x sigma^2 with Alpha = 1. A LARGER hazard believes a change sooner, detects faster and false-alarms more; a SMALLER one trusts long calm runs, is slower to believe a change and false-alarms less.

| name | value | unit | application | source |
|---|---|---|---|---|
| `HazardBursty` | 1/50 | per sample | motion class, gait phase or gesture on the MPU-6050 at 100 Hz, a change about every 0.5 s | assumption: 1/(100 Hz x 0.5 s); rate from mpu6050 `Config.SampleRate` (mpu6050.go:126-132) |
| `HazardSensor` (default) | 1/250 | per sample | VL53L0X distance at 30 Hz, a change about every 8 s; any 10-100 Hz level held for seconds | assumption: 1/(30 Hz x 8 s) = 1/240; rate: 33 ms timing budget, VL53L0X datasheet DS11555 Rev 6, section 6.3.2 Table 14 |
| `HazardSlow` | 1/1000 | per sample | MPU-6050 die temperature (deg C) at 10 Hz, drift-like quantities | assumption: 1/(10 Hz x 100 s); unit from mpu6050 `Config.Scale` (mpu6050.go:149-150) |
| `BetaNormalised` | 1 | signal units^2 | signal already scaled to sigma = 1 | definition |
| `BetaVL53L0XIndoor33ms` | 2401 | mm^2 | VL53L0X, indoors, 33 ms budget, gray target at 70 cm | DS11555 Rev 6 section 6.3.1 Table 13: 7 % of 700 mm = 49 mm; unit mm from vl53l0x.go:134 |
| `BetaVL53L0XIndoor66ms` | 1764 | mm^2 | same, 66 ms budget | Table 13: 6 % of 700 mm = 42 mm |
| `BetaVL53L0XOutdoor33ms` | 2304 | mm^2 | 5 klx sunlight, 33 ms, gray target at 40 cm | Table 13: 12 % of 400 mm = 48 mm |
| `BetaVL53L0XOutdoor66ms` | 1296 | mm^2 | 5 klx sunlight, 66 ms, gray target at 40 cm | Table 13: 9 % of 400 mm = 36 mm |
| `BetaMPU6050Accel94Hz` | 1.4464e-3 | (m/s^2)^2 | MPU-6050 accelerometer, DLPF 94 Hz | PS-MPU-6000A-00 Rev 3.4 accelerometer noise density 400 ug/sqrt(Hz) (+-2 g, 1 kHz): 400e-6 x sqrt(94) x 9.80665 = 0.0380 m/s^2 (mpu6050.go:84 for g) |
| `BetaMPU6050Accel21Hz` | 3.2313e-4 | (m/s^2)^2 | same, DLPF 21 Hz | 400e-6 x sqrt(21) x 9.80665 = 0.0180 m/s^2 |
| `BetaMPU6050Gyro98Hz` | 7.6154e-7 | (rad/s)^2 | MPU-6050 gyroscope, DLPF 94 Hz (gyro bandwidth 98 Hz) | same datasheet, gyroscope total RMS noise 0.05 deg/s at DLPF_CFG 2 (+-250 deg/s) = 8.727e-4 rad/s |
| `BetaMPU6050Gyro20Hz` | 1.5231e-7 | (rad/s)^2 | same, DLPF 21 Hz (gyro bandwidth 20 Hz) | gyroscope noise density 0.005 deg/s/sqrt(Hz): 0.005 x sqrt(20) deg/s = 3.903e-4 rad/s |
| `RecentFast` | 4 | samples | control loop reacting within a few samples (40 ms at 100 Hz) | assumption |
| `RecentDefault` | 8 | samples | default (80 ms at 100 Hz, 270 ms at 30 Hz) | assumption |
| `RecentSlow` | 16 | samples | slow signal polled a few times a second (1.6 s at 10 Hz) | assumption |
| `LearnSamples` | 64 | samples | Beta learning window | this SPEC |
| `DefaultK` | 32 | runs | runs kept | this SPEC |

The datasheet figures are the sensor alone; a robot with motors and vibration is noisier, so a measured Beta or the filter's own learning (`Prior.Beta = 0`) is better where possible. The MPU-6050 bandwidth is taken as the DLPF corner (an approximation: the noise bandwidth is somewhat larger).

Not included, because no device in `x/devices` has a noise source for it: temperature (an MPU-6050 die temperature has no noise figure in the datasheet), battery voltage and an ADC (no such device package), the LD06 lidar (x/devices/lidar/ld06: no noise figure in the package), an audio envelope (its noise depends on the signal, not on a sensor figure). They come back when a source is given. This replaces the earlier draft names `BetaTemperatureC`, `BetaIMUAccelG`, `BetaIMUGyroDPS`, `BetaDistanceCM`, `BetaADC12Counts`, `BetaBatteryV`.

## Config table

| field | default | meaning, and what moving it does |
|---|---|---|
| Hazard | `HazardSensor` | 1/expected run length. **Larger: believes a change sooner, detects faster, false-alarms more. Smaller: trusts long calm runs, is slower to believe a change, false-alarms less** |
| Prior.Mu | learned (or 0 if Beta is given) | the level a fresh run starts from |
| Prior.Kappa | 1 | samples' worth of belief in Mu; small = first samples override it |
| Prior.Alpha | 1 | confidence in the noise estimate; small = unsure, heavier tails |
| Prior.Beta | 0 = learn | Alpha x noise variance. Too small = every wobble is a change; too large = real steps are missed |
| K | 32 | runs kept; cost and memory are linear in K; the lightest is dropped each sample |
| Recent | `RecentDefault` | window of PRecent |
| LearnN | `LearnSamples` | samples used to learn Beta |

Numbers: float32 everywhere, `github.com/chewxy/math32` for Exp, Log, Log1p, Lgamma (as the other filters, FILTERS-READ §4). No build tags. No fixed point. Memory: 20 B a run, so 320 / 640 / 1,280 B for K = 16 / 32 / 64, plus a header of about 48 B. Zero heap allocation per sample (the slots are made once in `New`).

## Cost (estimates from the desk text, replaced by the results below)

About 4 transcendental calls (2 Log, 1 Log1p, 1 Exp), about 35 add/multiply and 4 divisions a run per sample; K runs a sample. RP2040 soft float about 17,400 cycles a run; FPU targets about 1,100 cycles a run (ESTIMATES, sources in the desk text). Suits sensors from 10 Hz to a few hundred Hz on any target and a few kHz on an FPU core; does not suit audio rate.

## Composition

`filter.Processor[float32]` values in a slice, run in order (answer 4; no chain type). The desk text compiled the sample: `[]filter.Processor[float32]{fir.NewLowPass(16, 20, 100), det}` with `det := bocpd.New(cfg)` kept beside it to read `det.Output()`. A stream wrapper in the style of `modulation/internal/fir.go:5-60` is out of scope.

## Test plan (thresholds fixed before any code)

Synthetic signals from `math/rand` with fixed seeds, sigma = 1 unless stated; every scenario over 200 seeds; K = 32, Recent = 8, Hazard = 1/250, Beta given = 1 unless stated; the step is at sample 400; "detection" = the first sample at or after the step where PRecent > 0.5; "delay" = that sample minus the step; a false alarm = an upward crossing of PRecent through 0.5 on a stationary signal after the warm-up: counted from sample 50 (and, with a learned Beta, after learning). Why: with a given Beta every early run is short, so PRecent starts high and the first samples would count as alarms. Thresholds below are predictions (only the 4-sigma line has a smoke number behind it: the desk's sketch gave delay 0); a miss is reported as a miss in the results table and the threshold is changed only in a separate commit with the reason, never silently.

Red then green, in this order:
1. **Compile and contract.** Both interface assertions compile; `Process` = `Update` then `Output().Mean`; `Reset()` returns to the state of `New` (outputs equal on the same input); same input gives the same output twice (determinism).
2. **No change.** On 10,000 stationary samples the weights sum to 1 within 1e-4 after every sample; after 200 samples, over 200 seeds, |Mean - true level| has median <= 0.1 sigma and 95th percentile <= 0.2 sigma. (An earlier draft said "within 0.1 sigma in every seed"; the mean of 200 samples has a standard deviation of 0.07 sigma, so that fails in about 15 % of seeds for any correct filter.)
3. **Mean step.**
   - 4 sigma: detected in 100% of seeds within 50 samples; median delay <= 3; 95th percentile <= 6.
   - 1 sigma: detected in >= 50% of seeds within 200 samples; the delay percentiles are reported without a limit.
   - After a detected 4-sigma step, Mean is within 0.5 sigma of the new level 20 samples later (median over seeds), and the same figure for `ma.Exponential` at the alpha that gives the same stationary noise is reported for comparison.
4. **Variance step** (sigma x4 at the step): detected in >= 95% of seeds within 100 samples; median delay <= 10.
5. **Spike.** One 10-sigma outlier in a stationary signal: PRecent may pulse, but Mean moves less than 1 sigma and RunLength returns to > 40 within 100 samples, in >= 95% of seeds (a spike must not reset the filter for good).
6. **False alarms per 10,000 stationary samples**, mean over 20 seeds: H = 1/250, K = 32: <= 10. H = 1/1000: <= 5. H = 1/50: reported, no limit. **Monotone in H:** false alarms(1/1000) <= false alarms(1/250) <= false alarms(1/50) (mean over the same seeds).
7. **Delay falls with H.** Median delay of the 1-sigma step (over its detected seeds): delay(1/50) <= delay(1/250) <= delay(1/1000).
8. **K.** For K = 16, 32 and 64 on the same signals: the false-alarm and delay rows above are reported for each; |Mean(K=64) - Mean(K=16)| <= 0.25 sigma on a stepped signal and <= 0.1 sigma on a stationary one, each in >= 95% of samples: the fraction is taken over all samples of 50 seeds (700 samples each), not per seed.
9. **Learned Beta.**
   - On stationary N(0, sigma^2) with sigma in {0.01, 1, 100}, 500 seeds, LearnN = 64: learned Beta / (Alpha sigma^2) has median in [0.9, 1.1] and >= 85% of seeds inside [1/1.5, 1.5].
   - The learned Beta equals the estimator recomputed by the test from the same samples, to 1e-5 relative (so the code does what the spec says). The estimator is sigma^2 = 1/2 x (the sum of the N-1 squared differences (x_i - x_{i-1})^2 of a window of N samples) / (N-1): the divisor is N-1, the number of differences.
   - Outputs during learning: PRecent = 0, RunLength counts up, Mean is the running mean, `Learning()` true until sample LearnN, false after.
   - With a step inside the window the learned variance is reported (it is biased up; the test records by how much for a 4-sigma step at the middle of the window, no limit).
10. **Given Beta.** `Prior.Beta > 0`: `Learning()` false from the first sample, `Prior().Beta` equals the given value after any number of samples, and the Mean after the first sample equals the hand-computed value (1-H) (Mu + (x-Mu)/(Kappa+1)) + H Mu (the updated first run and the fresh run), computed in the test from the formulas above.
11. **Guards.** An outlier of 1e30: no NaN/Inf in any output, weights still sum to 1; NaN and Inf inputs leave the state unchanged; n saturates at 1<<24 without wrap.
12. **Allocation and speed.** `testing.AllocsPerRun` = 0 for Process at K = 16, 32 and 64 (the first in `filter/`); `BenchmarkProcess` per K (the first in `filter/`). Gate: K = 32 <= 10 us a sample on the host. A TinyGo build of the package for `waveshare-rp2040-zero` and an ESP32-S3 target succeeds, with the added flash and RAM reported.
13. **Slow drift** (the item-5 gap of the first draft). A drift of 0 to 3 sigma linearly over 600 samples, Beta given = 1: the weights sum to 1 at every sample, the final Mean is > 1.5 sigma (above the halfway level of the drift: the filter follows it at all), and the number of alarms is logged only, with no limit (a drift looks like many small changes: a known weakness).
14. **Noise levels with a learned Beta.** Stationary noise with sigma = 0.01, 1 and 100 (Beta learned, defaults, H = 1/250): each keeps item 6's bound, <= 10 false alarms per 10,000 samples (mean over 20 seeds), and `Learning()` is false and the learned Beta non-zero after 200 samples.
15. **Each predefined Hazard and Beta pair.** For every pair of `constants.go` used together (the four VL53L0X Betas with `HazardSensor`; the four MPU-6050 Betas with `HazardBursty`; `BetaNormalised` with each of `HazardBursty`, `HazardSensor`, `HazardSlow`): the Beta is given, Alpha = 1 so sigma = sqrt(Beta); the signal is N(level, sigma^2) with a step of +4 sigma at sample 400 (the level is Prior.Mu: 600 and 400 mm for the VL53L0X rows, 0 otherwise); 200 seeds, K = `DefaultK`, Recent = `RecentDefault`. Each pair meets item 3's 4-sigma bound: detected in 100 % of seeds within 50 samples, median delay <= 3, 95th percentile <= 6.

## Results (filled by ER-BOCPD-GREEN-1; empty until then)

| measure | threshold | result |
|---|---|---|
| 4-sigma mean step: detected within 50, median / p95 delay | 100%, <= 3 / <= 6 | |
| 1-sigma mean step: detected within 200 | >= 50% | |
| 1-sigma mean step: median delay (samples) | reported | |
| x4 variance step: detected within 100, median delay | >= 95%, <= 10 | |
| Mean error 20 samples after a 4-sigma step, bocpd vs EMA | <= 0.5 sigma, EMA reported | |
| spike: Mean move, RunLength back > 40 | < 1 sigma, >= 95% | |
| false alarms / 10,000, H = 1/50 | reported | |
| false alarms / 10,000, H = 1/250 | <= 10 | |
| false alarms / 10,000, H = 1/1000 | <= 5 | |
| same three rows, K = 16 | reported | |
| same three rows, K = 64 | reported | |
| delay vs H monotone (1/50 <= 1/250 <= 1/1000) | yes | |
| learned Beta ratio: median, share inside [1/1.5, 1.5] | [0.9, 1.1], >= 85% | |
| learned Beta bias with a 4-sigma step in the window | reported | |
| allocations a Process (K = 16/32/64) | 0 | |
| host ns a sample (K = 16 / 32 / 64) | K = 32 <= 10,000 | |
| TinyGo build (rp2040, esp32s3): added flash / RAM | builds; reported | |

## Out of scope

Fixed point; a chain type; changepoint models other than Normal-Gamma (Poisson, multivariate); a latched change flag with a hold time (the desk's question 3 answer was "as recommended"); boards and flashing (the TinyGo item is a build, not a run).
