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

Per-run state (24 bytes): `n int32`, `k0`, `mu`, `beta`, `c`, `w` (float32), where `w` is the run's probability and `k0` the run's Kappa before any sample (`Prior.Kappa` for the first run, the new-run Kappa for the others). kappa_n = k0 + n; alpha_n follows from n.

One sample, for every live run i with hazard H:
1. `pr = w_i * exp(lnp_i)` (growth times predictive).
2. `cp += pr * H` (mass saying "a change happened now"); `w_i = pr * (1 - H)` (mass saying "no change"); `sum += pr`.
3. Update run i's statistics with x as above.
4. Pruning to K runs: the slot with the smallest `w` (or any unused slot) is overwritten by the fresh run: n = 0, k0 = the new-run Kappa (`Config.KappaNew`, default `KappaNewDefault` = 0.01, never above `Prior.Kappa`), mu = the Mean the filter reported before this sample (the first run, at New, Reset or the end of the learning window, starts at `Prior.Mu` with `Prior.Kappa` instead), beta0, c_0, `w = cp`. No shifting, no allocation; K slots are all the state.
5. Normalise: every `w` of the kept runs (the fresh one included) divided by their total. This is `sum` when no run was pruned; when the lightest run was dropped its mass is dropped with it, so the total is smaller than `sum` and the weights still add to 1. The new run's weight is `cp` over that total.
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
	Mu    float32 // level the first run starts at. Learned (the window's mean) if Beta is learned (see Learning)
	Kappa float32 // samples' worth of belief in Mu for the first run; > 0
	Alpha float32 // with Beta, belief about the noise: sigma^2 is about Beta/Alpha; > 0
	Beta  float32 // 0 = learn from the first LearnN samples; > 0 = used as given
}

type Config struct {
	Hazard float32 // chance of a change at any one sample, 1/expected run length; in (0,1)
	Prior  Prior
	K      int     // run lengths kept; >= 2
	Recent int     // m: PRecent is P(change within the last m samples); >= 1
	LearnN int     // samples used to learn Beta when Prior.Beta == 0; >= 8
	KappaNew float32 // Kappa of runs born from a change; 0 = KappaNewDefault (0.01); >= 0, never above Prior.Kappa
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

## Bias and start-up (ER-BOCPD-BIAS-RED-1; the fix is the next ticket)

Found by the ADC example (d1b24e14, raw ADC counts on the host): a level of 20000, sigma 30, a step to 40000, `Prior{Mu: 0, Kappa: 1, Alpha: 1}` with Beta learned. Mean beats an EMA (alpha 0.1) at +1 and +10 samples after the step but is far from the level at +100, and PRecent reads 1.0 right after the learning window.

**The bias.** Every run born from a change starts from the prior: the Normal-Gamma belief (Mu, Kappa). Its first sample behaves as Kappa pseudo-samples at Mu, so after n samples at a level L the run's mean is off by

    bias = Kappa (L - Mu) / (Kappa + n).

The learned Mu is the level before the step, so a run born at a step of size D = L - Mu carries Kappa D / (Kappa + n) forever, falling only as 1/n: with Kappa = 1 and D = 20000 counts (667 sigma), 198 counts at n = 100 (the EMA, which has forgotten the old level by then, is off by about 5). A step the size of the signal's noise does not show it; a step of hundreds of sigma does. Measured BEFORE (below): 275 counts at +100.

**What main already does.** The learning window already sets Mu as well as Beta (`learn()` sets `prior.Mu = mean` of the window together with `prior.Beta`; `Prior()` returns it; the doc comment of `Prior.Mu` says so). The first run after the window starts at the window's mean, so it has no bias. The bias is in the runs born later, whose prior Mu is that same old level. A test pins the learned Mu (item 16); it is green BEFORE.

**Change made (ER-BOCPD-BIAS-GREEN-1).** Three causes, not two; the measurements found the largest one.
1. **The run born at every sample reported the old level.** Each sample adds a run with n = 0 and weight H, and it enters the Mean at its prior Mu: a constant bias H (L - Mu) at EVERY sample (80 counts for the ADC step at H = 1/250; with only a small Kappa the median at +100 was still 82 counts). Fix: a run born from a change starts at the Mean the filter was reporting just before (its prior Mu is the current estimate; at the first sample that is `Prior.Mu`, so item 10's hand-computed value still holds). The first run (New, Reset, the end of the learning window) starts at `Prior.Mu`, which the learning window sets to the window's mean.
2. **A run's Kappa pseudo-samples.** Runs born from a change use `Config.KappaNew` (default `KappaNewDefault` = 0.01, never above `Prior.Kappa`; named alternatives `KappaNewBalanced` 0.03 and `KappaNewSensitive` 0.1); the first run keeps `Prior.Kappa`. A user's `Prior` (Mu, Kappa, Alpha, Beta) is used as given for the first run, and its Kappa caps the new-run Kappa.
3. **PRecent's start-up pulse**: the rule below.
A fixed small Kappa still only scales a bias that is measured from the level the run started at; with the start at the reported Mean the bias after a step is Kappa_new (L - Mean before) / (Kappa_new + n) on the FIRST post-step samples only and is gone by +100 (see AFTER), whatever the size of the step in sigma, because later runs start from the already-moved Mean. Measured at Kappa_new 0.01 (median sigma at +1 / +10 / +100): 667-sigma step 3.2 / 0.23 / 0.076; 6,670-sigma step 33 / 0.24 / 0.074; 66,700-sigma step 334 / 0.33 / 0.079 (at 0.03: 9.8 / 0.24 / 0.078, 99 / 0.33 / 0.083 and 990 / 3.4 / 0.083). The +1 error still scales with the step (the first sample after a step is inherently a surprise); +10 and +100 do not.

**The Kappa_new choice, measured** (final code, K = 32, H = 1/250, 200 seeds; bias in sigma, median at +1 / +10 / +100 for the ADC step 20000 -> 40000 (667 sigma); unit scale = Beta 1 given):

| Kappa_new | ADC bias +1 | +10 | +100 | 1-sigma detected within 200 (unit / ADC) | median delay | 2-sigma detected | false alarms / 10,000 | spike test (item 5, 190 of 200 needed) |
|---|---|---|---|---|---|---|---|---|
| 1 (Prior.Kappa) | 222.8 | 55.5 | 0.079 | 65 / 64 | 6 / 7 | 183 / 183 | 3.20 | 195 |
| 0.3 | 87.2 | 3.91 | 0.084 | 92 / 95 | 6 / 6 | 188 / 187 | 4.60 | 189 |
| 0.1 | 31.8 | 0.348 | 0.084 | 93 / 95 | 6 / 7 | 189 / 189 | 4.20 | 186 |
| 0.03 | 9.76 | 0.238 | 0.078 | 81 / 80 | 7 / 7 | 188 / 186 | 3.20 | 187 |
| **0.01** | **3.20** | **0.228** | **0.076** | **69 / 62** | **7 / 7** | **184 / 183** | **2.10** | **190** |
| 0.003 | 0.89 | 0.218 | 0.074 | 46 / 46 | 7 / 7 | 178 / 177 | 1.15 | 192 |
| 0.001 | 0.46 | 0.216 | 0.075 | 34 / 34 | 7 / 7 | 171 / 172 | 0.70 | 196 |

(The 4-sigma step is detected in 200/200 seeds with median delay 0 and p95 1 at every value from 1 to 0.003; at 0.001 median 1, p95 2. The noise floor of the Mean at +10 is 0.216 sigma and at +100 0.072 sigma, from the values at 0.001.)

**Why 0.01 is the default (ER-BOCPD-KAPPA-1; Leader's decision on the item 5 result).** "Worse than noise" is defined here as: the bias adds more than 10 percent to the median error at +10 over the 0.216-sigma floor, or the 1-sigma detection falls below the existing bound (30 percent, 60 of 200) or the median delay grows. The default has to meet the existing contract, and item 5 (the spike test) is part of it: a 10-sigma outlier leaves the Mean within 1 sigma from +10 to +100 samples after it, with RunLength above 40 at +100, in at least 95 percent of seeds (190 of 200). Among the values that still detect small steps, only 0.01 meets it with its +1 to +10 error small (190 of 200; 0.003 and 0.001 meet it with 192 and 196 but detect only 46 and 34 of 200 one-sigma steps; the values from 0.03 up give 187, 186, 189 and, at 1, the old default's bias, 195). So **the default is 0.01**: +10 error 5.6 percent over the floor, 0.076 sigma at +100 (half an EMA's 0.154), 3.2 sigma at +1 after a 667-sigma step (the EMA's is 540), false alarms 2.1 per 10,000, and 69 / 62 of 200 one-sigma steps detected against 75 / 76 before the Kappa change (the seed noise of that share is about 6.7; the median delay is 7 both times). **Its cost is a small loss of small-step detection, not a failed bound.** 0.03 (named `KappaNewBalanced`) detects more (81 / 80, 188 / 186 two-sigma), settles at 0.078 sigma at +100 and has a +1 transient of 9.8 sigma, but fails item 5 (187 of 200; the same window exceeds 1 sigma in 14 of 200 seeds with no spike at all at 0.03 and 9 of 200 at 0.01: the bound sits at the filter's own noise); it is the choice for a signal without outliers. 0.1 (`KappaNewSensitive`) detects most (93 / 95) and costs 32 sigma at +1, 61 percent over the floor at +10 and item 5 (186). `Config.KappaNew` = 0 means the default.

**PRecent at start-up (rule).** After a start (New, or Reset) the filter reports `PRecent` = 0 for the first `Recent` samples that it filters (the samples after the learning window when Beta is learned, from the first sample when Beta is given), then reports P(run length <= Recent) as before. Why: right after the start every run is younger than `Recent`, so PRecent is 1.0 for `Recent` samples without any change having happened; a reader that treats PRecent > 0.5 as "a change just happened" sees an alarm at every start. Not covered by the rule: the all-runs-impossible path (an outlier beyond float32), which is a real change and keeps PRecent = 1. `Mean` and `RunLength` are not affected. During the learning window PRecent is already 0 (Beta learning, above).

### BEFORE (main 962e406b = e16f1cfc plus the ADC example; `x/math/filter/bocpd` identical to 63ae7cd4)

Measured by ER-BOCPD-BIAS-RED-1 on an Apple M5, Go 1.27.2, 200 seeds, step at sample 400, K = 32, H = 1/250 (`HazardSensor`), Recent 8; EMA = `ma.NewEMA(0.1)`; "+k" = the output after sample 400+k (the step sample is +0); error = |value - new level|; median / 95th percentile over seeds.

| case | +k | bocpd Mean error, median / p95 | EMA error, median / p95 |
|---|---|---|---|
| (i) ADC 20000 -> 40000 counts, sigma 30, Mu 0, Kappa 1, learned Beta | +1 | 6723 / 6751 | 16200 / 16211 |
| | +10 | 1739 / 1752 | 6276 / 6287 |
| | **+100** | **275.2 / 279.6** | 4.62 / 11.87 |
| (ii) VL53L0X 600 -> 400 mm, sigma 49, `BetaVL53L0XIndoor33ms`, Mu 0, Kappa 1 | +1 | 150.8 / 193.4 | 162.8 / 178.6 |
| | +10 | 29.6 / 52.8 | 63.1 / 79.5 |
| | +100 | 5.49 / 12.58 | 7.40 / 19.18 |
| (ii') same with Mu 600 | +100 | 4.03 / 11.89 | 7.40 / 19.18 |
| (iii) 0 -> 4 sigma, Beta 1 (the existing tests' scale), Mu 0 | +10 | 0.334 / 0.818 | 1.249 / 1.626 |
| | +100 | 0.080 / 0.213 | 0.151 / 0.392 |

So only the ADC case (i) is wrong BEFORE: the bias there is 667 sigma times Kappa / (Kappa + n). Cases (ii) and (iii) have steps of 4 sigma, where the bias is below the noise; they are kept as guards against a fix that trades one for the other.

| measure BEFORE | unit scale (Beta 1 given, Mu 0) | ADC scale (learned Beta, level 20000, sigma 30) |
|---|---|---|
| 1-sigma step: detected within 200 / median delay / p95 delay | 75/200 / 7 / 205 | 76/200 / 7 / 205 |
| 2-sigma step: detected within 200 / median delay / p95 delay | 181/200 / 3 / 6 | 182/200 / 3 / 6 |
| false alarms per 10,000 (200 seeds, counted from 50 samples after the start of filtering) | 3.28 | 3.40 |
| PRecent, filtered samples 1 to 8 after the start | 1.000 in every seed | 1.000 in every seed |
| PRecent, filtered sample 9 (median / max over seeds) | 0.029 / 0.172 | 0.030 / 0.228 |
| learned Mu: max \|Prior().Mu - mean of the window\| over 200 seeds | | 0.0063 counts (float32 sum of 64 values near 20000) |

### AFTER (`KappaNewDefault` 0.01, with the 0.03 column of ER-BOCPD-KAPPA-1; same 200 seeds and settings as BEFORE)

| case | +k | BEFORE bocpd error, median / p95 | AFTER 0.01 (default) | AFTER 0.03 (`KappaNewBalanced`) | EMA error, median / p95 |
|---|---|---|---|---|---|
| (i) ADC 20000 -> 40000 counts, sigma 30, Mu 0, Kappa 1, learned Beta | +1 | 6723 / 6751 | 96.0 / 129.5 | 293 / 326 | 16200 / 16211 |
| | +10 | 1739 / 1752 | 6.83 / 18.3 | 7.14 / 19.4 | 6276 / 6287 |
| | **+100** | **275.2 / 279.6** | **2.28 / 6.08** | 2.34 / 6.07 | 4.62 / 11.87 |
| (ii) VL53L0X 600 -> 400 mm, sigma 49, `BetaVL53L0XIndoor33ms`, Mu 0, Kappa 1 | +1 | 150.8 / 193.4 | 29.0 / 123.3 | 29.2 / 115.4 | 162.8 / 178.6 |
| | +10 | 29.6 / 52.8 | 10.7 / 25.6 | 11.0 / 25.2 | 63.1 / 79.5 |
| | +100 | 5.49 / 12.58 | 3.55 / 9.91 | 3.72 / 9.97 | 7.40 / 19.18 |
| (ii') same with Mu 600 | +100 | 4.03 / 11.89 | 3.55 / 9.91 | 3.72 / 9.97 | 7.40 / 19.18 |
| (iii) 0 -> 4 sigma, Beta 1, Mu 0 | +1 | 1.579 / 3.037 | 0.495 / 2.210 | 0.500 / 2.029 | 3.228 / 3.619 |
| | +10 | 0.334 / 0.818 | 0.209 / 0.572 | 0.207 / 0.580 | 1.249 / 1.626 |
| | +100 | 0.080 / 0.213 | 0.072 / 0.202 | 0.077 / 0.202 | 0.151 / 0.392 |

| measure | BEFORE unit / ADC | AFTER 0.01 unit / ADC | AFTER 0.03 unit / ADC |
|---|---|---|---|
| 1-sigma step: detected within 200 / median delay / p95 delay | 75 / 76 of 200, 7, 205 | 69 / 62, 7, 187 | 81 / 80, 7, 172 / 169 |
| 2-sigma step: detected within 200 / median delay / p95 delay | 181 / 182, 3, 6 | 184 / 183, 3, 6 | 188 / 186, 3 / 2, 6 |
| 4-sigma step: detected within 50 / median / p95 delay | 200, 0, 2 | 200, 0, 1 | 200, 0, 1 |
| false alarms per 10,000 (200 seeds, from 50 samples after filtering starts) | 3.28 / 3.40 | 2.05 / 2.08 | 3.21 / 3.25 |
| spike test, item 5 (190 of 200 needed) | passes | 190 | 187 (fails) |
| PRecent, filtered samples 1 to 8 after the start | 1.000 | 0.000 in every seed (learned and given Beta) | same |
| PRecent, filtered sample 9, median / max | 0.029 / 0.172 and 0.030 / 0.228 | 0.008 / 0.054 and 0.008 / 0.083 | 0.010 / 0.083 and 0.010 / 0.123 |
| learned Mu: max \|Prior().Mu - window mean\| | 0.0063 counts | 0.0063 counts (unchanged: it was already learned) | same |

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
| `KappaNewDefault` | 0.01 | samples | Kappa of runs born from a change (Config.KappaNew = 0); the smallest error right after a big step that still meets item 5 | measured, see "Bias and start-up" |
| `KappaNewBalanced` | 0.03 | samples | better small-step detection, a slightly larger error after a big step; misses item 5 (187 of 200) | same |
| `KappaNewSensitive` | 0.1 | samples | the best small-step detection, a larger error over the first 10 samples; misses item 5 (186 of 200) | same |
| `DefaultK` | 32 | runs | runs kept | this SPEC |

The datasheet figures are the sensor alone; a robot with motors and vibration is noisier, so a measured Beta or the filter's own learning (`Prior.Beta = 0`) is better where possible. The MPU-6050 bandwidth is taken as the DLPF corner (an approximation: the noise bandwidth is somewhat larger).

Not included, because no device in `x/devices` has a noise source for it: temperature (an MPU-6050 die temperature has no noise figure in the datasheet), battery voltage and an ADC (no such device package), the LD06 lidar (x/devices/lidar/ld06: no noise figure in the package), an audio envelope (its noise depends on the signal, not on a sensor figure). They come back when a source is given. This replaces the earlier draft names `BetaTemperatureC`, `BetaIMUAccelG`, `BetaIMUGyroDPS`, `BetaDistanceCM`, `BetaADC12Counts`, `BetaBatteryV`.

## Config table

| field | default | meaning, and what moving it does |
|---|---|---|
| Hazard | `HazardSensor` | 1/expected run length. **Larger: believes a change sooner, detects faster, false-alarms more. Smaller: trusts long calm runs, is slower to believe a change, false-alarms less** |
| Prior.Mu | learned (or 0 if Beta is given) | the level the FIRST run starts from; runs born from a change start at the Mean the filter was reporting |
| Prior.Kappa | 1 | samples' worth of belief in Mu for the first run; small = first samples override it |
| Prior.Alpha | 1 | confidence in the noise estimate; small = unsure, heavier tails |
| Prior.Beta | 0 = learn | Alpha x noise variance. Too small = every wobble is a change; too large = real steps are missed |
| K | 32 | runs kept; cost and memory are linear in K; the lightest is dropped each sample |
| Recent | `RecentDefault` | window of PRecent |
| LearnN | `LearnSamples` | samples used to learn Beta |
| KappaNew | 0 = `KappaNewDefault` (0.01) | belief, in samples, in the starting level of a run born from a change; never above Prior.Kappa. Smaller = less bias after a big step, wider fresh prediction (small steps believed later) |

Numbers: float32 everywhere, `github.com/chewxy/math32` for Exp, Log, Log1p, Lgamma (as the other filters, FILTERS-READ §4). No build tags. No fixed point. Memory: 24 B a run (20 B until ER-BOCPD-BIAS-GREEN-1 added `k0`), so 384 / 768 / 1,536 B for K = 16 / 32 / 64, plus a header of about 48 B. Zero heap allocation per sample (the slots are made once in `New`).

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
   - 1 sigma: detected in >= 30% of seeds within 200 samples (changed from >= 50% by ER-BOCPD-GREEN-1: a 1-sigma step carries 0.5 nat a sample, the hazard 1/250 costs ln 250 = 5.5 nats, and PRecent counts only runs of <= 8 samples, so it exceeds 0.5 only when the first 8 samples after the step already hold >= 5.5 nats: about 30% of seeds; measured 37.5%; with Recent = 16 it is 81%, with 32 it is 97%); the delay percentiles are reported without a limit.
   - After a detected 4-sigma step, Mean is within 0.5 sigma of the new level 20 samples later (median over seeds), and the same figure for `ma.Exponential` at the alpha that gives the same stationary noise is reported for comparison.
4. **Variance step** (sigma x4 at the step): detected in >= 95% of seeds within 100 samples; median delay <= 10.
5. **Spike.** One 10-sigma outlier in a stationary signal: PRecent pulses and Mean jumps (the model takes a 10-sigma point as a change: the long runs give it probability e^-50, so the new run's mean x/(Kappa+1) = 5 sigma wins), but from 10 samples after the spike through 100 samples after it Mean stays within 1 sigma of the level, and RunLength is > 40 at 100 samples after, in >= 95% of seeds (a spike must not reset the filter for good). (Changed by ER-BOCPD-GREEN-1: the first draft said Mean never moves by 1 sigma from the spike on, which would need the filter to ignore a 10-sigma point and contradicts item 3's one-sample detection of a 4-sigma step.)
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

16. **Learned Mu (ER-BOCPD-BIAS-RED-1).** After the learning window, `Prior().Mu` equals the mean of the window's samples (computed by the test in float64) within 1e-5 of its magnitude, for a window around 20000 with sigma 30 and `Prior.Mu` configured as 0, in every one of 200 seeds. Green on main already.
17. **Settled bias (ER-BOCPD-BIAS-RED-1).** Step at sample 400, 200 seeds, `ma.NewEMA(0.1)` beside the filter; case (i) ADC 20000 -> 40000, sigma 30, Mu 0, Kappa 1, learned Beta; case (ii) VL53L0X 600 -> 400 mm, sigma 49, `BetaVL53L0XIndoor33ms`, Mu 0, Kappa 1: at +100 the median |Mean - new level| is at most the EMA's; at +10 it is smaller than the EMA's. Red on main for case (i) at +100 (275 against 4.6 counts); green for (ii).
18. **Start-up rule (ER-BOCPD-BIAS-RED-1).** `PRecent` is exactly 0 for the first `Recent` samples the filter filters after a start, for a learned Beta (after the learning window) and for a given Beta (from the first sample), and again after `Reset()`; at the next sample it is above 0 (the runs born since are young) and below 1. Red on main (PRecent is 1.000 for those samples in every seed).

## Results (measured by ER-BOCPD-GREEN-1: host Apple M5, Go 1.27.2 darwin/arm64, math32 v1.11.1; K = 32, H = 1/250, Beta = 1 given unless stated; 200 seeds)

| measure | threshold | result |
|---|---|---|
| 4-sigma mean step: detected within 50, median / p95 delay | 100%, <= 3 / <= 6 | 200/200, 0 / 2 (K=16: 0 / 1; K=64: 0 / 2) |
| 1-sigma mean step: detected within 200 | >= 30% (see item 3) | 75/200 = 37.5% (K=16: 77; K=64: 72); with Recent 16: 163, Recent 32: 194 |
| 1-sigma mean step: median delay (samples) | reported | 7 (95th percentile 205 over detected seeds) |
| x4 variance step: detected within 100, median delay | >= 95%, <= 10 | 198/200 = 99%, median 1, p95 5 |
| Mean error 20 samples after a 4-sigma step, bocpd vs EMA | <= 0.5 sigma, EMA reported | 0.198 sigma (median); EMA at the alpha 0.0150 that gives the same stationary noise: 2.908 sigma |
| spike: Mean within 1 sigma from +10 to +100; RunLength back > 40 | >= 95% | 195/200 and 199/200, both 194/200 = 97%; Mean at the spike sample up to 6.2 sigma (median 4.65) |
| false alarms / 10,000, H = 1/50 | reported | 35.95 (K=16: 36.50; K=64: 35.85) |
| false alarms / 10,000, H = 1/250 | <= 10 | 3.00 (K=16: 3.10; K=64: 3.00) |
| false alarms / 10,000, H = 1/1000 | <= 5 | 0.75 (K=16: 0.75; K=64: 0.75) |
| 1-sigma step detected within 200, H = 1/50 / 1/250 / 1/1000 | reported | K=32: 177 / 75 / 33; K=16: 173 / 77 / 35; K=64: 171 / 72 / 32 (median delay 7 in every cell) |
| delay vs H monotone (1/50 <= 1/250 <= 1/1000) | yes | median delay 7 / 7 / 7: equal, so the inequality holds; the detected share falls with H as above |
| learned Beta ratio: median, share inside [1/1.5, 1.5] | [0.9, 1.1], >= 85% | 0.980, 94.4% at sigma 0.01, 1 and 100 alike (500 seeds, LearnN 64) |
| learned Beta bias with a 4-sigma step in the window | reported | median 1.110 (true 1) |
| learned Beta: false alarms / 10,000 at sigma 0.01, 1, 100 | <= 10 | 3.95, 3.95, 3.95 |
| each predefined Hazard/Beta pair, 4-sigma step | 100% within 50, median <= 3, p95 <= 6 | all 11 pairs 200/200; median delay 0 (1 for Slow), p95 1 to 2 |
| slow drift 0 to 3 sigma over 600 samples | final Mean > 1.5 | 2.50, 0 alarms |
| allocations a Process (K = 16/32/64) | 0 | 0 / 0 / 0 (testing.AllocsPerRun and the benchmark's allocs/op) |
| host ns a sample (K = 16 / 32 / 64) | K = 32 <= 10,000 | 560-680 / 1,060-1,085 / 1,970-2,005 (three runs each, Apple M5) |
| agreement with an independent float64 reference (no pruning, K = 600, 700 samples with a step and a spike) | reported | max \|Mean diff\| 9.2e-7, max \|PRecent diff\| 1.8e-7, RunLength equal at all 700 samples |
| TinyGo build (rp2040, esp32s3): added flash / RAM | builds; reported | not done here: ER-BOCPD-TINYGO-1 |

## Out of scope

Fixed point; a chain type; changepoint models other than Normal-Gamma (Poisson, multivariate); a latched change flag with a hold time (the desk's question 3 answer was "as recommended"); boards and flashing (the TinyGo item is a build, not a run).
