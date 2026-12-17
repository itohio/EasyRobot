# Particle Filter Specification

## Overview

Package `particle` is a generic Monte Carlo localisation filter: N weighted guesses ("particles") of a state S (a position, a pose, a pose plus landmarks). Each update moves every particle by the control plus noise (motion), scores it against the measurement (weight), and, when too few particles still matter, resamples. It reports the weighted mean, the effective sample size and whether it resampled; the particles and weights stay readable for multi-modal beliefs.

Method: Monte Carlo localisation (Thrun, Burgard, Fox, Probabilistic Robotics, 2005, ch. 8) with systematic resampling and augmented-MCL recovery (table 8.3). Step 1 desk text: `ux/easyrobot/particle/PARTICLE-DESK.md`; the random-number answer: `RAND-ANSWER.md` there.

Decisions taken from the owner's answers of 2026-12-17 (parent OR-ER-PARTICLE):
1. 1-D ToF corridor first, then the 2-D lidar room (this SPEC covers the 1-D step; the 2-D room is a later step).
2. S3 for both; plain Go on linux/arm64 (Raspberry Pi Zero 2) must build and pass.
3. The weight model is selected in `Config`, with built-ins and a user `Sensor` as the escape hatch.
4. Kidnapped recovery in v1, off by default, tested on a feature-dense map.
5. Tables for 1-D maps, `mat.Matrix` grids for 2-D; no map file format.
6. The standard library `math/rand/v2`, handed in by the caller; no own generator.
7. FastSLAM only through the generic state and the `Copy` hook.

Package path: `x/math/filter/particle/` (`particle.go`, `constants.go`, `weight.go`, `particle_test.go`, this file), the house layout of `bocpd/`, `kalman/`, `ma/`.

## Interfaces implemented

From `x/math/filter/filter.go`, asserted at compile time in the package: `filter.Filter[Input[U, Z], Estimate[S]]` (filter.go:11-16): `Update(timestep, input)`, `Reset()`, `Input()`, `Output()`. `timestep` is the control's dt. Not `filter.Processor` (filter.go:18-21): it has one type in and out; a localiser takes a control and a measurement.

## Type definitions

```go
package particle // x/math/filter/particle

import "math/rand/v2"

type Motion[S, U any] interface { // moves ONE particle: dst = src advanced by u over dt, plus noise; dst and src may alias
	Move(dst, src *S, u U, dt float32, r *rand.Rand)
}
type Sensor[S, Z any] interface { // a likelihood factor >= 0 (not a log) for z at this particle; larger = better
	Weight(s *S, z Z) float32
}
type WeightModel uint8
const (
	WeightUser     WeightModel = iota // the Sensor given to New is used
	WeightBell                        // floor + 1/(1+u)^2, u = d^2/(2 sigma^2): no exp; the RP2040 default
	WeightGaussian                    // floor + exp(-u): exact; the S3, host and Pi default
)
type Input[U, Z any] struct {
	Control U
	Meas    Z
	HasMeas bool // false: predict only (odometry at 100 Hz, ToF at 30 Hz)
}
type Estimate[S any] struct {
	Mean      S       // Config.Mean over the particles; the zero S when Config.Mean is nil
	ESS       float32 // 1/sum(w^2) after the last Correct, before any resampling (the figure the resampling decision used), in [1, N]
	Resampled bool
	Injected  int     // fresh Init particles added by the last update
}
type Config[S any] struct {
	N          int                                  // particles, >= 2
	Rand       *rand.Rand                           // required; made once by the caller (rand.New(rand.NewPCG(a, b))); the filter owns no generator
	Init       func(s *S, r *rand.Rand)             // draws one particle from the initial belief (also used for injection); required
	Copy       func(dst, src *S)                    // nil = plain assignment; a state holding slices supplies a deep copy
	Mean       func(out *S, ps []S, w []float32)    // weighted mean (a pose needs a circular heading mean); nil = none
	ResampleAt float32                              // resample when ESS < ResampleAt*N, in (0,1]; 0 = ResampleESS
	AlphaSlow, AlphaFast float32                    // augmented MCL rates; both 0 = recovery off (the default); else 0 < slow < fast <= 1
	Weight     WeightModel                          // WeightUser by default
	Expect     func(s *S) float32                   // built-in models only: the reading a sensor at s should give; required then
	Sigma      float32                              // built-in models only: the reading's sigma; 0 = SigmaToF
	Floor      float32                              // built-in models only: constant added to every weight; 0 = SensorFloor
}
func New[S, U, Z any](cfg Config[S], m Motion[S, U], s Sensor[S, Z]) *Filter[S, U, Z]
func (f *Filter[S, U, Z]) Update(timestep float32, in Input[U, Z]) // Predict(u, dt) then, if HasMeas, Correct(z)
func (f *Filter[S, U, Z]) Predict(u U, dt float32)
func (f *Filter[S, U, Z]) Correct(z Z)
func (f *Filter[S, U, Z]) Reset()                // every particle redrawn from Init, weights 1/N; the Rand is NOT reseeded
func (f *Filter[S, U, Z]) Input() Input[U, Z]
func (f *Filter[S, U, Z]) Output() Estimate[S]
func (f *Filter[S, U, Z]) Particles() []S        // read only
func (f *Filter[S, U, Z]) Weights() []float32    // read only, sums to 1
```

1. **Random numbers.** Motion noise is `float32(r.NormFloat64())` (correct tails; the four-uniform sum of the step-1 sketch stops at 3.46 sigma and has 6x too little mass beyond 3 sigma, RAND-ANSWER §4); uniforms are `r.Float32()`. Resampling draws one `Float32`. The filter calls nothing but these two methods; there is no `Rand` type in this package. `Config.Rand == nil` panics in `New`.
2. **Weight selection.** With `Weight == WeightUser`, `New` requires `s != nil`. With a built-in model, `s` must be nil, `Expect` must be non-nil and `Z` must be `float32`; `New` panics otherwise (the Z check is `any(*new(Z)).(float32)`). With d = z - Expect(s), u = d*d/(2*Sigma*Sigma): `WeightBell` = Floor + 1/((1+u)*(1+u)); `WeightGaussian` = Floor + exp(-u), `exp` from `github.com/chewxy/math32` (float32, pure Go on the RP2040 and S3; `math32@v1.11.1/exp.go:3-10`). A scalar reading is all a built-in covers; several beams use a `Sensor` that multiplies factors. Doc comments on both constants say when to pick them: Bell on a soft-float chip (RAND-ANSWER §3 and PARTICLE-DESK §6: `exp` is 49 percent of a Gaussian particle's cost on the RP2040), Gaussian elsewhere.
3. **Recovery** is off unless both alphas are non-zero. When on, the averaging rule is ROS amcl's (augmented MCL, Probabilistic Robotics table 8.3): at EVERY `Correct`, with w_avg the mean of the raw likelihoods over the particles, w_slow += AlphaSlow (w_avg - w_slow) and w_fast += AlphaFast (w_avg - w_fast) (both start at the first w_avg after New or Reset); after a resample a fraction max(0, 1 - w_fast/w_slow) of the new particles is replaced by `Init` draws; `Estimate.Injected` counts them. Without a resample nothing is injected.
4. **Impossible readings.** If after `Correct` the weights are all zero or not finite (a user `Sensor` returning 0 or NaN), the belief restarts from `Init`, weights 1/N, `Injected = N`, as bocpd restarts when every run is impossible.
5. **Config checks (panic in `New`, like `bocpd.New`):** `N` < 2, nil `Rand`, nil `Init`, `ResampleAt` outside [0,1], exactly one alpha zero or `AlphaSlow >= AlphaFast` or either above 1 or negative, `Sigma` < 0, `Floor` < 0, and the weight-model rules of item 2.
6. **FastSLAM support is the generic S and the `Copy` hook only.** Resampling copies with `Copy` when non-nil; no landmark code in this package.

## Named constants (`constants.go`; each gets a doc comment: application, value, why, source)

| name | value | application and why | source |
|---|---|---|---|
| `ResampleESS` | 0.5 | resample below half the effective particles | Arulampalam et al. 2002 (conventional); step-1 sketch |
| `ParticlesCorridor1D` | **500** (decision D1) | one ToF beam along a corridor with look-alike obstacles; N = 200 does not meet the tracking threshold (item 10) | measured, item 10; the desk said 200 |
| `ParticlesRoom2D` | 300 | pose in a room, 18 lidar beams (2-D step) | assumption; ROS amcl range |
| `ParticlesGlobal2D` | 1000 | robot may be anywhere | assumption; Nav2 amcl 500-2000 |
| `SigmaToF` | 0.07 m | VL53L0X: datasheet sigma 49 mm (`sqrt(bocpd.BetaVL53L0XIndoor33ms)`, `bocpd/constants.go:39-42`) x 1.4 for map error | datasheet DS11555; the 1.4 is an assumption |
| `SensorFloor` | 0.02 | added to every weight (peak 1): one outlier cannot kill every particle | step-1 sketch; amcl `laser_z_rand` 0.05 |
| `MotionSigma1D` | 0.004 m per step | odometer noise at 30 Hz, 0.25 m/s | assumption; step-1 sketch |
| `MotionAlpha2D` | 0.2 | the four odometry noise alphas (2-D step) | amcl `odom_alpha1..4` |
| `RecoverySlow`, `RecoveryFast` | 0.0005, 0.3 (decision D2, measured: table under item 12) | augmented MCL rates for 30 Hz; the only pair of the 16 swept that meets item 12 with margin (90/100 within 30 s, median 8.0 s) | the item 12 sweep, 100 seeds per pair |

Decisions for the reviewer and the owner, listed so no number changes silently:
- **D1.** The desk's N = 200 gave a 3.3 m 95th percentile in the tracking test below (some seeds lock onto a wrong alias); N = 500 gives 3.5 cm. Recommendation: `ParticlesCorridor1D = 500` (memory: 2 x 4 + 4 B per float32 particle, 6 KB; 1-D cost on the S3 is a few hundred microseconds at that N, estimate in PARTICLE-DESK §6).
- **D2.** The desk's and the sketch's rates (0.001 / 0.1 and 0.01 / 0.3) were chosen on a sparse map and an implementation that updated the averages only at a resample; with amcl's rule (item 3) 0.01 / 0.3 gives 69/100 on item 12's map. The sweep under item 12 picks 0.0005 / 0.3. Off by default regardless.

## Invariants (each a test)

7. **No allocation after `New`:** `testing.AllocsPerRun(1000, ...)` = 0 for `Update`, for `Predict` alone and for `Correct` alone, at N = 500, with a user `Sensor`, `WeightBell` and `WeightGaussian`, and with recovery on. The measured window of 1,001 updates (after convergence and a 3 m kidnap) must contain (i) at least one resample, so that the zero covers the resample path, and (ii) only resamples that obey the rule of item 9: in every update `Resampled` is true exactly when `Output().ESS < ResampleESS x N`.
8. **Determinism:** two filters built with `rand.New(rand.NewPCG(1, 2))` and driven by the same inputs for 1,000 updates give `==` equal `Output().Mean`, `ESS`, `Injected`, every particle and every weight (float32 bit patterns). After re-seeding the caller's generator with `PCG.Seed(1, 2)` and then calling `Reset` (the reseed comes first, so `Reset`'s `Init` draws come from the reseeded stream), the replay is equal again.
9. **Resampling rule:** systematic (low-variance) resampling, one `Float32` draw per resample, O(N), no sort. It happens only when ESS < ResampleAt x N after a `Correct`: test with `ResampleAt` = 0.5, a fixture of 4 particles with weights set by a `Sensor` so that ESS is 3.2 (no resample, `Resampled` false, particles unchanged) and 1.2 (resample, `Resampled` true); weights are 1/N after a resample. Weights sum to 1 within 1e-4 and ESS is in [1, N] after every update.
   Also: an impossible reading (item 4) leaves finite state and `Injected = N`; `Reset` restores the initial belief; `Copy` is called when non-nil, for every copied particle, and never aliases slices between particles (a state holding a slice survives resampling intact).

## Acceptance tests (fixed thresholds)

Common setup for items 10 to 12 (the step-1 sketch's, scratch only): obstacles are passable point features; a VL53L0X looks forward and reads the distance to the next feature ahead, capped at 2.0 m; map cells 0.05 m; the robot drives at 0.25 m/s with 3 percent slip noise (normal) and bounces at 0.1 m and 9.9 m; odometry noise 0.01 m/s; ToF noise 0.049 m; 30 Hz; the filter uses `Init` uniform over [0, 10) m, `MotionSigma1D`, `WeightBell`, `SigmaToF`, `SensorFloor`; the generator for simulator noise is `rand.New(rand.NewPCG(1000+seed, 0))` and the filter's `rand.New(rand.NewPCG(seed, 0))`, seeds 0 to 99.

10. **1-D tracking.** Map A: features at 2.0, 5.5, 8.0 and 10.0 m (a 10 m corridor). Robot starts at 0.3 m, N = `ParticlesCorridor1D` (500), recovery off. Error = |Mean - truth| for every update from 10 s to 30 s, pooled over the 100 seeds (60,000 values): **median <= 2 cm and 95th percentile <= 10 cm.** Sketch measurement (xorshift filter noise, otherwise as above): N = 500: median 1.0 cm, p95 3.5 cm; N = 200: median 1.3 cm, p95 3.33 m. At N = 200 the test fails, so the SPEC changes the constant (D1) and the test says N = 500 explicitly.
11. **Ambiguity.** Map B: features at 2.0, 7.0, 8.0 and 10.0 m. Robot starts at 1.0 m, stays still for 3 s (u = 0), N = 500, recovery off. After 3 s, in at least **80 of 100 seeds** the belief has between 10 and 90 percent of its weight within 0.3 m of the truth and more than 10 percent within 0.3 m of the aliased positions 6.0, 7.0 or 9.0 m (two or more clumps; `Particles()` and `Weights()` expose them). The robot then drives forward at 0.25 m/s for 15 s (to 4.75 m, past the feature at 2.0 m that tells the places apart): in at least **90 of 100 seeds** at least 90 percent of the weight is within 0.3 m of the truth. Sketch: 86/100 and 97/100.
12. **Kidnapped, feature-dense map.** Map C: features at 0.6, 1.9, 2.7, 3.8, 4.5, 5.9, 6.8, 7.8, 8.4, 9.4 and 10.0 m (a feature about every metre, irregular so places differ). Robot starts at 0.3 m; at 30 s it is moved 3 m (+3 m if x < 5 m, else -3 m); N = 500. Recovery = 30 consecutive updates with |Mean - truth| < 0.15 m. With recovery on (`RecoverySlow`, `RecoveryFast`): **median recovery time <= 12 s and at least 80 of 100 seeds recovered within 30 s.** With recovery off: **median >= 15 s** (the filter recovers only when the robot next meets distinguishing evidence; the test pins what injection changes). Sketch: on = median 8.0 s, 86/100 within 30 s, p95 22.7 s; off = median 20.2 s, 100/100 (an unrecovered seed counts as +Inf in the median). Averaging rule: amcl's, every `Correct` (item 3). **Sweep** of the recovery rates on exactly this test (final code, 100 seeds per pair, N = 500; recovered within 30 s / median; recovery off: 100/100, 20.2 s). The default is the pair that meets the thresholds with margin:

| RecoverySlow \ RecoveryFast | 0.05 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|
| 0.0005 | 81 / 12.1 s | 78 / 12.2 s | 83 / 9.1 s | **90 / 8.0 s** |
| 0.001 | 68 / 12.2 s | 77 / 14.4 s | 69 / 14.6 s | 69 / 12.1 s |
| 0.002 | 73 / 12.5 s | 74 / 14.6 s | 59 / 16.1 s | 58 / 15.9 s |
| 0.005 | 74 / 12.3 s | 61 / 16.3 s | 65 / 16.2 s | 70 / 14.7 s |
| (0.01, 0.3 for reference) | | | | 69 / 10.9 s |

`RecoverySlow` = 0.0005, `RecoveryFast` = 0.3: 90/100 and 8.0 s meet "median <= 12 s and at least 80 of 100" (0.0005 / 0.2 also meets it: 83 and 9.1 s). The table is one 100-seed sample per pair, so neighbouring cells differ by seed noise; the thresholds are unchanged.
13. **Weight-model selection.** Each built-in is chosen through `Config` and gives its own known result. A 2-particle fixture (`Init` sets expected readings e1 = 1.00 m and e2 = 1.07 m via `Expect`; `Sigma` = 0.07, `Floor` = 0.02, z = 1.00 m, `ResampleAt` small enough not to resample): d = 0 and 1 sigma, so u = 0 and 0.5. `WeightBell`: raw weights 1.02 and 0.02 + 1/2.25 = 0.464444; `WeightGaussian`: 1.02 and 0.02 + exp(-0.5) = 0.626531; after normalisation `Weights()` equals raw / sum within 1e-6 (so the two models give different weights for the same fixture). A third check: with `WeightUser` and a `Sensor` returning a constant, the weights stay 1/N. A fourth: the Z != float32 and missing-`Expect` panics of item 2.
14. **Interface.** `var _ filter.Filter[particle.Input[float32, float32], particle.Estimate[float32]] = (*particle.Filter[float32, float32, float32])(nil)` compiles; all `Config` panics of item 5 are tested.

## Platforms

15. **Plain Go, linux/arm64 (the Raspberry Pi Zero 2):** `GOOS=linux GOARCH=arm64 go test -c ./x/math/filter/particle/` builds; all tests above pass under standard Go on the host. `go test -bench` numbers taken on the Mac are labelled "host arm64 (Mac)", never "Pi".
16. **TinyGo:** `tinygo build -target=esp32s3-generic` and `-target=waveshare-rp2040-zero` of a one-file program that builds the 1-D example, each with `-print-allocs=particle` (and `-print-allocs=math/rand`): the package lists the allocations in `New` only; flash and RAM recorded per target against an empty main. `math/rand/v2` PCG costs +16.6 kB flash on the RP2040 and +13.0 kB on the S3 (RAND-ANSWER §3).
17. **Board numbers on the S3 only in Leader's slot;** the RP2040 build needs no board numbers. Every cost figure in PARTICLE-DESK §6 stays marked ESTIMATE until the S3 run replaces it.

## Out of scope

18. The 2-D lidar room model (a later step, after the 1-D step lands), table trig (OR-ER-FASTMATH), the ray-cast hoist (OR-ER-RAYCAST-HOIST), the likelihood field, the `slam.SLAM`-shaped wrapper, FastSLAM landmark code, and a map file format.
