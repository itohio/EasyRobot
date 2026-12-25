---
type: algorithm
status: partial
tags: [easyrobot, dsp, measurement, audio]
workstream: W7
module: "[[dsp-core]]"
summary: "SNR and THD fields removed (2026-12-25, were placeholders); RMS, peak, mean, variance"
source: [x/math/dsp/measure.go]
tests: [x/math/dsp/measure_test.go]
test_result: pass
complete: no
correct: no
evidence: "go test -count=1 -v ./x/math/dsp/ → ok, 8 measure tests PASS (2026-11-09); probe: SNR = 20.00 dB for any input, THD always 0 (2026-11-09)"
---
# Signal measurements: RMS, peak, mean, variance, windowed RMS statistics

**What it does:** time-domain summary statistics of a real or complex signal, plus min/max/avg windowed RMS in dB. (Goertzel lives in the same file → [[goertzel]].)

**Where:** x/math/dsp/measure.go
- `MeasurementResult{RMS, Peak, Mean, Variance}` (SNR and THD were removed 2026-12-25: SNR was a constant 20 dB, THD always 0).
- `Measure1D(vecTypes.Vector)` :31-64; `Measure2D(matTypes.Matrix)` :67-100 (flat).
- `Measure1DC` / `Measure2DC` (C64 tensors, statistics of |z|) :251-348.
- `RMSStatistics{MinRMSDb, MaxRMSDb, AvgRMSDb}` :178-182; `CalculateRMSStatistics(vecTypes.Vector)` :186-248; `CalculateRMSStatisticsC` :402-477.

**Inputs → outputs:** float32 accumulators for Measure*; float64 sums for RMS statistics; dB = 20·log10(RMS) (full-scale reference = 1.0). Windowed stats use `n/100` sample windows (min 1), the last window may be partial.

| Quantity | Formula in code | Verdict |
|---|---|---|
| RMS, Peak, Mean | √(Σx²/n), max\|x\|, Σx/n | right (tests) |
| Variance | mean of (x − mean)² in float64, two passes (population, ÷n) | right (was Σx²/n − mean² in float32, which cancelled for large DC offsets; fixed 2026-12-25) |
| Measure1DC/2DC Mean, Variance | of \|z\|, not complex mean | semantic surprise |
| RMS stats min/max | over n/100-sample windows | partial last window can dominate min/max [derived] |

## Completeness review

- Complete: no — no SNR, THD, SINAD, ENOB, noise floor, crest factor, spectral flatness, or EVM (the SNR and THD fields were placeholders and are removed; implementing them needs a signal definition and a noise reference).
- Tested (PASS 2026-11-09): `TestMeasurements_Measure1D` (RMS/Peak/Mean for constant, alternating ±1 and ramp inputs; empty → zeros), `TestMeasurements_Measure2D` (mean, peak), `TestMeasurements_Measure1DC`/`_Measure2DC` (magnitude-based RMS/Peak/Mean), `TestCalculateRMSStatistics`/`…C` (finite, max ≥ min, empty → −Inf). None assert Variance.
- Correct: RMS, peak and mean per tests. The fixed-20 dB `SNR` and always-0 `THD` fields that this note used to flag are removed.
- Consumers: `CalculateRMSStatistics` in [[audio-modem-cli]] (`gen_*` / `recv_*` level reports). No in-repo caller of `dsp.Measure*` (grep `dsp\.Measure|\.SNR|\.THD`, 2026-11-09 and 2026-12-25; pkg.go.dev lists no importing package of x/math/dsp); receiver SNRs in [[modulation]] are computed by each demodulator, not here.

## TODOs

- [ ] Merge 1D/2D and real/complex duplicates (four near-identical bodies) — x/math/dsp/measure.go:31-100,251-348 #p3
- [ ] Windowed RMS: fold the partial last window into the previous one; make window count a parameter — x/math/dsp/measure.go:206-227 #p3

## Links

- Module: [[dsp-core]]
- Related: [[goertzel]]; SNR measurement need: [[W7-filters-codecs-voice]], [[modulation]]
