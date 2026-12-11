package iir

import (
	"math"
	"testing"
)

// The pedal's low-pass is a 2nd-order Butterworth between 100 Hz and 20 kHz in 64 log-spaced steps (internal/play lpf.go: iir.NewButterworthLowPass
// designed into iir.Q30Coeffs, run by iir.Q30). The SVF replaces it, so its magnitude response must be Q30's: five of the 64 steps, the lowest and
// the highest among them, each measured with sines from 20 Hz to 20 kHz on both sections, within 0.5 dB of each other.
//
// The sines are run through the real Process of each, so the comparison includes every rounding. Where the design itself is below -70 dB
// both outputs are a few least significant bits of noise and a ratio of them means nothing: there the test only requires that both stay
// below -55 dB.
func TestSVFResponseIsQ30sAtTheFiveCutoffsOfThePedal(t *testing.T) {
	steps := []int{0, 16, 32, 48, 63}
	var tones []float64
	for f := 20.0; f <= 20000.5; f *= math.Pow(2, 1.0/3) { // a third of an octave apart: 31 tones from 20 Hz to 20 kHz
		tones = append(tones, math.Round(f))
	}
	worst := 0.0
	for _, step := range steps {
		fc := math.Round(100 * math.Pow(200, float64(step)/63))
		b, a := NewButterworthLowPass(2, float32(fc), float32(svfTestFS)).GetCoeffs()
		c30 := DesignQ30(b, a)
		var q Q30
		q.Set(c30)
		var s SVF
		s.Set(DesignSVF(fc, ButterworthQ, svfTestFS))
		var worstHere, worstAt float64
		skipped := 0
		for _, f := range tones {
			if f >= svfTestFS/2 {
				continue
			}
			ideal := 20 * math.Log10(c30.Gain(f, svfTestFS))
			q.Reset()
			s.Reset()
			gq := svfGainDB(func(x float64) float64 { return float64(q.Process(int32(math.Round(x)))) }, f, svfTestFS)
			gs := svfGainDB(func(x float64) float64 { return float64(s.Process(int32(math.Round(x)))) }, f, svfTestFS)
			if ideal < -70 {
				skipped++
				if gq > -55 || gs > -55 {
					t.Errorf("fc %.0f Hz, tone %.0f Hz: the design is %.1f dB, Q30 gives %.1f dB and the SVF %.1f dB", fc, f, ideal, gq, gs)
				}
				continue
			}
			if d := math.Abs(gs - gq); d > worstHere {
				worstHere, worstAt = d, f
			}
			if d := math.Abs(gs - gq); d > 0.5 {
				t.Errorf("fc %.0f Hz, tone %.0f Hz: Q30 %.3f dB, SVF %.3f dB (design %.3f dB): %.3f dB apart", fc, f, gq, gs, ideal, d)
			}
		}
		t.Logf("step %2d, fc %5.0f Hz: worst difference SVF to Q30 %.3f dB (at %.0f Hz), %d of %d tones below -70 dB left out", step, fc, worstHere, worstAt, skipped, len(tones))
		worst = math.Max(worst, worstHere)
	}
	t.Logf("worst difference over the five cutoffs: %.3f dB", worst)
}
