package iir

import (
	"fmt"
	"math"
	"math/cmplx"
	"math/rand/v2"
	"testing"
)

const svfTestFS = 48046.875 // the rate the owner's I2S clock makes

// svfRef is the same design in float64: Zavalishin's TPT state-variable low-pass, run with no rounding.
type svfRef struct{ a1, a2, a3, s1, s2 float64 }

func newSVFRef(fc, q, fs float64) *svfRef {
	g := math.Tan(math.Pi * fc / fs)
	a1 := 1 / (1 + g*(g+1/q))
	return &svfRef{a1: a1, a2: g * a1, a3: g * g * a1}
}

func (r *svfRef) process(x float64) float64 {
	v3 := x - r.s2
	v1 := r.a1*r.s1 + r.a2*v3
	v2 := r.s2 + r.a2*r.s1 + r.a3*v3
	r.s1 = 2*v1 - r.s1
	r.s2 = 2*v2 - r.s2
	return v2
}

// rms of a sine's response: the section runs for a while to settle (the slowest case is 100 Hz: its time constant is about 100 samples) and
// the output is measured over a whole number of periods of the tone.
func svfGainDB(run func(float64) float64, f, fs float64) float64 {
	const amp = 1 << 22 // half of full scale
	period := fs / f
	settle := int(20*period) + 4000
	n := int(math.Round(20 * period))
	var sum float64
	for i := range settle + n {
		y := run(amp * math.Sin(2*math.Pi*f/fs*float64(i)))
		if i >= settle {
			sum += y * y
		}
	}
	rms := math.Sqrt(sum / float64(n))
	return 20 * math.Log10(rms/(amp/math.Sqrt2))
}

// The integer section's magnitude at half, at and twice the cutoff is the float64 design's within 0.1 dB, for four cutoffs. The worst
// difference is logged.
func TestSVFMatchesTheFloatReference(t *testing.T) {
	worst := 0.0
	for _, fc := range []float64{100, 1000, 10000, 20000} {
		var f SVF
		f.Set(DesignSVF(fc, 0.7071, svfTestFS))
		ref := newSVFRef(fc, 0.7071, svfTestFS)
		for _, mult := range []float64{0.5, 1, 2} {
			tone := fc * mult
			if tone >= svfTestFS/2 {
				continue
			}
			f.Reset()
			*ref = *newSVFRef(fc, 0.7071, svfTestFS)
			got := svfGainDB(func(x float64) float64 { return float64(f.Process(int32(math.Round(x)))) }, tone, svfTestFS)
			want := svfGainDB(ref.process, tone, svfTestFS)
			d := math.Abs(got - want)
			worst = math.Max(worst, d)
			t.Logf("fc %6.0f Hz, tone %6.0f Hz: %+.4f dB, reference %+.4f dB, difference %.4f dB", fc, tone, got, want, d)
			if d > 0.1 {
				t.Errorf("fc %.0f tone %.0f: %.4f dB against %.4f dB", fc, tone, got, want)
			}
		}
	}
	t.Logf("worst difference %.4f dB", worst)
}

// An impulse followed by zeros: the output reaches exactly 0 and stays there. At 100 Hz, the slowest decay and the hardest one for a
// fixed-point section (the dead band of a rounded integrator is widest there).
func TestSVFHasNoLimitCycle(t *testing.T) {
	for _, c := range []struct {
		fc, q float64
		imp   int32
	}{{100, 0.7071, 1 << 22}, {100, 0.7071, -(1 << 22)}, {100, 0.7071, 1<<23 - 1}, {100, 0.7071, 1000}, {100, 1.2, 1 << 22}, {20, 0.7071, 1 << 22}, {1000, 0.7071, 1 << 22}} {
		var f SVF
		f.Set(DesignSVF(c.fc, c.q, svfTestFS))
		last := -1
		for i := range 200000 {
			x := int32(0)
			if i == 0 {
				x = c.imp
			}
			if f.Process(x) != 0 {
				last = i
			}
		}
		t.Logf("fc %.0f Q %.2f impulse %d: the last non-zero output is sample %d (zero from sample %d on, for 200000)", c.fc, c.q, c.imp, last, last+1)
		if last > 150000 {
			t.Errorf("fc %.0f Q %.2f impulse %d: still moving at sample %d", c.fc, c.q, c.imp, last)
		}
	}
}

// The same at random: bursts of 1 to 3 samples of random amplitude and sign, cutoffs from 20 Hz to 20 kHz and Q from 0.5 to 1.2. The output
// is 0 from some sample on in every trial; the latest such sample is logged.
func TestSVFDecaysToExactZeroAtRandom(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	latest := 0
	for range 200 {
		fc := math.Exp(math.Log(20) + rng.Float64()*(math.Log(20000)-math.Log(20)))
		q := 0.5 + rng.Float64()*0.7
		amp := int32(rng.IntN(1<<23-1)) + 1
		if rng.IntN(2) == 0 {
			amp = -amp
		}
		burst := 1 + rng.IntN(3)
		var f SVF
		f.Set(DesignSVF(fc, q, svfTestFS))
		last := -1
		for i := range 100000 {
			x := int32(0)
			if i < burst {
				x = amp
			}
			if f.Process(x) != 0 {
				last = i
			}
		}
		latest = max(latest, last)
		if last > 60000 {
			t.Errorf("fc %.1f Q %.2f burst %d x %d: still moving at sample %d", fc, q, burst, amp, last)
		}
	}
	t.Logf("200 trials: the latest last non-zero sample is %d", latest)
}

// Set keeps Q within what the state's headroom allows.
func TestSVFSetClampsQ(t *testing.T) {
	var a, b SVF
	a.Set(DesignSVF(5000, 1.2, svfTestFS))
	b.Set(DesignSVF(5000, 9, svfTestFS))
	if a != b {
		t.Errorf("Q 9 gave %+v, Q 1.2 gave %+v", b, a)
	}
}

// DC passes unchanged (gain exactly 1) and Follow starts a section from the signal: a step to x and a Follow(x) give the same steady output.
func TestSVFDCGainAndFollow(t *testing.T) {
	for _, fc := range []float64{100, 3000, 20000} {
		var f, g SVF
		f.Set(DesignSVF(fc, 0.7071, svfTestFS))
		g.Set(DesignSVF(fc, 0.7071, svfTestFS))
		g.Follow(1234567)
		var y int32
		for range 100000 {
			y = f.Process(1234567)
		}
		if y != 1234567 {
			t.Errorf("fc %.0f: DC 1234567 came out as %d", fc, y)
		}
		for range 10 {
			if y = g.Process(1234567); y != 1234567 {
				t.Errorf("fc %.0f: after Follow(1234567) the output is %d", fc, y)
			}
		}
	}
}

// Full-scale noise, with the output clipped to 24 bits like the section's, against the float64 reference: the difference is the coefficients'
// rounding (a gain error of a few 1e-5), not the arithmetic's noise.
func TestSVFTracksTheReferenceOnNoise(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	for _, fc := range []float64{100, 2000, 15000} {
		var f SVF
		f.Set(DesignSVF(fc, 0.7071, svfTestFS))
		ref := newSVFRef(fc, 0.7071, svfTestFS)
		worst := 0.0
		for i := range 100000 {
			x := int32(rng.IntN(1<<24)) - 1<<23
			got := float64(f.Process(x))
			want := math.Min(math.Max(ref.process(float64(x)), q30Min), q30Max) // the section saturates at 24 bits, the reference does not
			if i > 2000 {
				worst = math.Max(worst, math.Abs(got-want))
			}
		}
		t.Logf("fc %.0f Hz: worst difference from the float64 design on full-scale noise: %.1f least significant bits of 24", fc, worst)
		if worst > 8192 { // 2^-10 of full scale: coefficient rounding, not noise
			t.Errorf("fc %.0f: %.0f", fc, worst)
		}
	}
}

// The most resonant settings (Q up to 1.2, the most Set allows) driven at their own frequency by full-scale sines and square waves, up to the
// highest cutoff: the states stay inside 32 bits (a wrap is a difference of millions) and the output follows the float64 design, clipped to 24
// bits.
func TestSVFDoesNotWrapAtTheHighestQ(t *testing.T) {
	for _, q := range []float64{0.5, 0.7071, 1, 1.2} {
		for _, fc := range []float64{100, 1000, 10000, 20000, 0.42 * svfTestFS} {
			for _, wave := range []string{"sine", "square"} {
				var f SVF
				f.Set(DesignSVF(fc, q, svfTestFS))
				ref := newSVFRef(fc, q, svfTestFS)
				worst := 0.0
				for i := range 40000 {
					var x float64
					if wave == "sine" {
						x = math.Round((1<<23 - 1) * math.Sin(2*math.Pi*fc/svfTestFS*float64(i)))
					} else if math.Sin(2*math.Pi*fc/svfTestFS*float64(i)) >= 0 {
						x = 1<<23 - 1
					} else {
						x = -(1 << 23)
					}
					got := float64(f.Process(int32(x)))
					want := math.Min(math.Max(ref.process(x), q30Min), q30Max)
					if i > 5000 {
						worst = math.Max(worst, math.Abs(got-want))
					}
				}
				t.Logf("Q %.2f fc %5.0f Hz, full-scale %s at fc: worst difference from the float64 design %.0f least significant bits", q, fc, wave, worst)
				if worst > 1<<16 {
					t.Errorf("Q %.2f fc %.0f %s: %.0f", q, fc, wave, worst)
				}
			}
		}
	}
}

func ExampleSVF() {
	var f SVF
	f.Set(DesignSVF(1000, 0.7071, svfTestFS))
	var y int32
	for range 2000 {
		y = f.Process(1 << 20)
	}
	fmt.Println(y)
	// Output: 1048576
}

// svfResponse is the magnitude response of H = a2 g u / (1 - 2 a1/(z+1) + 2 a2 g/(z-1)), u = (z+1)/(z-1), the section's, at frequency w (rad/sample).
func svfResponse(a1, a2, g, w float64) float64 {
	z := complex(math.Cos(w), math.Sin(w))
	u := (z + 1) / (z - 1)
	return cmplx.Abs(complex(a2*g, 0) * u / (1 - complex(2*a1, 0)/(z+1) + complex(2*a2*g, 0)/(z-1)))
}

// The designed mantissas leave the response of the integer section within 0.018 dB of the design at every Q and cutoff of the range, wherever the
// design is above -60 dB (below that the section's own rounding is louder than any response error). Rounding each mantissa alone is 0.022 dB off
// at Q 1.2 (0.012 dB at the Butterworth), so a design that picks its mantissas badly shows here; the error that matters to the
// pedal, the noise floor of the whole section, is TestF1ErrorVsFloat64's in x/devices/i2slpf.
func TestDesignSVFResponseIsTheDesigns(t *testing.T) {
	for _, q := range []float64{0.5, ButterworthQ, 1, svfMaxQ} {
		worst := 0.0
		for fc := 100.0; fc <= 20000; fc *= 1.07 {
			c := DesignSVF(fc, q, svfTestFS)
			sc := math.Ldexp(1, int(c.E)+15)
			g := math.Tan(math.Pi * fc / svfTestFS)
			a1 := 1 / (1 + g*(g+1/q))
			for w := math.Pi * fc / svfTestFS / 8; w < math.Pi; w *= 1.05 {
				ideal := svfResponse(a1, a1*g, g, w)
				if ideal < 1e-3 {
					continue
				}
				got := svfResponse(float64(c.M1)/(1<<15), float64(c.M2)/sc, 8*float64(c.M3)/sc, w)
				d := math.Abs(20 * math.Log10(got/ideal))
				worst = math.Max(worst, d)
				if d > 0.018 {
					t.Fatalf("q %.2f fc %.0f Hz at %.0f Hz: %.4f dB from the design", q, fc, w*svfTestFS/2/math.Pi, d)
				}
			}
		}
		t.Logf("q %.2f: worst %.4f dB from the design", q, worst)
	}
}
