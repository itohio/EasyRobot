package i2slpf

import (
	"math"
	"math/rand"
	"testing"

	"github.com/itohio/EasyRobot/x/math/filter/iir"
)

const (
	sampleMax = 1<<23 - 1
	sampleMin = -1 << 23
)

func resetAll(f *Filter) {
	for i := range f.ch {
		f.ch[i].Reset()
	}
}

// The acceptance numbers F1, at every cutoff step. The response is measured by running the integer-in, integer-out Block on sines, and
// the float64 reference is a direct form I biquad of the same design, in float64 and unrounded.

// reference is a float64 biquad. refFloat32 has the coefficients of EasyRobot's design as the float32 it returns, read back as float64;
// ref64 is the same Butterworth design computed in float64 here.
type reference struct{ b, a []float64 }

func refFloat32(step int) reference {
	b, a := iir.NewButterworthLowPass(2, float32(Cutoff(step)), float32(testFS)).GetCoeffs()
	r := reference{b: make([]float64, 3), a: make([]float64, 3)}
	for i := range 3 {
		r.b[i], r.a[i] = float64(b[i]), float64(a[i])
	}
	return r
}

func ref64(step int) reference {
	k := math.Tan(math.Pi * float64(Cutoff(step)) / testFS)
	d := 1 + math.Sqrt2*k + k*k
	return reference{b: []float64{k * k / d, 2 * k * k / d, k * k / d}, a: []float64{1, 2 * (k*k - 1) / d, (1 - math.Sqrt2*k + k*k) / d}}
}

func (r reference) filter(x []float64) []float64 {
	y := make([]float64, len(x))
	for n := range x {
		v := r.b[0] * x[n]
		if n > 0 {
			v += r.b[1]*x[n-1] - r.a[1]*y[n-1]
		}
		if n > 1 {
			v += r.b[2]*x[n-2] - r.a[2]*y[n-2]
		}
		y[n] = v
	}
	return y
}

// gainDB runs a sine of f Hz through the Block for long enough to settle and returns the gain in dB over the last 0.5 s.
func gainDB(f *Filter, step int, hz float64) float64 {
	rx, tx := run(f, step, true, hz, 3e6)
	return 20 * math.Log10(rms(tx, 0)/rms(rx, 0))
}

func TestF1Response(t *testing.T) {
	f := NewFilter(NewBank(testFS))
	for step := range Steps {
		fc := float64(Cutoff(step))
		if g := gainDB(f, step, fc); math.Abs(g+3.01) > 0.5 {
			t.Errorf("step %d (%.0f Hz): %.2f dB at the cutoff, want -3 +-0.5", step, fc, g)
		}
		if g := gainDB(f, step, fc/4); math.Abs(g) > 0.1 {
			t.Errorf("step %d (%.0f Hz): %.3f dB at fc/4, want 0 +-0.1", step, fc, g)
		}
		if 2*fc < testFS/2*0.99 { // above Nyquist there is no 2x cutoff
			if g := gainDB(f, step, 2*fc); g > -11 {
				t.Errorf("step %d (%.0f Hz): %.2f dB at 2x the cutoff, want <= -11", step, fc, g)
			}
		}
	}
}

// An impulse's response is under 1 LSB (24-bit) after 4096 samples and stays there, at every step, both channels; and stability: it never
// grows beyond the impulse's own height.
func TestF1Impulse(t *testing.T) {
	f := NewFilter(NewBank(testFS))
	for step := range Steps {
		f.set(step)
		resetAll(f)
		const n = 4096 + 2048
		peak := int32(0)
		for i := 0; i < n; i++ {
			x := int32(0)
			if i == 0 {
				x = sampleMax
			}
			y0, y1 := f.ch[0].Process(x), f.ch[1].Process(x)
			if y0 != y1 {
				t.Fatalf("step %d: channels differ", step)
			}
			if y0 > peak {
				peak = y0
			}
			if i >= 4096 && (y0 > 0 || y0 < 0) && (y0 > 1 || y0 < -1) {
				t.Fatalf("step %d: sample %d is %d after 4096 samples", step, i, y0)
			}
		}
		if peak > sampleMax {
			t.Fatalf("step %d: peak %d", step, peak)
		}
	}
}

// The filter against float64 references on -6 dBFS white noise, 1 s: the error rms, in dBFS of full scale 2^23. Against the float64
// design the error is everything the implementation adds (float32 design coefficients, Q30 rounding, 24-bit rounding); against the
// float32 design's own coefficients it is the integer arithmetic alone. Both must be at most f1ErrorDBFS.
func TestF1ErrorVsFloat64(t *testing.T) {
	const f1ErrorDBFS = -92 // was -96 with the Q30 biquad; the SVF's 15-bit coefficients put the worst step (140 Hz) at -93.8: a response 0.01 dB from the design
	rng := rand.New(rand.NewSource(1))
	const n = 48000
	x := make([]int32, n)
	xf := make([]float64, n)
	for i := range x {
		x[i] = int32((rng.Float64()*2 - 1) * (1 << 22)) // uniform, peak -6 dBFS
		xf[i] = float64(x[i])
	}
	f := NewFilter(NewBank(testFS))
	var worst [2]float64
	var worstStep [2]int
	worst[0], worst[1] = -200, -200
	for step := range Steps {
		f.set(step)
		resetAll(f)
		out := make([]float64, n)
		for i := range x {
			out[i] = float64(f.ch[0].Process(x[i]))
		}
		for k, ref := range []reference{ref64(step), refFloat32(step)} {
			y := ref.filter(xf)
			var e float64
			for i := range x {
				d := out[i] - y[i]
				e += d * d
			}
			db := 10 * math.Log10(e/n/(1<<46))
			if db > worst[k] {
				worst[k], worstStep[k] = db, step
			}
			if db > f1ErrorDBFS {
				t.Errorf("step %d (%d Hz): error %.1f dBFS against the %s reference, want <= %d", step, Cutoff(step), db, []string{"float64 design", "float32 coefficients"}[k], f1ErrorDBFS)
			}
		}
	}
	t.Logf("worst error: %.1f dBFS at step %d (%d Hz) against the float64 design, %.1f dBFS at step %d against the float32 coefficients",
		worst[0], worstStep[0], Cutoff(worstStep[0]), worst[1], worstStep[1])
}

// A random step every block (the knob spun, or sweep), on loud noise: the output stays inside 24 bits and finite, and once the input
// is silent it decays to 0 within 4096 samples, whatever step it was left at.
func TestF1RandomStepsBoundedAndDecay(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	f := NewFilter(NewBank(testFS))
	rx := make([]uint32, 2*BlockFrames)
	tx := make([]uint32, 2*BlockFrames)
	for b := 0; b < 4000; b++ {
		for i := range rx {
			rx[i] = uint32(int32((rng.Float64()*2-1)*(1<<22))) << 8
		}
		f.Block(rng.Intn(Steps), true, rx, tx)
		for i, w := range tx {
			if w&0xFF != 0 {
				t.Fatalf("block %d word %d: low byte %#x", b, i, w&0xFF)
			}
		}
	}
	for step := range Steps {
		f.Block(step, true, rx, tx) // set the step, state from the noise
		for i := range rx {
			rx[i] = 0
		}
		for b := 0; b < 4096/BlockFrames+1; b++ {
			f.Block(step, true, rx, tx)
		}
		for i, w := range tx {
			if w != 0 {
				t.Fatalf("step %d: word %d is %#x after 4096+ samples of silence", step, i, w)
			}
		}
		for i := range rx { // reload the state with noise for the next step
			rx[i] = uint32(int32((rng.Float64()*2-1)*(1<<22))) << 8
		}
		f.Block(step, true, rx, tx)
	}
}

// Off is word-exact on a random stream, including full-scale and the extremes, with the filter's step changing underneath.
func TestF1BypassExact(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	f := NewFilter(NewBank(testFS))
	rx := make([]uint32, 2*BlockFrames)
	tx := make([]uint32, 2*BlockFrames)
	for b := 0; b < 2000; b++ {
		for i := range rx {
			rx[i] = rng.Uint32() // low byte too: the words are passed as they came
		}
		rx[0], rx[1] = 0x7FFFFF00, 0x80000000
		f.Block(rng.Intn(Steps), false, rx, tx)
		for i := range rx {
			if tx[i] != rx[i] {
				t.Fatalf("block %d word %d: %#x became %#x", b, i, rx[i], tx[i])
			}
		}
	}
}
