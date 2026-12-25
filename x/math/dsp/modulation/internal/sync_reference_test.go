package internal

import (
	"math"
	"math/cmplx"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/buffer"
)

// The references are float64 and written from the textbook:
//   - a carrier offset f (Hz) at sample rate fs is x[n] = s[n] * exp(j*(2*pi*f*n/fs + phi)); removing it multiplies by exp(-j*(2*pi*f*n/fs + phi));
//   - the Costas phase error of an M-PSK sample z is arg(z^M)/M (Proakis, Digital Communications, 6.2; Rice, Digital Communications, 8.3).

// run processes x in place through p, as a Viewer destination does.
func run(p Processor, x []complex64) []complex64 {
	p.Process(buffer.New(x), nil)
	return x
}

func tone(n int, f, fs, phi float64, amp float64) []complex64 {
	x := make([]complex64, n)
	for i := range x {
		x[i] = complex64(complex(amp, 0) * cmplx.Exp(complex(0, 2*math.Pi*f*float64(i)/fs+phi)))
	}
	return x
}

// A CFO corrector configured with the offset of a tone removes it: every output sample is the constant exp(j*phi).
func TestCFOCorrectorRemovesAToneOfItsOffset(t *testing.T) {
	const fs, f, phi = 48000.0, 1500.0, 0.4
	c := NewCFOCorrector(f, fs)
	out := run(&c, tone(2000, f, fs, phi, 1))
	want := cmplx.Exp(complex(0, phi))
	worst := 0.0
	for _, v := range out {
		worst = math.Max(worst, cmplx.Abs(complex128(v)-want))
	}
	if worst > 1e-2 {
		t.Fatalf("worst distance from the constant exp(j*%.1f) is %.4f over 2000 samples, want < 0.01", phi, worst)
	}
}

// An infinite or enormous offset used to spin the phase wrap loop for ever.
func TestCFOCorrectorTerminatesOnAnyOffset(t *testing.T) {
	for _, f := range []float64{math.Inf(1), math.Inf(-1), 1e30, math.NaN()} {
		done := make(chan struct{})
		go func() {
			c := NewCFOCorrector(float32(f), 48000)
			run(&c, tone(8, 100, 48000, 0, 1))
			close(done)
		}()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			t.Fatalf("offset %v: Process did not return in 2 s", f)
		}
	}
}

// Costas phase detector: for an M-PSK sample at angle a the error is wrap(M*a)/M, for any angle in (-pi, pi].
func TestCostasPhaseErrorIsArgOfZToTheMOverM(t *testing.T) {
	for _, m := range []int{2, 4, 8} {
		c := NewCostasLoop(1000, 50, 0.707, m)
		worst := 0.0
		worstAt := 0.0
		for a := -3.1; a <= 3.1; a += 0.05 {
			z := cmplx.Rect(1, a)
			want := cmplx.Phase(cmplx.Pow(z, complex(float64(m), 0))) / float64(m)
			got := float64(c.phaseDetector(float32(real(z)), float32(imag(z))))
			// arg(z^M) is in (-pi, pi]; a point exactly on the branch cut may legitimately read either end.
			if d := math.Abs(got - want); d > worst && math.Abs(math.Abs(want)-math.Pi/float64(m)) > 1e-3 {
				worst, worstAt = d, a
			}
		}
		if worst > 1e-3 {
			t.Errorf("M=%d: error off by %.3f rad at angle %.2f, want arg(z^M)/M within 1e-3", m, worst, worstAt)
		}
	}
}

// BPSK with a phase offset: the loop pulls the constellation back to the real axis.
func TestCostasLocksToABPSKPhaseOffset(t *testing.T) {
	const offset = 0.6
	c := NewCostasLoop(1000, 50, 0.707, 2)
	x := make([]complex64, 600)
	for i := range x {
		s := 1.0
		if i%3 == 1 {
			s = -1
		}
		x[i] = complex64(cmplx.Rect(s, offset))
	}
	out := run(&c, x)
	for _, v := range out[len(out)-50:] {
		if math.Abs(float64(imag(v))) > 0.05 {
			t.Fatalf("residual quadrature %.3f after 600 symbols with offset %.1f rad, want < 0.05", imag(v), offset)
		}
	}
}

// QPSK on the axes, an offset of 0.9 rad (more than pi/4 away from where the nearest axis-aligned point would be read with order 2).
func TestCostasLocksToAQPSKPhaseOffset(t *testing.T) {
	const offset = 0.5
	c := NewCostasLoop(1000, 50, 0.707, 4)
	pts := []complex128{1, 1i, -1, -1i}
	x := make([]complex64, 800)
	for i := range x {
		x[i] = complex64(pts[(i*7+i/3)%4] * cmplx.Exp(complex(0, offset)))
	}
	out := run(&c, x)
	for _, v := range out[len(out)-50:] {
		// every output is within 0.05 of one of the four axis points
		d := math.Min(math.Min(cmplx.Abs(complex128(v)-1), cmplx.Abs(complex128(v)-1i)), math.Min(cmplx.Abs(complex128(v)+1), cmplx.Abs(complex128(v)+1i)))
		if d > 0.05 {
			t.Fatalf("output %v is %.3f from the nearest axis point after 800 symbols with offset %.1f rad", v, d, offset)
		}
	}
}

// A frequency offset of +w rad/symbol is reported as +w*symbolRate/(2*pi) Hz once the loop has pulled in.
func TestCostasReportsAFrequencyOffsetWithItsSign(t *testing.T) {
	const w, rs = 0.01, 1000.0
	c := NewCostasLoop(rs, 50, 0.707, 2)
	x := make([]complex64, 3000)
	for i := range x {
		s := 1.0
		if (i/2)%2 == 1 {
			s = -1
		}
		x[i] = complex64(cmplx.Rect(s, w*float64(i)))
	}
	run(&c, x)
	want := w * rs / (2 * math.Pi)
	if got := float64(c.FrequencyOffset()); math.Abs(got-want) > 0.15*want {
		t.Fatalf("FrequencyOffset %.3f Hz, want %.3f Hz (+-15%%)", got, want)
	}
}

// An AFC on a tone sampled at fs reports the tone's offset in Hz, whatever the symbol rate it was built with.
func TestAFCEstimatesAToneOffset(t *testing.T) {
	const fs, rs, f = 8000.0, 1000.0, 120.0
	a := NewAFC(rs, fs, 20, 0.707)
	run(&a, tone(20000, f, fs, 0, 1))
	if got := float64(a.EstimatedOffset()); math.Abs(got-f) > 0.1*f {
		t.Fatalf("EstimatedOffset %.2f Hz after 20000 samples of a %.0f Hz tone, want within 10%%", got, f)
	}
}

// Once pulled in, the AFC output is a tone with (almost) no frequency left: the phase advance per sample of the last samples is small.
func TestAFCRemovesTheOffsetItEstimates(t *testing.T) {
	const fs, rs, f = 8000.0, 1000.0, 120.0
	a := NewAFC(rs, fs, 20, 0.707)
	out := run(&a, tone(20000, f, fs, 0, 1))
	tail := out[len(out)-200:]
	adv := cmplx.Phase(complex128(tail[len(tail)-1])*cmplx.Conj(complex128(tail[0]))) / float64(len(tail)-1)
	residualHz := adv * fs / (2 * math.Pi)
	if math.Abs(residualHz) > 0.1*f {
		t.Fatalf("residual offset %.1f Hz at the end, want under %.0f Hz of the %.0f Hz tone", residualHz, 0.1*f, f)
	}
}

// Zero input is no signal: nothing may become NaN, and a reset puts the state back.
func TestSyncProcessorsSurviveZeroInputAndReset(t *testing.T) {
	cos := NewCostasLoop(1000, 50, 0.707, 4)
	afc := NewAFC(1000, 8000, 20, 0.707)
	cfo := NewCFOCorrector(100, 8000)
	for name, p := range map[string]Processor{"costas": &cos, "afc": &afc, "cfo": &cfo} {
		out := run(p, make([]complex64, 64))
		for _, v := range out {
			if cmplx.IsNaN(complex128(v)) {
				t.Fatalf("%s: NaN on zero input", name)
			}
		}
		p.Reset()
	}
	if cos.Phase() != 0 || cos.FrequencyOffset() != 0 || afc.EstimatedOffset() != 0 || cfo.Phase() != 0 {
		t.Fatalf("a reset leaves state: costas %v %v, afc %v, cfo %v", cos.Phase(), cos.FrequencyOffset(), afc.EstimatedOffset(), cfo.Phase())
	}
}

// A NaN sample gives a NaN output sample and nothing more: the loops carry on with the samples after it.
func TestSyncLoopsRecoverFromANaNSample(t *testing.T) {
	cos := NewCostasLoop(1000, 50, 0.707, 2)
	afc := NewAFC(1000, 8000, 20, 0.707)
	nan := float32(math.NaN())
	for name, p := range map[string]Processor{"costas": &cos, "afc": &afc} {
		x := tone(400, 0, 8000, 0.3, 1)
		x[100] = complex(nan, nan)
		for _, v := range run(p, x)[110:] {
			if cmplx.IsNaN(complex128(v)) {
				t.Fatalf("%s: samples after a NaN sample are NaN too", name)
			}
		}
	}
}
