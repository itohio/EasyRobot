package internal

import (
	"math"
	"math/rand"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/buffer"
)

// Reference (float64, Gardner, "A BPSK/QPSK timing synchronizer", IEEE Trans. Commun. 1986; Rice, Digital Communications, 8.4):
// a BPSK stream a_k filtered by a raised-cosine pulse p(t) (t in symbols, rolloff 0.5), sampled at 4 samples per symbol, delayed by delta symbols and with a
// symbol clock that is off by eps. The timing recovery has to find the instants at which the stream is at its peaks, whatever the delay, and keep them.

func raisedCosine(t, beta float64) float64 {
	if t == 0 {
		return 1
	}
	den := 1 - 4*beta*beta*t*t
	if math.Abs(den) < 1e-9 { // t = 1/(2*beta): the limit of the pulse
		return math.Pi / 4 * math.Sin(math.Pi*t) / (math.Pi * t)
	}
	return math.Sin(math.Pi*t) / (math.Pi * t) * math.Cos(math.Pi*beta*t) / den
}

func bpskStream(symbols []float64, sps int, delta, eps float64) []complex64 {
	n := len(symbols) * sps
	x := make([]complex64, n)
	for i := range x {
		t := float64(i)/float64(sps)*(1+eps) - delta // time in symbols of the true clock
		var v float64
		k0 := int(math.Floor(t))
		for k := k0 - 8; k <= k0+9; k++ {
			if k >= 0 && k < len(symbols) {
				v += symbols[k] * raisedCosine(t-float64(k), 0.5)
			}
		}
		x[i] = complex(float32(v), 0)
	}
	return x
}

func randomSymbols(n int, seed int64) []float64 {
	r := rand.New(rand.NewSource(seed))
	s := make([]float64, n)
	for i := range s {
		s[i] = float64(2*r.Intn(2) - 1)
	}
	return s
}

// recoverTiming runs the stream through a timing recovery, read from a source and written to an empty destination, and returns the symbols it put out.
func recoverTiming(t *testing.T, tr *TimingRecovery, x []complex64) []complex64 {
	t.Helper()
	dst := buffer.New(make([]complex64, 0, len(x)))
	done := make(chan struct{})
	go func() {
		tr.Process(dst, buffer.New(append([]complex64(nil), x...)))
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("TimingRecovery.Process did not return in 5 s")
	}
	return dst.Items()
}

// After the loop has pulled in, the output is the transmitted symbols, one per symbol period, at the peak of the pulse, whatever the delay of the stream.
func TestTimingRecoveryFindsThePeaksOfADelayedStream(t *testing.T) {
	const sps = 4
	for _, delta := range []float64{0, 0.3, 0.45, 0.8} {
		syms := randomSymbols(2000, 7)
		tr := NewTimingRecovery(1000, 1000*sps, 10, 0.707)
		out := recoverTiming(t, &tr, bpskStream(syms, sps, delta, 0))
		if len(out) < 1800 || len(out) > 2000 {
			t.Fatalf("delay %.1f: %d symbols out of 2000 in, want one per symbol period", delta, len(out))
		}
		tail := out[len(out)-420 : len(out)-20] // the last symbols come after the end of the signal
		// find the lag and polarity that line the tail up with the sent symbols
		best := 0
		for lag := -4; lag <= 4; lag++ {
			for _, pol := range []float64{1, -1} {
				ok := 0
				for i, v := range tail {
					j := len(syms) - 420 - (len(out) - len(syms)) + i + lag
					if j >= 0 && j < len(syms) && float64(real(v))*syms[j]*pol > 0.7 {
						ok++
					}
				}
				if ok > best {
					best = ok
				}
			}
		}
		if best < 396 {
			t.Errorf("delay %.1f symbols: only %d of the last 400 outputs are a sent symbol at >0.7 of its amplitude", delta, best)
		}
	}
}

// A symbol clock that is 0.2 % fast drifts a symbol every 500: the loop has to follow it.
func TestTimingRecoveryFollowsAClockOffset(t *testing.T) {
	const sps = 4
	syms := randomSymbols(3000, 11)
	tr := NewTimingRecovery(1000, 1000*sps, 20, 0.707)
	out := recoverTiming(t, &tr, bpskStream(syms, sps, 0.2, 0.002))
	if len(out) < 400 {
		t.Fatalf("%d symbols out of 3000 in", len(out))
	}
	tail := out[len(out)-420 : len(out)-20] // the last symbols come after the end of the signal
	big := 0
	for _, v := range tail {
		if math.Abs(float64(real(v))) > 0.7 {
			big++
		}
	}
	if big < 396 {
		t.Errorf("only %d of the last 400 outputs are at >0.7 of the pulse peak with a clock 0.2%% off", big)
	}
}

// No signal and NaN are not timing information.
func TestTimingRecoverySurvivesZeroAndNaN(t *testing.T) {
	tr := NewTimingRecovery(1000, 4000, 10, 0.707)
	out := recoverTiming(t, &tr, make([]complex64, 400))
	if len(out) == 0 {
		t.Fatal("no symbols out of 100 symbol periods of silence")
	}
	for _, v := range out {
		if v != 0 {
			t.Fatalf("a silent input gave %v", v)
		}
	}
	tr.Reset()
	syms := randomSymbols(300, 3)
	x := bpskStream(syms, 4, 0.2, 0)
	x[200] = complex(float32(math.NaN()), 0)
	out = recoverTiming(t, &tr, x)
	if len(out) < 100 {
		t.Fatalf("%d symbols out of 300 in", len(out))
	}
	for _, v := range out[len(out)-100:] {
		if math.IsNaN(float64(real(v))) {
			t.Fatal("outputs stay NaN after one NaN sample")
		}
	}
}

// The S-curve of the detector: with the strobes a fraction tau of a symbol after the pulse peaks (late, tau > 0) the mean error is positive, early it is
// negative, zero on the peak, and it grows with |tau| over the first third of a symbol.
func TestGardnerErrorIsAnSCurveAroundThePeak(t *testing.T) {
	const sps = 4
	syms := randomSymbols(1200, 5)
	mean := func(delta float64) float64 {
		x := bpskStream(syms, sps, delta, 0) // peaks at k+delta; strobes at k, so tau = -delta
		var sum float64
		n := 0
		for k := 50; k < len(syms)-50; k++ {
			sum += float64(gardnerError(x[sps*(k-1)], x[sps*k-sps/2], x[sps*k]))
			n++
		}
		return sum / float64(n)
	}
	prev := math.Inf(-1)
	for _, tau := range []float64{-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3} {
		e := mean(-tau)
		switch {
		case tau == 0 && math.Abs(e) > 0.02:
			t.Errorf("tau 0: mean error %.4f, want 0", e)
		case tau < 0 && e >= 0, tau > 0 && e <= 0:
			t.Errorf("tau %+.1f: mean error %+.4f has the wrong sign (late is positive)", tau, e)
		}
		if e <= prev {
			t.Errorf("tau %+.1f: mean error %.4f is not above %.4f at the smaller tau", tau, e, prev)
		}
		prev = e
	}
}
