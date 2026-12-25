package dsp

import (
	"fmt"
	"math"
	"testing"

	"github.com/itohio/EasyRobot/x/math/vec"
)

func cosSum(a []float64, n, N int) float64 {
	s := 0.0
	for k, c := range a {
		s += math.Pow(-1, float64(k)) * c * math.Cos(2*math.Pi*float64(k)*float64(n)/float64(N-1))
	}
	return s
}

func sinc(x float64) float64 {
	if x == 0 {
		return 1
	}
	return math.Sin(math.Pi*x) / (math.Pi * x)
}

// winRef is the symmetric window of length N at sample n in float64, from the textbook definitions: Harris, "On the use of
// windows for harmonic analysis with the DFT", Proc. IEEE 66(1), 1978 (cosine-sum windows, Gaussian);
// the Tukey taper as scipy.signal.windows.tukey defines it; Bartlett-Hann and Lanczos as the Wikipedia
// "Window function" article gives them.
func winRef(t WindowType, p float64, n, N int) float64 {
	x := float64(n)
	M := float64(N - 1)
	switch t {
	case Rectangular:
		return 1
	case Sine:
		return math.Sin(math.Pi * x / M)
	case Lanczos:
		return sinc(2*x/M - 1)
	case Triangular:
		return 1 - math.Abs(2*x/M-1)
	case Hann:
		return cosSum([]float64{0.5, 0.5}, n, N)
	case BartlettHann:
		return 0.62 - 0.48*math.Abs(x/M-0.5) - 0.38*math.Cos(2*math.Pi*x/M)
	case Hamming:
		return cosSum([]float64{0.54, 0.46}, n, N)
	case Blackman:
		return cosSum([]float64{0.42, 0.5, 0.08}, n, N)
	case BlackmanHarris:
		return cosSum([]float64{0.35875, 0.48829, 0.14128, 0.01168}, n, N)
	case Nuttall:
		return cosSum([]float64{0.355768, 0.487396, 0.144232, 0.012604}, n, N)
	case BlackmanNuttall:
		return cosSum([]float64{0.3635819, 0.4891775, 0.1365995, 0.0106411}, n, N)
	case FlatTop:
		return cosSum([]float64{0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368}, n, N)
	case Gaussian:
		if p <= 0 {
			p = 0.5
		}
		return math.Exp(-0.5 * math.Pow((x-M/2)/(p*M/2), 2))
	case Tukey:
		if p <= 0 {
			return 1
		}
		if p >= 1 {
			return cosSum([]float64{0.5, 0.5}, n, N)
		}
		// scipy.signal.windows.tukey: width = floor(alpha*(M-1)/2)
		w := math.Floor(p * M / 2)
		m := x
		if m > M/2 {
			m = M - x
		}
		if m <= w {
			return 0.5 * (1 + math.Cos(math.Pi*(2*m/(p*M)-1)))
		}
		return 1
	}
	return math.NaN()
}

var windowCases = []struct {
	name   string
	typ    WindowType
	params []float32
}{
	{"Rectangular", Rectangular, []float32{0}},
	{"Sine", Sine, []float32{0}},
	{"Lanczos", Lanczos, []float32{0}},
	{"Triangular", Triangular, []float32{0}},
	{"Hann", Hann, []float32{0}},
	{"BartlettHann", BartlettHann, []float32{0}},
	{"Hamming", Hamming, []float32{0}},
	{"Blackman", Blackman, []float32{0}},
	{"BlackmanHarris", BlackmanHarris, []float32{0}},
	{"Nuttall", Nuttall, []float32{0}},
	{"BlackmanNuttall", BlackmanNuttall, []float32{0}},
	{"FlatTop", FlatTop, []float32{0}},
	{"Gaussian", Gaussian, []float32{0, 0.3, 0.5, 1}},
	{"Tukey", Tukey, []float32{0, 0.25, 0.5, 0.9, 1}},
}

// TestWindows_MatchTextbook compares every window with its textbook formula in float64.
func TestWindows_MatchTextbook(t *testing.T) {
	defer deadline(t)()
	for _, c := range windowCases {
		for _, p := range c.params {
			for _, n := range []int{2, 3, 4, 5, 8, 9, 64, 101} {
				t.Run(fmt.Sprintf("%s/p=%v/N=%d", c.name, p, n), func(t *testing.T) {
					w := CreateWindowVector(n, WindowParams{Type: c.typ, Param: p}, nil).(vec.Vector)
					for i := 0; i < n; i++ {
						want := winRef(c.typ, float64(p), i, n)
						if d := math.Abs(float64(w[i]) - want); d > 1e-5 {
							t.Fatalf("w[%d] = %v, want %v (diff %g)", i, w[i], want, d)
						}
					}
				})
			}
		}
	}
}

// TestWindows_SingleSample: a window of one sample is 1 for every type, as in numpy and scipy (the formulas
// divide by N-1 and are 0/0 there), and applying it leaves the sample unchanged.
func TestWindows_SingleSample(t *testing.T) {
	defer deadline(t)()
	for _, c := range windowCases {
		for _, p := range c.params {
			t.Run(fmt.Sprintf("%s/p=%v", c.name, p), func(t *testing.T) {
				params := WindowParams{Type: c.typ, Param: p}
				w := CreateWindowVector(1, params, nil).(vec.Vector)
				if got := w[0]; got != 1 {
					t.Fatalf("CreateWindowVector(1) = %v, want [1]", got)
				}
				data := []float32{3}
				ApplyWindowVector(vec.Vector(data), params)
				if data[0] != 3 {
					t.Fatalf("ApplyWindowVector on [3] = %v, want [3]", data)
				}
			})
		}
	}
}
