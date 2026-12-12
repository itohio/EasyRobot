package ease

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/chewxy/math32"
)

var curves = []struct {
	name string
	f    Curve
	// zero end slope at t=0 and at t=1, as the name says
	flat0, flat1 bool
}{
	{"Linear", Linear, false, false},
	{"InQuad", InQuad, true, false},
	{"OutQuad", OutQuad, false, true},
	{"InOutQuad", InOutQuad, true, true},
	{"InCubic", InCubic, true, false},
	{"OutCubic", OutCubic, false, true},
	{"InOutCubic", InOutCubic, true, true},
	{"SmoothStep", SmoothStep, true, true},
	{"MinimumJerk", MinimumJerk, true, true},
	{"Cosine", Cosine, true, true},
}

func TestEndpoints(t *testing.T) {
	for _, c := range curves {
		if v := c.f(0); math32.Abs(v) > 1e-6 {
			t.Errorf("%s(0) = %g, want 0", c.name, v)
		}
		if v := c.f(1); math32.Abs(v-1) > 1e-6 {
			t.Errorf("%s(1) = %g, want 1", c.name, v)
		}
	}
}

func TestMonotoneAndInRange(t *testing.T) {
	const n = 10000
	for _, c := range curves {
		prev := c.f(0)
		for i := 1; i <= n; i++ {
			v := c.f(float32(i) / n)
			if v < prev-1e-6 {
				t.Fatalf("%s not monotone at t=%g: %g after %g", c.name, float32(i)/n, v, prev)
			}
			if v < -1e-6 || v > 1+1e-6 {
				t.Fatalf("%s(%g) = %g outside [0,1]", c.name, float32(i)/n, v)
			}
			prev = v
		}
	}
}

// The end slope is measured over a step of 1e-3: a flat end has slope about 1e-3 or less there, a sloped one is not near 0.
func TestEndSlopes(t *testing.T) {
	const h = 1e-3
	for _, c := range curves {
		s0 := (float64(c.f(h)) - float64(c.f(0))) / h
		s1 := (float64(c.f(1)) - float64(c.f(1-h))) / h
		if c.flat0 != (s0 < 0.01) {
			t.Errorf("%s: slope at 0 is %g, flat expected %v", c.name, s0, c.flat0)
		}
		if c.flat1 != (s1 < 0.01) {
			t.Errorf("%s: slope at 1 is %g, flat expected %v", c.name, s1, c.flat1)
		}
	}
}

// InOut curves are point-symmetric about (0.5, 0.5); In and Out are mirror images.
func TestSymmetry(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for range 1000 {
		x := r.Float32()
		for _, c := range []struct {
			n string
			f Curve
		}{{"InOutQuad", InOutQuad}, {"InOutCubic", InOutCubic}, {"SmoothStep", SmoothStep}, {"MinimumJerk", MinimumJerk}, {"Cosine", Cosine}} {
			if d := c.f(x) + c.f(1-x) - 1; math32.Abs(d) > 1e-5 {
				t.Fatalf("%s(%g)+%s(%g) = %g, want 1", c.n, x, c.n, 1-x, d+1)
			}
		}
		if d := OutQuad(x) - (1 - InQuad(1-x)); math32.Abs(d) > 1e-5 {
			t.Fatalf("OutQuad(%g) is not the mirror of InQuad: %g", x, d)
		}
		if d := OutCubic(x) - (1 - InCubic(1-x)); math32.Abs(d) > 1e-5 {
			t.Fatalf("OutCubic(%g) is not the mirror of InCubic: %g", x, d)
		}
	}
}

func TestKnownValues(t *testing.T) {
	for _, c := range []struct {
		name string
		f    Curve
		in   float32
		want float64
	}{
		{"InQuad", InQuad, 0.5, 0.25},
		{"OutQuad", OutQuad, 0.5, 0.75},
		{"InCubic", InCubic, 0.5, 0.125},
		{"OutCubic", OutCubic, 0.5, 0.875},
		{"SmoothStep", SmoothStep, 0.25, 3*0.0625 - 2*0.015625},
		{"MinimumJerk", MinimumJerk, 0.25, 10*0.015625 - 15*0.00390625 + 6*0.0009765625},
		{"Cosine", Cosine, 0.25, (1 - math.Cos(math.Pi/4)) / 2},
	} {
		if v := float64(c.f(c.in)); math.Abs(v-c.want) > 1e-6 {
			t.Errorf("%s(%g) = %g, want %g", c.name, c.in, v, c.want)
		}
	}
}

// Outside [0,1] MinimumJerk holds the end values (the gait code passes t slightly past the ends).
func TestMinimumJerkClamps(t *testing.T) {
	for _, c := range []struct{ in, want float32 }{{-0.001, 0}, {-100, 0}, {1.001, 1}, {100, 1}} {
		if v := MinimumJerk(c.in); v != c.want {
			t.Errorf("MinimumJerk(%g) = %g, want %g", c.in, v, c.want)
		}
	}
}

func TestMix(t *testing.T) {
	if v := Mix(10, 20, 0, InQuad); v != 10 {
		t.Errorf("Mix at 0 = %g, want 10", v)
	}
	if v := Mix(10, 20, 1, InQuad); v != 20 {
		t.Errorf("Mix at 1 = %g, want 20", v)
	}
	if v := Mix(10, 20, 0.5, InQuad); v != 12.5 {
		t.Errorf("Mix(10,20,0.5,InQuad) = %g, want 12.5", v)
	}
	if v := Mix(20, 10, 0.5, OutQuad); v != 12.5 { // descending: 20 + (10-20)*0.75
		t.Errorf("Mix(20,10,0.5,OutQuad) = %g, want 12.5", v)
	}
}

func TestNoAllocation(t *testing.T) {
	var sink float32
	if n := testing.AllocsPerRun(100, func() {
		for _, c := range curves {
			sink += Mix(1, 2, 0.3, c.f)
		}
	}); n != 0 {
		t.Errorf("allocs = %g, want 0", n)
	}
	_ = sink
}
