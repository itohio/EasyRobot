package dsp

import (
	"math"
	"testing"

	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// foreignVector is a vecTypes.Vector that is not a vec.Vector: its View returns itself, so
// `View().(vec.Vector)` fails on it. Every other method forwards to the slice vector it holds.
type foreignVector struct{ vecTypes.Vector }

func (f foreignVector) View() vecTypes.Vector { return f }

func newForeign(data []float32) foreignVector { return foreignVector{vec.Vector(data)} }

func testSignal() []float32 {
	s := make([]float32, 64)
	for i := range s {
		s[i] = float32(math.Sin(2*math.Pi*5*float64(i)/64)) + 0.25*float32(i%3) - 0.1
	}
	return s
}

func copyOf(s []float32) []float32 { return append([]float32(nil), s...) }

// noPanic runs f and reports a panic as a test failure, so each site is reported on its own.
func noPanic(t *testing.T, f func()) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("panicked: %v", r)
		}
	}()
	f()
}

// Each function that takes a vecTypes.Vector gives the same answer for a Vector of another
// implementation as for a vec.Vector holding the same samples.
func TestMeasure1DForeignVector(t *testing.T) {
	s := testSignal()
	want := Measure1D(vec.Vector(copyOf(s)))
	noPanic(t, func() {
		if got := Measure1D(newForeign(copyOf(s))); got != want {
			t.Errorf("Measure1D: foreign %+v, vec.Vector %+v", got, want)
		}
	})
}

func TestGoertzelForeignVector(t *testing.T) {
	s := testSignal()
	want := Goertzel(vec.Vector(copyOf(s)), 5, 64)
	noPanic(t, func() {
		if got := Goertzel(newForeign(copyOf(s)), 5, 64); got != want {
			t.Errorf("Goertzel: foreign %+v, vec.Vector %+v", got, want)
		}
	})
}

func TestCalculateRMSStatisticsForeignVector(t *testing.T) {
	s := testSignal()
	want := CalculateRMSStatistics(vec.Vector(copyOf(s)))
	noPanic(t, func() {
		if got := CalculateRMSStatistics(newForeign(copyOf(s))); got != want {
			t.Errorf("CalculateRMSStatistics: foreign %+v, vec.Vector %+v", got, want)
		}
	})
}

func TestApplyWindowVectorForeignVector(t *testing.T) {
	s := testSignal()
	for _, p := range []WindowParams{{Type: Hann}, {Type: Hamming}, {Type: Gaussian, Param: 0.4}} {
		want := vec.Vector(copyOf(s))
		ApplyWindowVector(want, p)
		gotData := copyOf(s)
		noPanic(t, func() { ApplyWindowVector(newForeign(gotData), p) })
		for i := range want {
			if gotData[i] != want[i] {
				t.Errorf("window %d: sample %d is %v through a foreign vector, %v through a vec.Vector", p.Type, i, gotData[i], want[i])
				break
			}
		}
	}
}

// An empty foreign vector is an empty signal, as an empty vec.Vector is.
func TestForeignVectorEmpty(t *testing.T) {
	noPanic(t, func() {
		if got := Measure1D(newForeign(nil)); got != (MeasurementResult{}) {
			t.Errorf("Measure1D of an empty foreign vector: %+v", got)
		}
	})
	noPanic(t, func() { ApplyWindowVector(newForeign(nil), WindowParams{Type: Hann}) })
}

func BenchmarkVectorPaths(b *testing.B) {
	s := vec.Vector(testSignal())
	b.Run("Measure1D", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			Measure1D(s)
		}
	})
	b.Run("Goertzel", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			Goertzel(s, 5, 64)
		}
	})
	b.Run("CalculateRMSStatistics", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			CalculateRMSStatistics(s)
		}
	})
	b.Run("ApplyWindowVector", func(b *testing.B) {
		b.ReportAllocs()
		p := WindowParams{Type: Hann}
		for i := 0; i < b.N; i++ {
			ApplyWindowVector(s, p)
		}
	})
}
