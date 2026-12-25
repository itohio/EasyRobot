package dsp

import (
	"fmt"
	"math"
	"testing"
)

// driftChunks generates total samples in chunks of an awkward size, so that state carried between calls is
// exercised, and calls check(index, value) for each.
func driftChunks(total, chunk int, gen func(dst []float32) int, check func(i int, v float32)) {
	buf := make([]float32, chunk)
	for off := 0; off < total; off += chunk {
		n := gen(buf)
		for i := 0; i < n && off+i < total; i++ {
			check(off+i, buf[i])
		}
	}
}

// TestSineCosine_NoDrift: A*sin(2*pi*f*n/fs + phase) at every sample of a 10 s run at 48 kHz, in calls of 4799
// samples; float32 time and phase accumulation made the error 1e-3 after one second and a full cycle after a minute.
func TestSineCosine_NoDrift(t *testing.T) {
	defer deadline(t)()
	const fs, f, amp, ph = 48000.0, 1000.0, 0.8, 0.3
	total := 10 * fs
	for _, c := range []struct {
		name string
		ref  func(float64) float64
		gen  func() func([]float32) int
	}{
		{"sine", math.Sin, func() func([]float32) int { g := NewSineGenerator(fs, f, amp, ph); return g.Generate }},
		{"cosine", math.Cos, func() func([]float32) int { g := NewCosineGenerator(fs, f, amp, ph); return g.Generate }},
	} {
		t.Run(c.name, func(t *testing.T) {
			worst := 0.0
			driftChunks(int(total), 4799, c.gen(), func(i int, v float32) {
				want := amp * c.ref(2*math.Pi*math.Mod(f*float64(i)/fs, 1)+ph)
				worst = math.Max(worst, math.Abs(float64(v)-want))
			})
			if worst > 1e-5 {
				t.Fatalf("max error over 10 s = %g, want < 1e-5", worst)
			}
		})
	}
}

// TestSquareTriangle_NoDrift: the square wave is A for the first half of each period and -A for the second, the
// triangle goes from -A up to A at mid-period and back; checked at every sample of a 10 s run with integer
// arithmetic for the phase, so the edges are exact.
func TestSquareTriangle_NoDrift(t *testing.T) {
	defer deadline(t)()
	for _, c := range []struct{ fs, f int }{{48000, 1000}, {1000, 50}, {44100, 441}, {8000, 37}} {
		t.Run(fmt.Sprintf("fs=%d/f=%d", c.fs, c.f), func(t *testing.T) {
			total := 10 * c.fs
			sq := NewSquareGenerator(float32(c.fs), float32(c.f), 2)
			bad := 0
			driftChunks(total, 4799, sq.Generate, func(i int, v float32) {
				var want float32 = -2
				if 2*((i*c.f)%c.fs) < c.fs { // phase < 1/2
					want = 2
				}
				if v != want {
					bad++
				}
			})
			if bad != 0 {
				t.Errorf("square: %d of %d samples have the wrong sign", bad, total)
			}

			tr := NewTriangleGenerator(float32(c.fs), float32(c.f), 2)
			worst := 0.0
			driftChunks(total, 4799, tr.Generate, func(i int, v float32) {
				p := float64((i*c.f)%c.fs) / float64(c.fs)
				want := 2 * (-1 + 4*math.Min(p, 1-p)) // -A at phase 0, +A at 1/2
				worst = math.Max(worst, math.Abs(float64(v)-want))
			})
			if worst > 1e-4 {
				t.Errorf("triangle: max error over 10 s = %g, want < 1e-4", worst)
			}
		})
	}
}

// TestRamp_NoDrift: sample n of a ramp is start + n*increment; adding the increment to a float32 sample by sample
// was 5.6 off after 100000 samples of 0.1.
func TestRamp_NoDrift(t *testing.T) {
	defer deadline(t)()
	const start, inc = 2.0, 0.1
	g := NewRampGenerator(start, inc)
	worst := 0.0
	driftChunks(100000, 4799, g.Generate, func(i int, v float32) {
		want := float64(float32(start)) + float64(i)*float64(float32(inc))
		worst = math.Max(worst, math.Abs(float64(v)-want)/math.Max(1, math.Abs(want)))
	})
	if worst > 2e-7 {
		t.Fatalf("max relative error = %g, want <= 2e-7 (about one float32 step)", worst)
	}
	g.Reset()
	one := make([]float32, 1)
	g.Generate(one)
	if one[0] != start {
		t.Fatalf("first sample after Reset = %v, want %v", one[0], start)
	}
}
