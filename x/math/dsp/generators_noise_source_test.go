package dsp

import (
	"math/rand"
	"testing"

	"github.com/itohio/EasyRobot/x/math/dsp/noise"
)

// xorshift adapts the integer xorshift32 of x/math/dsp/noise (Next, White: no
// Float32) to the NoiseSource the noise generators take.
type xorshift struct{ r noise.Rand }

func (x *xorshift) Float32() float32 { return float32(x.r.Next()>>8) / (1 << 24) }

type noiseCase struct {
	name string
	make func(src NoiseSource) Generator
}

func noiseCases() []noiseCase {
	return []noiseCase{
		{"white", func(s NoiseSource) Generator { g := NewNoiseWhiteGeneratorWithSource(0.5, s); return &g }},
		{"pink", func(s NoiseSource) Generator { g := NewNoisePinkGeneratorWithSource(0.5, s); return &g }},
		{"brown", func(s NoiseSource) Generator { g := NewNoiseBrownGeneratorWithSource(0.5, s); return &g }},
	}
}

func gen(g Generator, reverse bool, n int) []float32 {
	dst := make([]float32, n)
	g.GenerateWithOp(dst, reverse, func(d *float32, v float32) { *d = v })
	return dst
}

func equal(a, b []float32) bool {
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return len(a) == len(b)
}

func TestNoiseGenerators_SameSourceSeedSameOutput(t *testing.T) {
	for _, c := range noiseCases() {
		for _, reverse := range []bool{false, true} {
			a := gen(c.make(rand.New(rand.NewSource(7))), reverse, 512)
			b := gen(c.make(rand.New(rand.NewSource(7))), reverse, 512)
			if !equal(a, b) {
				t.Errorf("%s reverse=%v: the same seed gave different samples", c.name, reverse)
			}
		}
	}
}

func TestNoiseGenerators_DifferentSeedDifferentOutput(t *testing.T) {
	for _, c := range noiseCases() {
		a := gen(c.make(rand.New(rand.NewSource(1))), false, 512)
		b := gen(c.make(rand.New(rand.NewSource(2))), false, 512)
		if equal(a, b) {
			t.Errorf("%s: two seeds gave the same samples", c.name)
		}
	}
}

func TestNoiseGenerators_IntegerXorshiftIsASource(t *testing.T) {
	for _, c := range noiseCases() {
		a := gen(c.make(&xorshift{noise.NewRand(5)}), false, 512)
		b := gen(c.make(&xorshift{noise.NewRand(5)}), false, 512)
		if !equal(a, b) {
			t.Errorf("%s: the same xorshift seed gave different samples", c.name)
		}
	}
}

func TestNoiseGenerators_SourceDrivesTheValues(t *testing.T) {
	// A source that always returns 1.0 turns white noise into +amplitude and
	// one that returns 0 into -amplitude: the generator really draws from it.
	hi := NewNoiseWhiteGeneratorWithSource(0.5, constSource(1))
	lo := NewNoiseWhiteGeneratorWithSource(0.5, constSource(0))
	for i, v := range gen(&hi, false, 8) {
		if v != 0.5 {
			t.Fatalf("hi[%d] = %v, want 0.5", i, v)
		}
	}
	for i, v := range gen(&lo, false, 8) {
		if v != -0.5 {
			t.Fatalf("lo[%d] = %v, want -0.5", i, v)
		}
	}
}

type constSource float32

func (c constSource) Float32() float32 { return float32(c) }

func TestNoiseGenerators_DefaultStillInRange(t *testing.T) {
	w := NewNoiseWhiteGenerator(0.5)
	for i, v := range gen(&w, false, 4096) {
		if v < -0.5 || v > 0.5 {
			t.Fatalf("default white[%d] = %v outside [-0.5, 0.5]", i, v)
		}
	}
	var zero NoiseWhiteGenerator // the zero value must keep working
	if n := zero.Generate(make([]float32, 4)); n != 4 {
		t.Fatalf("zero value Generate = %d", n)
	}
}

func TestNoiseGenerators_NoAllocationPerCallWithASource(t *testing.T) {
	for _, c := range noiseCases() {
		g := c.make(rand.New(rand.NewSource(3)))
		dst := make([]float32, 256)
		if n := testing.AllocsPerRun(20, func() { g.Generate(dst) }); n != 0 {
			t.Errorf("%s: %v allocations per Generate", c.name, n)
		}
	}
}
