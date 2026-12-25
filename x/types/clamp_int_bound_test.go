package types

import (
	"math"
	"testing"
)

// MaxInt+1 is 2^63 (2^31 where int is 32 bits), a power of two every float holds exactly; U(MaxInt) rounds up to it for a float, so a test of
// `v > U(MaxInt)` lets it through to int(v), which is the CPU's (amd64: MinInt). It and everything above must give MaxInt, -(MaxInt+1) MinInt.
func TestClampToIntSaturatesAtTheBound(t *testing.T) {
	bound := float64(math.MaxInt) + 1 // exact: a power of two
	if got := ClampToIntValue(bound); got != math.MaxInt {
		t.Errorf("ClampToIntValue(float64 %v) = %d, want MaxInt", bound, got)
	}
	if got := ClampToIntValue(float32(bound)); got != math.MaxInt {
		t.Errorf("ClampToIntValue(float32 %v) = %d, want MaxInt", float32(bound), got)
	}
	if got := ClampToIntComplex(complex(float32(bound), 0)); got != math.MaxInt {
		t.Errorf("ClampToIntComplex(%v) = %d, want MaxInt", float32(bound), got)
	}
	if got := ClampToIntValue(-bound); got != math.MinInt {
		t.Errorf("ClampToIntValue(float64 -%v) = %d, want MinInt", bound, got)
	}
	if got := ClampToIntComplex(complex(-float32(bound), 0)); got != math.MinInt {
		t.Errorf("ClampToIntComplex(-%v) = %d, want MinInt", float32(bound), got)
	}
}
