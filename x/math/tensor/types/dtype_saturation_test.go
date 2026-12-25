package types

import (
	"math"
	"testing"
)

// 2^31 and 2^63 are where a float stops being below the integer range: float32(MaxInt32) is 2^31 and float32/float64(MaxInt64) is 2^63, so
// a comparison against the converted bound lets the bound itself through, and the conversion of an out-of-range float is the CPU's
// (amd64 returns the minimum). The value must saturate to the maximum on every architecture.
func TestCloneTensorDataToSaturatesAtTheIntegerBounds(t *testing.T) {
	p31, p63 := float64(1<<31), float64(1<<63)
	if got := CloneTensorDataTo(INT32, []float32{float32(p31), float32(-p31), float32(p63)}).([]int32); got[0] != math.MaxInt32 || got[1] != math.MinInt32 || got[2] != math.MaxInt32 {
		t.Errorf("float32 -> int32 at 2^31, -2^31, 2^63 = %v", got)
	}
	if got := CloneTensorDataTo(INT64, []float32{float32(p63), float32(-p63)}).([]int64); got[0] != math.MaxInt64 || got[1] != math.MinInt64 {
		t.Errorf("float32 -> int64 at 2^63, -2^63 = %v", got)
	}
	if got := CloneTensorDataTo(INT64, []float64{p63, -p63}).([]int64); got[0] != math.MaxInt64 || got[1] != math.MinInt64 {
		t.Errorf("float64 -> int64 at 2^63, -2^63 = %v", got)
	}
	if got := CloneTensorDataTo(INT, []float64{p63, -p63}).([]int); got[0] != math.MaxInt || got[1] != math.MinInt {
		t.Errorf("float64 -> int at 2^63, -2^63 = %v", got)
	}
}
