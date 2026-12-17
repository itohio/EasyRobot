package fast

import "math"

// toQ15 rounds v in [-1, 1] to Q15, symmetric: +-1 is +-32767.
func toQ15(v float64) Q15 { return Q15(max(-32767, min(32767, math.Round(v*32768)))) }

// sinTableQ15 returns n entries of sin(2 pi i / n) in Q15, each computed in float64 and rounded once.
func sinTableQ15(n Size) []int16 {
	t := make([]int16, n)
	for i := range t {
		t[i] = int16(toQ15(math.Sin(2 * math.Pi * float64(i) / float64(n))))
	}
	return t
}

// expTableQ30 returns n+1 entries of 2^(j/n) * 2^30, each computed in float64 and rounded once.
func expTableQ30(n Size) []uint32 {
	t := make([]uint32, n+1)
	for j := range t {
		t[j] = uint32(math.Round(math.Exp2(float64(j)/float64(n)) * (1 << 30)))
	}
	return t
}

// logTableQ16 returns n+1 entries of ln(1+j/n) * 2^16, each computed in float64 and rounded once.
func logTableQ16(n Size) []uint16 {
	t := make([]uint16, n+1)
	for j := range t {
		t[j] = uint16(math.Round(math.Log1p(float64(j)/float64(n)) * (1 << 16)))
	}
	return t
}
