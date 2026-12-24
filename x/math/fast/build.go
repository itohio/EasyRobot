package fast

import "math"

// sinTable returns n entries of sin(2 pi i / n), each computed in float64 and rounded once to float32.
func sinTable(n Size) []float32 {
	t := make([]float32, n)
	for i := range t {
		t[i] = float32(math.Sin(2 * math.Pi * float64(i) / float64(n)))
	}
	return t
}

// expTable returns n+1 entries of 2^(j/n), each computed in float64 and rounded once to float32.
func expTable(n Size) []float32 {
	t := make([]float32, n+1)
	for j := range t {
		t[j] = float32(math.Exp2(float64(j) / float64(n)))
	}
	return t
}

// logTable returns n+1 entries of ln(1+j/n), each computed in float64 and rounded once to float32.
func logTable(n Size) []float32 {
	t := make([]float32, n+1)
	for j := range t {
		t[j] = float32(math.Log1p(float64(j) / float64(n)))
	}
	return t
}
