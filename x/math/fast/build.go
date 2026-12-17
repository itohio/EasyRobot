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
