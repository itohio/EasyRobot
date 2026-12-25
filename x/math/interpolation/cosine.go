package interpolation

import "math"

// Cosine1D interpolates between a (at t = 0) and b (at t = 1) with a cosine ease: b is weighted by (1 - cos(πt))/2. t
// is not clamped.
func Cosine1D(a, b, t float32) float32 {
	mu2 := (1 - float32(math.Cos(float64(t)*math.Pi))) / 2
	return (a*(1-mu2) + b*mu2)
}
