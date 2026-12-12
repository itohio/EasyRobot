// Package ease holds the standard easing curves on t in [0,1]: each maps 0 to 0 and 1 to 1 and stays between.
// "In" starts slow (slope 0 at t = 0), "Out" ends slow (slope 0 at t = 1), "InOut" does both.
// It imports only math32, so it builds for TinyGo boards, and no function allocates.
package ease

import "github.com/chewxy/math32"

// Curve is an easing curve: a function of t in [0,1] that is 0 at 0 and 1 at 1.
type Curve func(t float32) float32

// Mix returns a + (b-a)*c(t): a value moved from a to b along curve c.
func Mix(a, b, t float32, c Curve) float32 { return a + (b-a)*c(t) }

// Linear is t: constant speed.
func Linear(t float32) float32 { return t }

// InQuad is t^2: starts slow, slope 0 at t = 0.
func InQuad(t float32) float32 { return t * t }

// OutQuad is t(2-t): ends slow, slope 0 at t = 1.
func OutQuad(t float32) float32 { return t * (2 - t) }

// InOutQuad is InQuad for the first half and OutQuad for the second: slope 0 at both ends.
func InOutQuad(t float32) float32 {
	if t < 0.5 {
		return 2 * t * t
	}
	return -1 + (4-2*t)*t
}

// InCubic is t^3: starts slow, slope 0 at t = 0.
func InCubic(t float32) float32 { return t * t * t }

// OutCubic is 1-(1-t)^3: ends slow, slope 0 at t = 1.
func OutCubic(t float32) float32 { u := 1 - t; return 1 - u*u*u }

// InOutCubic is InCubic for the first half and OutCubic for the second: slope 0 at both ends.
func InOutCubic(t float32) float32 {
	if t < 0.5 {
		return 4 * t * t * t
	}
	u := 2*t - 2
	return 1 + u*u*u/2
}

// SmoothStep is 3t^2 - 2t^3: a cubic ease-in-out (zero slope at both ends).
func SmoothStep(t float32) float32 { return t * t * (3 - 2*t) }

// MinimumJerk is the Flash-Hogan time scaling 10t^3 - 15t^4 + 6t^5: a quintic ease-in-out (zero slope and zero
// acceleration at both ends). t is clamped to [0,1].
func MinimumJerk(t float32) float32 {
	t = math32.Max(0, math32.Min(1, t))
	return t * t * t * (10 + t*(-15+6*t))
}

// Cosine is (1 - cos(pi t))/2: a smooth ease-in-out, slope 0 at both ends.
func Cosine(t float32) float32 { return (1 - math32.Cos(math32.Pi*t)) / 2 }
