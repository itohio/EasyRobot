package internal

import "github.com/chewxy/math32"

// wrapPi maps an angle to [-π, π), however many turns it is off. NaN and ±Inf stay NaN.
func wrapPi(x float32) float32 {
	if x >= -math32.Pi && x < math32.Pi {
		return x
	}
	return x - 2*math32.Pi*math32.Floor((x+math32.Pi)/(2*math32.Pi))
}

// wrapTwoPi maps an angle to [0, 2π), however many turns it is off.
func wrapTwoPi(x float32) float32 {
	if x >= 0 && x < 2*math32.Pi {
		return x
	}
	return x - 2*math32.Pi*math32.Floor(x/(2*math32.Pi))
}
