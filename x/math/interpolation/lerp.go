package interpolation

// Lerp returns the linear interpolation between a and b. t = 0..1
func Lerp(a, b, t float32) float32 {
	return a + (b-a)*t
}

// LerpD returns the linear interpolation from a over the interval d. t = 0..1
func LerpD(a, d, t float32) float32 {
	return a + d*t
}
