//go:build !gen24k

package noise

// genShift is log2 of the link rate over the generator rate: 0 runs the noise
// generators at the 48 kHz link rate. Build with -tags gen24k for 24 kHz.
const genShift = 0
