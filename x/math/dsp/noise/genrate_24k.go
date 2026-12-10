//go:build gen24k

package noise

// genShift is log2 of the link rate over the generator rate: 1 runs the noise
// generators at 24 kHz, every other link frame (the pedal interpolates the
// result up to the link rate).
const genShift = 1
