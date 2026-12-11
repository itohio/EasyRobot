// Package i2sloop is the signal and the measurements of an I2S loopback test: the
// converter board's output patched into its input (or a DAC into an ADC), the port
// sending a known signal and receiving it back, and a host-testable analysis of what came
// back. The firmware that runs it on an RP2040 is drivers/i2sloop; this package has no
// hardware in it.
//
// The signal is a sine on each channel at -6 dBFS (L 48 samples a period, R 24: 1 kHz and 2 kHz at 48 kHz), and, only while a latency
// measurement is being made, one marker sample (L only, +0.9 of full scale) that replaces the left sine's sample: the tones measure level,
// noise and distortion, the marker measures latency. The marker is a step of fourteen times the tone's steepest slope, a click, so the
// listening tone carries none: Stimulus.Mark asks for one. Both are exact integer tables, so the signal repeats every 48 frames, and the
// frame counter (it wraps at MarkerPeriod, 48000 frames) is a whole number of them, and a block of 64 frames fits it a whole number of times.
// The frequencies are fixed fractions of the frame rate the port really runs at (Tones), not 1 kHz and 2 kHz: at the 48,046.875 Hz of the
// owner's clock (sysclock.MHz196_8), 1,000.98 Hz and 2,001.95 Hz.
package i2sloop

// The test's constants. The analysis counts samples, not seconds, and takes the frame rate the port really runs at (its SampleRate()) for
// the one figure in seconds (Report.LatencyUS).
const (
	BlockFrames = 64
	// CaptureFrames is the length of a capture: 72 blocks, a little under 96 ms.
	CaptureFrames = 4608
	// MarkerPeriod is the frames the signal's counter runs before it wraps: 48,000, a whole number of the 48-frame signal periods (the wrap
	// is no step); it was the frames between markers, back when every second carried one.
	MarkerPeriod = 48000
	// FullScale is 2^23: a 24-bit sample's magnitude at full scale.
	FullScale = 1 << 23

	markerLevel = FullScale * 9 / 10
	period      = 48 // frames in a period of the 1 kHz sine
)

// sine1k is one period of the 1 kHz sine at -6 dBFS peak: round(10^(-6/20) * 2^23 * sin(2 pi i / 48)).
var sine1k = [period]int32{
	0, 548766, 1088143, 1608902, 2102132, 2559393,
	2972863, 3335466, 3640999, 3884233, 4061006, 4168295,
	4204263, 4168295, 4061006, 3884233, 3640999, 3335466,
	2972863, 2559393, 2102132, 1608902, 1088143, 548766,
	0, -548766, -1088143, -1608902, -2102132, -2559393,
	-2972863, -3335466, -3640999, -3884233, -4061006, -4168295,
	-4204263, -4168295, -4061006, -3884233, -3640999, -3335466,
	-2972863, -2559393, -2102132, -1608902, -1088143, -548766,
}

// Tones are the frequencies of the left and right sines at the frame rate fs the port runs at: 1 kHz and 2 kHz at 48,000 Hz, scaled by the
// same fraction at any other rate (the table holds 48 samples per left period and 24 per right period).
func Tones(fs float64) (left, right float64) { return fs / period, fs / (period / 2) }

// Stimulus makes the signal block by block. The zero value starts at the start of a period and makes no marker.
type Stimulus struct {
	// Mark asks for a marker: the next frame Fill makes at the start of a 48-frame period (AtMarker) is the marker, and Fill clears Mark.
	Mark bool
	n    uint32 // the frame in the counter's period
}

// AtMarker reports whether the next frame Fill makes starts a 48-frame period of the tones (phase 0), where a marker can go without
// moving the tones.
func (s *Stimulus) AtMarker() bool { return s.n%period == 0 }

// Fill writes the next len(tx)/2 frames, interleaved left then right, as slot words (a 24-bit
// sample in the top 24 bits, as i2s.Pack makes them). It allocates nothing: it is
// for the audio core.
func (s *Stimulus) Fill(tx []uint32) {
	for i := 0; i+1 < len(tx); i += 2 {
		l, r := sine1k[s.n%period], sine1k[s.n*2%period]
		if s.Mark && s.n%period == 0 {
			l, s.Mark = markerLevel, false
		}
		tx[i], tx[i+1] = uint32(l)<<8, uint32(r)<<8
		if s.n++; s.n == MarkerPeriod {
			s.n = 0
		}
	}
}
