// Package i2sloop is the signal and the measurements of an I2S loopback test: the
// converter board's output patched into its input (or a DAC into an ADC), the port
// sending a known signal and receiving it back, and a host-testable analysis of what came
// back. The firmware that runs it on an RP2040 is drivers/i2sloop; this package has no
// hardware in it.
//
// The signal is L = 1 kHz and R = 2 kHz sines at -6 dBFS, and once a second one marker
// sample (L only, +0.9 of full scale) that replaces the left sine's sample: the tones
// measure level, noise and distortion, the marker measures latency. Both are exact
// integer tables: at 48 kHz the 1 kHz sine has 48 samples per period and the 2 kHz sine
// is every second one of the same table, so the signal repeats every 48 frames, the
// marker period (48000 frames) is a whole number of them, and a block of 64 frames
// fits the marker period a whole number of times.
package i2sloop

// The test's constants. SampleRate is the nominal rate the port is asked for. The signal is made of whole samples, so its frequencies are
// fixed fractions of the rate the port really runs at (Tones): the RP2040's integer divider gives 48,046.875 Hz for the 48,000 asked, 0.098 %
// more, so the tones are 1,000.98 Hz and 2,001.95 Hz, and the marker comes every 0.999 s. The analysis counts samples, not seconds, and
// takes the real rate for the one figure in seconds (Report.LatencyUS).
const (
	SampleRate  = 48000
	BlockFrames = 64
	// CaptureFrames is the length of a capture: 72 blocks, a little under 96 ms.
	CaptureFrames = 4608
	// MarkerPeriod is the frames between markers: one second at the nominal rate, 0.999 s at the 48,046.875 Hz the port runs at.
	MarkerPeriod = SampleRate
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

// Stimulus makes the signal block by block. The zero value starts at a marker.
type Stimulus struct {
	n uint32 // the frame in the marker period
}

// AtMarker reports whether the next frame Fill makes is the marker.
func (s *Stimulus) AtMarker() bool { return s.n == 0 }

// Fill writes the next len(tx)/2 frames, interleaved left then right, as slot words (a 24-bit
// sample in the top 24 bits, as i2s.Pack makes them). It allocates nothing: it is
// for the audio core.
func (s *Stimulus) Fill(tx []uint32) {
	for i := 0; i+1 < len(tx); i += 2 {
		l, r := sine1k[s.n%period], sine1k[s.n*2%period]
		if s.n == 0 {
			l = markerLevel
		}
		tx[i], tx[i+1] = uint32(l)<<8, uint32(r)<<8
		if s.n++; s.n == MarkerPeriod {
			s.n = 0
		}
	}
}
