package i2sloop

import "math"

// The analysis windows, in frames: the first skipFrames of a capture hold the marker's
// response and the converters' settling, and the marker is looked for in the first markerZone.
const (
	skipFrames = 512
	markerZone = 512
	// minWindow is the shortest stretch of tones (10 periods of 1 kHz) worth a measurement.
	minWindow = 10 * period
	// stepLimit is the phase jump between consecutive blocks (20 degrees) that counts as a lost or repeated block.
	stepLimit = 0.35
)

// Channel is what the loop did to one received channel, against the transmitted channel
// whose tone it carries.
type Channel struct {
	// TXLevel and RXLevel are the tone's peak, dBFS, in the words sent and the words received.
	TXLevel, RXLevel float64
	// Gain is RXLevel - TXLevel, dB.
	Gain float64
	// Shift is the nearest whole number of bits in the gain: 0 for a clean loop, -1 when the
	// received words are half the sent, +1 when double.
	Shift int
	// THDN is everything in the received channel that is not its tone (the other tone, harmonics, noise), against the
	// tone, dB: -90 or lower is a clean converter pair.
	THDN float64
	// DC is the mean of the received samples, in 24-bit counts (full scale is 2^23 = 8,388,608).
	DC int32
	// SignErrors counts the samples where the sent sine is beyond half its peak and the received sample has the other sign: a
	// polarity inversion gives about two thirds of the window, a flipped sign bit a few.
	SignErrors int
	// Glitches counts the sample-to-sample steps above 1.5 times the received tone's steepest slope (plus 2^14 for noise).
	Glitches int
	// Steps counts the phase jumps of more than 20 degrees from one 64-frame block to the next: a block lost or repeated.
	Steps int
}

// Report is one capture's measurements.
type Report struct {
	// Valid is true when the capture was long enough to measure the tones.
	Valid bool
	// Marker is true when the marker was found; LatencyWords is then its position in the received words (2 per frame),
	// else 0 and the sent and received samples are compared at no delay.
	Marker       bool
	LatencyWords int
	// Swap is true when the received left channel carries the sent right tone and the other way round: a crossed cable,
	// or the received stream one word late (LatencyWords is then odd, the marker sent left arriving in a right slot; both
	// look the same to a receiver, a crossed cable differing only in the channels' delays being equal).
	Swap bool
	Ch   [2]Channel
}

// LatencyUS is the marker's delay in microseconds at the frame rate fs the port actually runs at (the port's SampleRate()).
func (r Report) LatencyUS(fs float64) float64 { return float64(r.LatencyWords) / 2 / fs * 1e6 }

// cosSin are the 1 kHz basis at 48 kHz: the 2 kHz basis is every second entry.
var cosSin [period][2]float64

func init() {
	for i := range cosSin {
		cosSin[i][0] = math.Cos(2 * math.Pi * float64(i) / period)
		cosSin[i][1] = math.Sin(2 * math.Pi * float64(i) / period)
	}
}

func sample(words []uint32, ch, frame int) int32 { return int32(words[2*frame+ch]) >> 8 }

// basis is the tone of the given step (1: 1 kHz, 2: 2 kHz) at the frame, measured from the sent signal's own time (frame - delay).
func basis(step, frame, delay int) (c, s float64) {
	i := (step*(frame-delay))%period + period
	return cosSin[i%period][0], cosSin[i%period][1]
}

// tone is the single-bin DFT of the channel's n frames from start at the tone of step (the result of a Goertzel recursion at that
// frequency; whole periods, so the bins are orthogonal), and the mean and mean square of the samples.
func tone(words []uint32, ch, start, n, step, delay int) (re, im, mean, power float64) {
	for m := start; m < start+n; m++ {
		x := float64(sample(words, ch, m))
		c, s := basis(step, m, delay)
		re += x * c
		im += x * s
		mean += x
		power += x * x
	}
	return re / float64(n), im / float64(n), mean / float64(n), power / float64(n)
}

func db(ratio float64) float64 {
	if ratio < 1e-10 {
		return -200
	}
	return 20 * math.Log10(ratio)
}

// Analyze measures one capture: tx and rx hold CaptureFrames frames of the words sent and received (interleaved, left then
// right), from the frame the marker was sent. A shorter capture gives an invalid report.
func Analyze(tx, rx []uint32) (r Report) {
	if len(tx) < 2*CaptureFrames || len(rx) < 2*CaptureFrames {
		return r
	}
	// The marker: the largest received sample in the first markerZone frames, if it stands out of the tones.
	var steady, peak int32
	for m := 4 * markerZone; m < CaptureFrames; m++ {
		for ch := 0; ch < 2; ch++ {
			steady = max(steady, abs32(sample(rx, ch, m)))
		}
	}
	for k := 0; k < 2*markerZone; k++ {
		if v := abs32(int32(rx[k]) >> 8); v > peak {
			peak, r.LatencyWords = v, k
		}
	}
	r.Marker = float64(peak) > 1.2*float64(steady) && peak > 1<<16
	if !r.Marker {
		r.LatencyWords = 0
	}
	n := (CaptureFrames - skipFrames - (r.LatencyWords+2)/2) / period * period
	if n < minWindow {
		return r
	}
	r.Valid = true
	// Which tone each received channel carries.
	var mag [2][2]float64
	for ch := 0; ch < 2; ch++ {
		for step := 1; step <= 2; step++ {
			re, im, _, _ := tone(rx, ch, skipFrames, n, step, 0)
			mag[ch][step-1] = math.Hypot(re, im)
		}
	}
	r.Swap = mag[0][1] > mag[0][0] && mag[1][0] > mag[1][1]
	for ch := 0; ch < 2; ch++ {
		src := ch // the sent channel whose tone this one should carry
		if r.Swap {
			src = 1 - ch
		}
		r.Ch[ch] = r.channel(tx, rx, ch, src, n)
	}
	return r
}

// channel measures received channel ch, which carries the tone of sent channel src, over n frames.
func (r Report) channel(tx, rx []uint32, ch, src, n int) (c Channel) {
	step := src + 1
	delay := (r.LatencyWords + src - ch + 1) / 2 // frames from the sent channel's frame to this one's: an odd word offset puts one channel a frame behind the other
	start := skipFrames + delay                  // the first received frame, the same sent time as tx frame skipFrames
	txRe, txIm, _, _ := tone(tx, src, skipFrames, n, step, 0)
	re, im, mean, power := tone(rx, ch, start, n, step, delay)
	atx, arx := 2*math.Hypot(txRe, txIm), 2*math.Hypot(re, im)
	c.TXLevel, c.RXLevel, c.Gain = db(atx/FullScale), db(arx/FullScale), db(arx/atx)
	c.Shift = -24
	if arx > 0 {
		c.Shift = int(math.Round(math.Log2(arx / atx)))
	}
	c.DC = int32(math.Round(mean))
	c.THDN = db(math.Sqrt(math.Max(power-mean*mean-arx*arx/2, 0) / (arx * arx / 2)))
	if arx == 0 {
		c.THDN = 0
	}
	slope := 1.5*arx*2*math.Pi*float64(step)/period + 1<<14
	for m := start; m < start+n; m++ {
		x := sample(rx, ch, m)
		if t := sample(tx, src, m-delay); abs32(t) > int32(atx/2) && (t < 0) != (x < 0) {
			c.SignErrors++
		}
		if m > start && math.Abs(float64(x-sample(rx, ch, m-1))) > slope {
			c.Glitches++
		}
	}
	c.Steps = steps(rx, ch, start, n, step, delay)
	return c
}

// steps counts the block-to-block phase jumps of the channel's tone: each block of BlockFrames frames inside the window, on the
// capture's block grid, is fitted with a cosine and a sine at the tone's frequency by least squares, and the phase of the fit
// against the sent tone's time does not change from one block to the next unless a block was lost or repeated (a lost block moves it
// by 120 degrees at 1 kHz and 240 at 2 kHz).
func steps(rx []uint32, ch, start, n, step, delay int) (count int) {
	var prev float64
	have := false
	for m0 := (start + BlockFrames - 1) / BlockFrames * BlockFrames; m0+BlockFrames <= start+n; m0 += BlockFrames {
		var scc, sss, scs, sxc, sxs float64
		for m := m0; m < m0+BlockFrames; m++ {
			x := float64(sample(rx, ch, m))
			c, s := basis(step, m, delay)
			scc, sss, scs, sxc, sxs = scc+c*c, sss+s*s, scs+c*s, sxc+x*c, sxs+x*s
		}
		det := scc*sss - scs*scs
		a, b := (sxc*sss-sxs*scs)/det, (sxs*scc-sxc*scs)/det
		phase := math.Atan2(b, a)
		if have {
			d := math.Remainder(phase-prev, 2*math.Pi)
			if math.Abs(d) > stepLimit {
				count++
			}
		}
		prev, have = phase, true
	}
	return count
}

func abs32(v int32) int32 {
	if v < 0 {
		return -v
	}
	return v
}
