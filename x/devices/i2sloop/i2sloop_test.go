package i2sloop

import (
	"math"
	"math/rand"
	"testing"
)

// stimulus returns CaptureFrames frames of what the firmware sends in a latency measurement (the marker is frame 0).
func stimulus() []uint32 {
	s := Stimulus{Mark: true}
	tx := make([]uint32, 2*CaptureFrames)
	for b := 0; b < CaptureFrames/BlockFrames; b++ {
		s.Fill(tx[2*b*BlockFrames : 2*(b+1)*BlockFrames])
	}
	return tx
}

// wire is a loopback made up: what the converters and the cable do to the words.
type wire struct {
	delayWords int                  // the stream arrives this many words late (2 per frame)
	gain       float64              // on every sample
	dc         int32                // 24-bit counts added to every sample
	cross      bool                 // the cable swaps the channels
	noise      float64              // white noise, RMS in 24-bit counts
	edit       func(sample []int32) // the last word on the received 24-bit samples, interleaved
}

func (w wire) run(tx []uint32) []uint32 {
	g := w.gain
	if g == 0 {
		g = 1
	}
	rng := rand.New(rand.NewSource(1))
	sample := make([]int32, len(tx))
	for k := range sample {
		if k < w.delayWords {
			continue
		}
		v := float64(int32(tx[k-w.delayWords])>>8)*g + float64(w.dc) + rng.NormFloat64()*w.noise
		sample[k] = int32(math.Max(-FullScale, math.Min(FullScale-1, math.Round(v))))
	}
	if w.cross {
		for k := 0; k+1 < len(sample); k += 2 {
			sample[k], sample[k+1] = sample[k+1], sample[k]
		}
	}
	if w.edit != nil {
		w.edit(sample)
	}
	rx := make([]uint32, len(tx))
	for k, v := range sample {
		rx[k] = uint32(v) << 8
	}
	return rx
}

func near(t *testing.T, what string, got, want, tol float64) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Errorf("%s = %.3f, want %.3f ± %.3f", what, got, want, tol)
	}
}

func TestCleanLoopIsMeasuredAsClean(t *testing.T) {
	r := Analyze(stimulus(), wire{delayWords: 2 * 150}.run(stimulus()))
	if !r.Valid || !r.Marker {
		t.Fatalf("a clean loop gave %+v", r)
	}
	if r.LatencyWords != 300 || r.Swap {
		t.Errorf("latency %d words, swap %v; want 300, false", r.LatencyWords, r.Swap)
	}
	near(t, "latency µs", r.LatencyUS(48828.125), 150/48828.125*1e6, 0.1)
	for i, c := range r.Ch {
		near(t, "TX level", c.TXLevel, -6.02, 0.05)
		near(t, "gain", c.Gain, 0, 0.01)
		if c.THDN > -120 || c.DC != 0 || c.SignErrors != 0 || c.Glitches != 0 || c.Steps != 0 || c.Shift != 0 {
			t.Errorf("channel %d of a clean loop: %+v", i, c)
		}
	}
}

func TestOneBitLessIsAShiftOfMinusOne(t *testing.T) {
	r := Analyze(stimulus(), wire{delayWords: 300, gain: 0.5}.run(stimulus()))
	for i, c := range r.Ch {
		near(t, "gain", c.Gain, -6.02, 0.05)
		if c.Shift != -1 {
			t.Errorf("channel %d shift %d, want -1", i, c.Shift)
		}
	}
}

func TestAWordOffsetOfOneIsAnOddLatencyAndASwap(t *testing.T) {
	r := Analyze(stimulus(), wire{delayWords: 301}.run(stimulus()))
	if r.LatencyWords != 301 || !r.Swap {
		t.Errorf("latency %d words, swap %v; want 301, true", r.LatencyWords, r.Swap)
	}
	for i, c := range r.Ch {
		near(t, "gain", c.Gain, 0, 0.05)
		if c.SignErrors != 0 {
			t.Errorf("channel %d: %d sign errors with the word slip taken into account", i, c.SignErrors)
		}
	}
}

func TestACrossedCableIsASwapAndTheMarkerArrivesInTheRightSlot(t *testing.T) {
	r := Analyze(stimulus(), wire{delayWords: 300, cross: true}.run(stimulus()))
	if !r.Swap || r.LatencyWords%2 != 1 {
		t.Errorf("swap %v, latency %d words; the marker sent left arrives in the right slot (odd), and swap is true", r.Swap, r.LatencyWords)
	}
	for i, c := range r.Ch {
		near(t, "gain", c.Gain, 0, 0.05)
		if c.THDN > -120 {
			t.Errorf("channel %d THD+N %.1f dB: a crossed cable is clean", i, c.THDN)
		}
	}
}

func TestDCOffsetIsReportedPerChannel(t *testing.T) {
	r := Analyze(stimulus(), wire{delayWords: 300, edit: func(s []int32) {
		for k := range s {
			s[k] += int32(1000 * (k%2*2 + 1)) // 1000 on the left, 3000 on the right
		}
	}}.run(stimulus()))
	near(t, "DC left", float64(r.Ch[0].DC), 1000, 2)
	near(t, "DC right", float64(r.Ch[1].DC), 3000, 2)
	near(t, "gain", r.Ch[0].Gain, 0, 0.01)
}

func TestWhiteNoiseIsTheResidual(t *testing.T) {
	// A tone at -6.02 dBFS peak is 4.2e6 counts, 2.97e6 RMS; noise of 29.7e3 RMS is 40 dB below it.
	r := Analyze(stimulus(), wire{delayWords: 300, noise: 29700}.run(stimulus()))
	for i, c := range r.Ch {
		near(t, "THD+N", c.THDN, -40, 1)
		near(t, "gain", c.Gain, 0, 0.1)
		if i == 0 && c.Steps != 0 {
			t.Errorf("noise at -40 dB made %d block steps", c.Steps)
		}
	}
}

func TestADroppedBlockIsAPhaseStepAndAGlitch(t *testing.T) {
	// The 64 frames of block 40 never arrive: the later blocks come one block early.
	r := Analyze(stimulus(), wire{delayWords: 300, edit: func(s []int32) {
		copy(s[2*40*BlockFrames:], s[2*41*BlockFrames:])
	}}.run(stimulus()))
	for i, c := range r.Ch {
		if c.Steps != 1 || c.Glitches < 1 {
			t.Errorf("channel %d: %d steps, %d glitches; want one step and a glitch", i, c.Steps, c.Glitches)
		}
	}
}

func TestAnInvertedChannelIsSignErrors(t *testing.T) {
	r := Analyze(stimulus(), wire{delayWords: 300, edit: func(s []int32) {
		for k := 0; k < len(s); k += 2 {
			s[k] = -s[k]
		}
	}}.run(stimulus()))
	if r.Ch[0].SignErrors < 2400 || r.Ch[1].SignErrors != 0 {
		t.Errorf("sign errors left %d right %d; want almost every sample on the left, none on the right", r.Ch[0].SignErrors, r.Ch[1].SignErrors)
	}
}

func TestNoSignalHasNoMarker(t *testing.T) {
	r := Analyze(stimulus(), make([]uint32, 2*CaptureFrames))
	if r.Marker {
		t.Errorf("silence reported a marker at %d words", r.LatencyWords)
	}
}

func TestTheTablesAreTheSinesAtMinusSixDB(t *testing.T) {
	amp := math.Pow(10, -6.0/20) * FullScale
	for i, v := range sine1k {
		if want := int32(math.Round(amp * math.Sin(2*math.Pi*float64(i)/48))); v != want {
			t.Errorf("sine1k[%d] = %d, want %d", i, v, want)
		}
	}
}

// run drives a Capture over a loop of delay words for the given number of blocks, the request being made at block ask (for a latency
// measurement or not, as latency says); it returns the capture and the block it completed in.
func runCapture(delayWords, ask, blocks int, latency bool) (c *Capture, doneAt []int) {
	c = new(Capture)
	var sent []uint32
	for b := 0; b < blocks; b++ {
		tx := make([]uint32, 2*BlockFrames)
		rx := make([]uint32, 2*BlockFrames)
		for k := range rx { // the words that left delayWords words ago
			if i := len(sent) + k - delayWords; i >= 0 {
				rx[k] = sent[i]
			}
		}
		var req uint32
		if b >= ask {
			req = 1
		}
		if _, ok := c.Block(req, latency, rx, tx); ok {
			doneAt = append(doneAt, b)
		}
		sent = append(sent, tx...)
	}
	return c, doneAt
}

func TestALatencyCaptureStartsAtTheNextTonePeriodAndIsMeasured(t *testing.T) {
	// The request comes in block 100: block 100 starts at frame 6400 = 133 periods + 16 frames, so the capture waits for block 102 (frame
	// 6528 = 136 periods), sends the marker there and ends 72 blocks later, once.
	c, doneAt := runCapture(2*150, 100, 102+72+800, true)
	if len(doneAt) != 1 || doneAt[0] != 102+72-1 {
		t.Fatalf("captures completed in blocks %v, want one at %d", doneAt, 102+72-1)
	}
	r := Analyze(c.TX[:], c.RX[:])
	if !r.Marker || r.LatencyWords != 300 || r.Ch[0].THDN > -120 || r.Ch[1].Gain < -0.01 || r.Ch[1].Gain > 0.01 {
		t.Errorf("the capture of a clean loop measures as %+v", r)
	}
}

func TestNoRequestNoCapture(t *testing.T) {
	if _, doneAt := runCapture(300, 1<<30, 2000, true); len(doneAt) != 0 {
		t.Errorf("captures completed in blocks %v without a request", doneAt)
	}
}

// The tones are whole-sample tables, so they are exact fractions of the rate the port really runs at: 1 kHz and 2 kHz at 48,000 Hz,
// 1,017.25 Hz and 2,034.51 Hz at the 48,828.125 Hz of the default clock.
func TestTonesAreFixedFractionsOfTheRealRate(t *testing.T) {
	l, r := Tones(48000)
	if l != 1000 || r != 2000 {
		t.Errorf("48000: %v %v", l, r)
	}
	l, r = Tones(48828.125)
	near(t, "left tone", l, 1017.2526041666666, 1e-9)
	near(t, "right tone", r, 2034.5052083333333, 1e-9)
	if got := (Report{LatencyWords: 300}).LatencyUS(48828.125); got != 3072 { // 150 frames of 20.48 us
		t.Errorf("150 frames at 48,828.125 Hz: %v us, want 3072", got)
	}
}

// The listening tone is what the owner hears for as long as the firmware runs: a capture asked for without a latency measurement starts at
// the next block, records the tones and sends no marker at all (the continuous stream stays free of the click of TestTheTransmittedStream...).
func TestAListeningCaptureSendsNoMarker(t *testing.T) {
	c, doneAt := runCapture(2*150, 100, 100+72+800, false)
	if len(doneAt) != 1 || doneAt[0] != 100+72-1 {
		t.Fatalf("captures completed in blocks %v, want one at %d", doneAt, 100+72-1)
	}
	steepest := float64(1088143) // the right tone's steepest step in the table: 2 peak sin(pi/24)
	for i := 2; i < len(c.TX); i += 2 {
		for ch := range 2 {
			if d := math.Abs(float64(int32(c.TX[i+ch])>>8 - int32(c.TX[i+ch-2])>>8)); d > steepest {
				t.Fatalf("frame %d channel %d steps by %.0f counts in a listening capture", i/2, ch, d)
			}
		}
	}
	r := Analyze(c.TX[:], c.RX[:])
	if r.Marker || !r.Valid {
		t.Errorf("a listening capture reports marker=%v valid=%v, want no marker and a measurement", r.Marker, r.Valid)
	}
	if r.Ch[0].RXLevel < -6.1 || r.Ch[0].RXLevel > -5.9 || r.Ch[1].Gain < -0.01 || r.Ch[1].Gain > 0.01 {
		t.Errorf("the tones of a listening capture measure as %+v", r.Ch)
	}
}

// A latency measurement sends one marker, in the first frame of its capture, and the capture after it (and the stream before it) none.
func TestALatencyCaptureCarriesExactlyOneMarker(t *testing.T) {
	var s Stimulus
	var blk [2 * BlockFrames]uint32
	markers := 0
	for b := 0; b < 1000; b++ {
		if b == 300 {
			s.Mark = true // the request: the marker goes at the next tone period
		}
		s.Fill(blk[:])
		for i := 0; i < len(blk); i += 2 {
			if int32(blk[i])>>8 == markerLevel {
				markers++
				if b < 300 || (b-300 > 2) || i != 0 {
					t.Errorf("a marker in block %d, frame %d", b, i/2)
				}
			}
		}
	}
	if markers != 1 {
		t.Errorf("%d markers in a stream with one request, want 1", markers)
	}
}
