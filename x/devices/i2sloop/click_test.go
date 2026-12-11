package i2sloop

import (
	"math"
	"testing"
)

// The loop plays what Stimulus.Fill makes, block after block, for as long as the firmware runs: the owner hears it. A signal made of two
// steady sines has no sample-to-sample step above its steepest slope, so any step above that is a click in the transmitted stream itself, before
// the DMA, the converters or the cable have touched it.
func TestTheTransmittedStreamHasNoStepAboveTheSinesOwnSlope(t *testing.T) {
	peak := math.Pow(10, -6.0/20) * FullScale // the tones' peak: -6 dBFS
	// The steepest step of a sampled sine of the period p frames is 2*peak*sin(pi/p) (two samples straddling the zero crossing): 48 frames on
	// the left, 24 on the right.
	limit := [2]float64{2 * peak * math.Sin(math.Pi/period), 2 * peak * math.Sin(math.Pi/(period/2))}
	limit[0], limit[1] = limit[0]*1.01, limit[1]*1.01 // the tables are rounded to integers

	var s Stimulus
	var prev [2]int32
	var blk [2 * BlockFrames]uint32
	type click struct {
		frame, ch int
		step      float64
	}
	var clicks []click
	frame := 0
	for range 2*MarkerPeriod/BlockFrames + 3 { // two marker periods and the wrap in between, whole blocks as the port hands them out
		s.Fill(blk[:])
		for i := 0; i < len(blk); i += 2 {
			for ch := range 2 {
				v := int32(blk[i+ch]) >> 8
				if frame > 0 {
					if d := math.Abs(float64(v - prev[ch])); d > limit[ch] {
						clicks = append(clicks, click{frame, ch, d})
					}
				}
				prev[ch] = v
			}
			frame++
		}
	}
	for _, c := range clicks {
		t.Errorf("frame %d (%d into the marker period), channel %d: a step of %.0f counts, the tone's steepest is %.0f (%.1fx)",
			c.frame, c.frame%MarkerPeriod, c.ch, c.step, limit[c.ch]/1.01, c.step/(limit[c.ch]/1.01))
	}
	if len(clicks) > 0 {
		t.Logf("%d steps above the tone's slope in %d frames (%.3f s at 48,046.875 Hz): one marker enters and leaves every %d frames", len(clicks), frame, float64(frame)/48046.875, MarkerPeriod)
	}
}
