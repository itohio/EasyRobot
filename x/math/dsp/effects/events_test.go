package effects

import (
	"math"
	"testing"
)

// constDist always draws v.
type constDist struct{ v float64 }

func (d constDist) Sample(*Rand) float64 { return d.v }

// seqDist draws the values in turn, then repeats the last one.
type seqDist struct {
	vals []float64
	i    int
}

func (d *seqDist) Sample(*Rand) float64 {
	v := d.vals[min(d.i, len(d.vals)-1)]
	d.i++
	return v
}

// eventCfg fires every 10 ms (480 frames at 48 kHz) with strengths 0.1, 0.2, ...
func eventCfg(n int) ClickConfig {
	vals := make([]float64, n)
	for i := range vals {
		vals[i] = 0.1 * float64(i+1)
	}
	return ClickConfig{
		Gap:      constDist{0.01},
		Strength: &seqDist{vals: vals},
	}
}

func TestRecentStrengthsInOrder(t *testing.T) {
	// Frames 0..2399: events at frames 479, 959, 1439, 1919, 2399 on each
	// channel; the left channel fires first in each frame, so strengths
	// alternate by channel.
	c := NewDust(48000, 1, eventCfg(10))
	l, r := make([]float32, 2400), make([]float32, 2400)
	c.Process(l, r)
	got := make([]float32, 16)
	n := c.Recent(got)
	if n != 10 {
		t.Fatalf("Recent returned %d strengths, want 10 (5 events per channel)", n)
	}
	for i := range n {
		if want := float32(0.1 * float64(i+1)); math.Abs(float64(got[i]-want)) > 1e-6 {
			t.Fatalf("strength %d = %v, want %v (oldest first)", i, got[i], want)
		}
	}
}

func TestRecentKeepsTheLastSixteen(t *testing.T) {
	c := NewDust(48000, 1, eventCfg(40))
	// 20 frames of events per channel: enough to wrap the ring.
	l, r := make([]float32, 480*20), make([]float32, 480*20)
	c.Process(l, r)
	got := make([]float32, 16)
	n := c.Recent(got)
	if n != 16 {
		t.Fatalf("Recent returned %d, want 16", n)
	}
	total := c.Events()
	for i := range n {
		idx := int(total) - n + i // index of this strength among all events
		want := float32(0.1 * float64(idx+1))
		if math.Abs(float64(got[i]-want)) > 1e-5 {
			t.Fatalf("strength %d = %v, want %v", i, got[i], want)
		}
	}
}

func TestLastEventAndPosition(t *testing.T) {
	c := NewDust(48000, 1, eventCfg(10))
	if _, ok := c.LastEvent(); ok {
		t.Fatal("LastEvent reports an event before any")
	}
	l, r := make([]float32, 2400), make([]float32, 2400)
	c.Process(l, r)
	at, ok := c.LastEvent()
	if !ok || at != 2399 {
		t.Fatalf("LastEvent = %d, %v; want frame 2399", at, ok)
	}
	if c.Position() != 2400 {
		t.Fatalf("Position = %d, want 2400", c.Position())
	}
}

func TestMutedStillAdvancesPosition(t *testing.T) {
	// A muted effect adds nothing, but the time keeps moving, so the UI can
	// tell how long ago the last event was.
	c := NewPops(48000, 1, eventCfg(8))
	c.SetMute(true)
	l, r := make([]float32, 960), make([]float32, 960)
	c.Process(l, r)
	if c.Position() != 960 {
		t.Fatalf("muted Position = %d, want 960", c.Position())
	}
	if c.Events() != 0 {
		t.Fatalf("muted effect started %d events", c.Events())
	}
}

func TestRecordingAllocatesNothing(t *testing.T) {
	c := NewPops(48000, 1, PopsDefaults())
	got := make([]float32, 16)
	l, r := make([]float32, 64), make([]float32, 64)
	if n := testing.AllocsPerRun(200, func() {
		c.Process(l, r)
		c.Recent(got)
		c.LastEvent()
		c.Position()
	}); n != 0 {
		t.Fatalf("Process, Recent and LastEvent allocate %v times per run, want 0", n)
	}
}
