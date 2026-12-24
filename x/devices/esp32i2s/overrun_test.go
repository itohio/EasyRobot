package esp32i2s

import (
	"testing"
)

// blockNs is the time one block of 64 frames takes at 48,000 Hz, in ns (1,333,333.3...).
const blockNs = 1_333_333

func TestBlocksProduced(t *testing.T) {
	cases := []struct {
		name    string
		ns      int64
		milliHz uint64
		want    uint64
	}{
		{"nothing yet", 0, 48_000_000, 0},
		{"just under one block", 1_333_333, 48_000_000, 0}, // 63.99998 frames
		{"one block", 1_333_334, 48_000_000, 1},
		{"one second at 48 kHz is 750 blocks", 1_000_000_000, 48_000_000, 750},
		{"ten minutes at 48 kHz", 600_000_000_000, 48_000_000, 450_000},
		{"a rate with a fraction (48,828.125 Hz)", 1_000_000_000, 48_828_125, 762}, // 48,828 frames / 64 = 762.9: whole blocks only
		{"ten days at 48 kHz does not overflow", 864_000_000_000_000, 48_000_000, 648_000_000},
	}
	for _, c := range cases {
		if got := blocksProduced(c.ns, c.milliHz); got != c.want {
			t.Errorf("%s: blocksProduced(%d ns, %d mHz) = %d, want %d", c.name, c.ns, c.milliHz, got, c.want)
		}
	}
}

func TestOverrunsAtLeast(t *testing.T) {
	for _, c := range []struct {
		produced uint64
		taken    uint32
		want     uint32
	}{
		{0, 0, 0},
		{4, 0, 0},  // four blocks in the ring: nothing lost yet
		{5, 0, 1},  // the fifth had nowhere to go
		{10, 3, 3}, // ring full (4) after 3 taken: 10-3-4 dropped
		{3, 5, 0},  // the clock ran slow (crystal error): never negative
	} {
		if got := overrunsAtLeast(c.produced, c.taken); got != c.want {
			t.Errorf("overrunsAtLeast(%d, %d) = %d, want %d", c.produced, c.taken, got, c.want)
		}
	}
}

// ring is TinyGo's receive ring as the ISR runs it (machine_esp32xx_i2s.go nextRx): a block completes every blockNs; with RingBlocks
// unread it is dropped, else it is queued; the reader pops the oldest.
type ring struct{ queued, dropped, produced int }

func (r *ring) produceUntil(ns int64) {
	for int64(r.produced+1)*blockNs <= ns {
		r.produced++
		if r.queued == RingBlocks {
			r.dropped++
		} else {
			r.queued++
		}
	}
}

func started(t *testing.T) (*Port, *fakeStream) {
	t.Helper()
	p, f := ready(t) // Start has taken the clock at 0
	return p, f
}

func TestSlowReaderCountsTheBlocksTheRingDropped(t *testing.T) {
	p, f := started(t)
	var r ring
	// The reader takes one block every 2 block periods: the ring fills, then half of what the hardware makes is dropped.
	for k := 1; k <= 400; k++ {
		f.now = int64(k) * 2 * blockNs
		r.produceUntil(f.now)
		if r.queued > 0 {
			r.queued--
		}
		b, err := p.Take()
		if err != nil {
			t.Fatal(err)
		}
		if err := p.Release(b); err != nil {
			t.Fatal(err)
		}
	}
	// The count is a lower bound within RingBlocks of the truth (the ring held RingBlocks-1 after the reader's last pop), and the gap does not
	// grow with the run.
	got, want := p.Overruns(), uint32(r.dropped)
	if r.dropped == 0 {
		t.Fatal("the model dropped nothing: the test does not overload the ring")
	}
	if got > want || want-got > RingBlocks {
		t.Fatalf("Overruns = %d, the ring dropped %d: want it within %d below", got, want, RingBlocks)
	}
}

func TestReaderThatKeepsUpCountsNothing(t *testing.T) {
	p, f := started(t)
	for k := 1; k <= 400; k++ {
		f.now = int64(k)*blockNs + blockNs/10 // each block is taken just after it completes
		b, err := p.Take()
		if err != nil {
			t.Fatal(err)
		}
		_ = p.Release(b)
	}
	if got := p.Overruns(); got != 0 {
		t.Fatalf("Overruns = %d for a reader that took every block, want 0", got)
	}
}

func TestAStallIsCountedAndTheCountDoesNotFall(t *testing.T) {
	p, f := started(t)
	// 20 blocks complete while nobody reads: 4 are kept, 16 dropped.
	f.now = 20*blockNs + blockNs/2
	b, _ := p.Take()
	_ = p.Release(b)
	first := p.Overruns()
	if first == 0 || first > 16 || 16-first > RingBlocks {
		t.Fatalf("after a 20-block stall Overruns = %d, want within %d of the 16 dropped", first, RingBlocks)
	}
	// The reader then drains the 3 queued blocks at once: the estimate (produced - taken - 4) falls, the count must not.
	for i := 0; i < 3; i++ {
		b, _ := p.Take()
		_ = p.Release(b)
	}
	if got := p.Overruns(); got < first {
		t.Fatalf("Overruns fell from %d to %d when the reader caught up", first, got)
	}
}

func TestStartRestartsTheCount(t *testing.T) {
	p, f := started(t)
	f.now = 30 * blockNs
	b, _ := p.Take()
	_ = p.Release(b)
	if p.Overruns() == 0 {
		t.Fatal("setup: no overrun counted")
	}
	if err := p.Stop(); err != nil {
		t.Fatal(err)
	}
	if p.Overruns() == 0 {
		t.Fatal("Stop zeroed the count: the last run's figure must stay readable")
	}
	f.now = 1000 * blockNs
	if err := p.Start(); err != nil {
		t.Fatal(err)
	}
	if got := p.Overruns(); got != 0 {
		t.Fatalf("Overruns = %d just after Start, want 0", got)
	}
	f.now += blockNs + blockNs/10
	b, _ = p.Take()
	_ = p.Release(b)
	if got := p.Overruns(); got != 0 {
		t.Fatalf("Overruns = %d after a first on-time block of the second run, want 0 (t0 must be the second Start's)", got)
	}
}

func TestOverrunsFromAnotherGoroutineIsRaceFree(t *testing.T) {
	p, f := started(t)
	done := make(chan struct{})
	go func() {
		for i := 0; i < 1000; i++ {
			_ = p.Overruns()
		}
		close(done)
	}()
	for k := 1; k <= 1000; k++ {
		f.now = int64(k) * 3 * blockNs
		b, _ := p.Take()
		_ = p.Release(b)
	}
	<-done
}

func TestTakeStillAllocatesNothingWithTheCount(t *testing.T) {
	p, f := started(t)
	f.quiet = true
	n := 0
	if a := testing.AllocsPerRun(100, func() {
		n++
		f.now = int64(n) * 3 * blockNs
		b, err := p.Take()
		if err != nil {
			t.Fatal(err)
		}
		_ = p.Release(b)
	}); a != 0 {
		t.Fatalf("%v allocations for Take+Release with the overrun count, want 0", a)
	}
}
