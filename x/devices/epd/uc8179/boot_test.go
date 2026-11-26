package uc8179

import (
	"testing"
	"time"
)

// bootBoard is a fake panel: GPIO32 follows panel power, and BUSY follows a
// function of the time since RES last went high.
type bootBoard struct {
	now       time.Duration
	powered   bool
	resLow    bool
	resHighAt time.Duration
	resPulsed bool // RES went low then high
	linesSet  bool
	restored  bool
	restores  []time.Duration // when Restore ran, since RES went high
	busyAfter func(sinceRes time.Duration, pulsed bool) bool
}

// newBootBoard returns a fake panel and a Boot wired to it.
func newBootBoard(busy func(since time.Duration, pulsed bool) bool) (*bootBoard, Boot) {
	b := &bootBoard{powered: true, busyAfter: busy}
	return b, Boot{
		Lines: func() { b.linesSet = true; b.resLow = true },
		Power: pin{func(v bool) { b.powered = v }},
		Reset: pin{func(v bool) {
			if v && b.resLow {
				b.resPulsed = true
				b.resHighAt = b.now
			}
			b.resLow = !v
		}},
		Rail: getter(func() bool { return b.powered }),
		Busy: getter(func() bool {
			return b.busyAfter(b.now-b.resHighAt, b.resPulsed && !b.resLow)
		}),
		Restore: func() {
			b.restored = true
			b.restores = append(b.restores, b.now-b.resHighAt)
			b.resLow = false
		},
		Delay: func(d time.Duration) { b.now += d },
	}
}

// checkEnd checks the state every power-up line must leave behind, and the
// total time waited.
func (b *bootBoard) checkEnd(t *testing.T, wantWait time.Duration) {
	t.Helper()
	if !b.linesSet || !b.restored {
		t.Fatalf("lines set %v, restored %v; want both", b.linesSet, b.restored)
	}
	if !b.powered || b.resLow {
		t.Fatalf("ended with power %v, RES low %v; want power on, RES high", b.powered, b.resLow)
	}
	if b.now != wantWait {
		t.Fatalf("waited %v, want %v", b.now, wantWait)
	}
}
