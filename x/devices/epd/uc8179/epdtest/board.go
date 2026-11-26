package epdtest

import (
	"testing"
	"time"
)

// BootBoard is a fake panel: GPIO32 follows panel power, and BUSY follows a
// function of the time since RES last went high. Its Hooks fill a device's
// power-up sequence (a Boot).
type BootBoard struct {
	Now       time.Duration
	Powered   bool
	ResLow    bool
	ResHighAt time.Duration
	ResPulsed bool // RES went low then high
	LinesSet  bool
	Restored  bool
	Restores  []time.Duration // when Restore ran, since RES went high
	BusyAfter func(sinceRes time.Duration, pulsed bool) bool
}

// BootHooks mirror the fields of a device's Boot, with the board's behaviour.
type BootHooks struct {
	Lines   func()
	Power   Pin
	Reset   Pin
	Rail    Getter
	Busy    Getter
	Restore func()
	Delay   func(time.Duration)
}

// NewBootBoard returns a fake panel that is powered, and the hooks wired to it.
func NewBootBoard(busy func(since time.Duration, pulsed bool) bool) (*BootBoard, BootHooks) {
	b := &BootBoard{Powered: true, BusyAfter: busy}
	return b, BootHooks{
		Lines: func() { b.LinesSet = true; b.ResLow = true },
		Power: Pin{func(v bool) { b.Powered = v }},
		Reset: Pin{func(v bool) {
			if v && b.ResLow {
				b.ResPulsed = true
				b.ResHighAt = b.Now
			}
			b.ResLow = !v
		}},
		Rail: Getter(func() bool { return b.Powered }),
		Busy: Getter(func() bool {
			return b.BusyAfter(b.Now-b.ResHighAt, b.ResPulsed && !b.ResLow)
		}),
		Restore: func() {
			b.Restored = true
			b.Restores = append(b.Restores, b.Now-b.ResHighAt)
			b.ResLow = false
		},
		Delay: func(d time.Duration) { b.Now += d },
	}
}

// CheckEnd checks the state every power-up leaves behind, and the total time
// waited.
func (b *BootBoard) CheckEnd(t *testing.T, wantWait time.Duration) {
	t.Helper()
	if !b.LinesSet || !b.Restored {
		t.Fatalf("lines set %v, restored %v; want both", b.LinesSet, b.Restored)
	}
	if !b.Powered || b.ResLow {
		t.Fatalf("ended with power %v, RES low %v; want power on, RES high", b.Powered, b.ResLow)
	}
	if b.Now != wantWait {
		t.Fatalf("waited %v, want %v", b.Now, wantWait)
	}
}
