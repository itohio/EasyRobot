package panel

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

func TestBootLine(t *testing.T) {
	tests := []struct {
		name string
		busy func(since time.Duration, pulsed bool) bool
		want string
	}{
		{
			name: "BUSY falls 50 ms after RES",
			busy: func(since time.Duration, pulsed bool) bool { return !pulsed || since < 50*time.Millisecond },
			want: "boot g32_off=0 g32_on=1 low_at=50 last=0 off_ms=1000 step_ms=10 window_ms=2000\n",
		},
		{
			name: "BUSY stuck high",
			busy: func(time.Duration, bool) bool { return true },
			want: "boot g32_off=0 g32_on=1 low_at=-1 last=1 off_ms=1000 step_ms=10 window_ms=2000\n",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, boot := newBootBoard(tt.busy)
			var buf [96]byte
			got := AppendBoot(buf[:0], boot.Measure())
			if string(got) != tt.want {
				t.Fatalf("got  %q\nwant %q", got, tt.want)
			}
			b.checkEnd(t, 3040*time.Millisecond)
		})
	}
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

func TestParseBoot(t *testing.T) {
	var r LineReader
	if got := feed(&r, "boot\n"); len(got) != 1 || got[0] != CommandBoot {
		t.Fatalf("got %v, want [CommandBoot]", got)
	}
}
