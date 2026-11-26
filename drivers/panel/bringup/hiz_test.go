package bringup

import (
	"github.com/itohio/EasyRobot/drivers/panel"
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179/epdtest"
	"testing"
	"time"
)

// hizBoard is a fake BUSY pin whose level depends on panel power and on
// whether the panel lines are released.
type hizBoard struct {
	powered, released bool
	level             func(b *hizBoard) bool
	slept             time.Duration
}

func TestHizLine(t *testing.T) {
	tests := []struct {
		name  string
		level func(b *hizBoard) bool
		want  string
	}{
		{
			name:  "stuck high",
			level: func(*hizBoard) bool { return true },
			want:  "hiz before=1 power_off=1 power_on=1 off_ms=200\n",
		},
		{
			name:  "low only while GPIO7 is low and the lines are released",
			level: func(b *hizBoard) bool { return b.powered || !b.released },
			want:  "hiz before=1 power_off=0 power_on=1 off_ms=200\n",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b := &hizBoard{powered: true, level: tt.level}
			h := Hiz{
				Busy:    epdtest.Getter(func() bool { return b.level(b) }),
				Release: func() { b.released = true },
				Restore: func() { b.released = false },
				Power:   epdtest.Pin{Set: func(v bool) { b.powered = v }},
				Delay:   func(d time.Duration) { b.slept += d },
			}
			var buf [64]byte
			got := AppendHiz(buf[:0], h.Measure())
			if string(got) != tt.want {
				t.Fatalf("got  %q\nwant %q", got, tt.want)
			}
			if !b.powered {
				t.Fatal("GPIO7 left low")
			}
			if b.released {
				t.Fatal("panel lines left released")
			}
			if want := 400 * time.Millisecond; b.slept != want {
				t.Fatalf("waited %v, want %v", b.slept, want)
			}
		})
	}
}

func TestParseHiz(t *testing.T) {
	var r panel.LineReader
	if got := feed(&r, "hiz\n"); len(got) != 1 || got[0] != panel.CommandHiz {
		t.Fatalf("got %v, want [panel.CommandHiz]", got)
	}
}
