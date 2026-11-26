package bringup

import (
	"github.com/itohio/EasyRobot/drivers/panel"
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179/epdtest"
	"testing"
	"time"
)

// railBoard is a fake BUSY pin whose level depends on the pull-down and the
// panel power pin.
type railBoard struct {
	powered, pulled bool
	level           func(b *railBoard) bool
	slept           time.Duration
}

func TestRailLine(t *testing.T) {
	tests := []struct {
		name  string
		level func(b *railBoard) bool
		want  string
	}{
		{
			name:  "stuck high",
			level: func(*railBoard) bool { return true },
			want:  "rail before=1 pulldown=1 power_off=1 power_on=1 off_ms=200\n",
		},
		{
			name:  "low only while the pull-down is on",
			level: func(b *railBoard) bool { return !b.pulled },
			want:  "rail before=1 pulldown=0 power_off=1 power_on=1 off_ms=200\n",
		},
		{
			name:  "low only while GPIO7 is low",
			level: func(b *railBoard) bool { return b.powered },
			want:  "rail before=1 pulldown=1 power_off=0 power_on=1 off_ms=200\n",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b := &railBoard{powered: true, level: tt.level}
			r := Rail{
				Busy:     epdtest.Getter(func() bool { return b.level(b) }),
				PullDown: func(on bool) { b.pulled = on },
				Power:    epdtest.Pin{Set: func(v bool) { b.powered = v }},
				Delay:    func(d time.Duration) { b.slept += d },
			}
			var buf [80]byte
			got := AppendRail(buf[:0], r.Measure())
			if string(got) != tt.want {
				t.Fatalf("got  %q\nwant %q", got, tt.want)
			}
			if !b.powered {
				t.Fatal("GPIO7 left low")
			}
			if b.pulled {
				t.Fatal("pull-down left on")
			}
			if want := 401 * time.Millisecond; b.slept != want {
				t.Fatalf("waited %v, want %v", b.slept, want)
			}
		})
	}
}

func TestParseRail(t *testing.T) {
	var r panel.LineReader
	if got := feed(&r, "rail\n"); len(got) != 1 || got[0] != panel.CommandRail {
		t.Fatalf("got %v, want [panel.CommandRail]", got)
	}
}
