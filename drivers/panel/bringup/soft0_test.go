package bringup

import (
	"testing"
	"time"

	"github.com/itohio/EasyRobot/drivers/panel"
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179/epdtest"
)

func TestSoft0Line(t *testing.T) {
	ms := time.Millisecond
	tests := []struct {
		name string
		busy func(since time.Duration, pulsed bool) bool
		want string
	}{
		{
			name: "low only at t=0",
			busy: func(since time.Duration, pulsed bool) bool { return !pulsed || since > 0 },
			want: "soft0 low_at=0 high_at=1 edges=1 last=1 cmd_ms=-1 off_ms=1000 step_ms=1 window_ms=2000\n",
		},
		{
			name: "low from 50 ms on",
			busy: func(since time.Duration, pulsed bool) bool { return !pulsed || since < 50*ms },
			want: "soft0 low_at=50 high_at=-1 edges=1 last=0 cmd_ms=-1 off_ms=1000 step_ms=1 window_ms=2000\n",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, boot := newBootBoard(tt.busy)
			spi := &spiLog{b: b, cs: true}
			d := &uc8179.Device{
				SPI: spi,
				CS:  epdtest.Pin{Set: func(v bool) { spi.cs = v }},
				DC:  epdtest.Pin{Set: func(v bool) { spi.dc = v }},
			}
			var buf [112]byte
			got := AppendSoft0(buf[:0], Soft0(boot, d))
			if string(got) != tt.want {
				t.Fatalf("got  %q\nwant %q", got, tt.want)
			}
			if len(spi.sent) != 0 {
				t.Fatalf("SPI bytes %+v, want none", spi.sent)
			}
			if len(b.Restores) != 1 || b.Restores[0] != 0 {
				t.Fatalf("SPI pins set up at %v, want once at 0 as soft does", b.Restores)
			}
			b.CheckEnd(t, 3040*ms)
		})
	}
}

func TestParseSoft0(t *testing.T) {
	var r panel.LineReader
	if got := feed(&r, "soft0\n"); len(got) != 1 || got[0] != panel.CommandSoft0 {
		t.Fatalf("got %v, want [panel.CommandSoft0]", got)
	}
}
