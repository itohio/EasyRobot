package bringup

import (
	"testing"
	"time"

	"github.com/itohio/EasyRobot/drivers/panel"
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179/epdtest"
)

// spiLog records every SPI byte with D/C, CS and the fake time it was sent.
type spiLog struct {
	b      *epdtest.BootBoard
	dc, cs bool
	sent   []spiByte
}

type spiByte struct {
	v      byte
	dc, cs bool
	at     time.Duration // since RES went high
}

func (s *spiLog) Tx(w, _ []byte) error {
	for _, v := range w {
		s.sent = append(s.sent, spiByte{v: v, dc: s.dc, cs: s.cs, at: s.b.Now - s.b.ResHighAt})
	}
	return nil
}

func TestSoftLine(t *testing.T) {
	ms := time.Millisecond
	tests := []struct {
		name string
		busy func(since time.Duration, pulsed bool) bool
		want string
	}{
		{
			name: "low only at t=0",
			busy: func(since time.Duration, pulsed bool) bool { return !pulsed || since > 0 },
			want: "soft low_at=0 high_at=1 edges=1 last=1 cmd_ms=1 off_ms=1000 step_ms=1 window_ms=2000\n",
		},
		{
			name: "low from 50 ms on",
			busy: func(since time.Duration, pulsed bool) bool { return !pulsed || since < 50*ms },
			want: "soft low_at=50 high_at=-1 edges=1 last=0 cmd_ms=1 off_ms=1000 step_ms=1 window_ms=2000\n",
		},
		{
			name: "low at t=0, high, low again from 50 ms",
			busy: func(since time.Duration, pulsed bool) bool { return !pulsed || (since > 0 && since < 50*ms) },
			want: "soft low_at=0 high_at=1 edges=2 last=0 cmd_ms=1 off_ms=1000 step_ms=1 window_ms=2000\n",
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
			got := AppendSoft(buf[:0], Soft(boot, d))
			if string(got) != tt.want {
				t.Fatalf("got  %q\nwant %q", got, tt.want)
			}
			if len(spi.sent) != 1 {
				t.Fatalf("SPI bytes %+v, want exactly one", spi.sent)
			}
			if s := spi.sent[0]; s.v != uc8179.CmdRefresh || s.dc || s.cs || s.at != ms {
				t.Fatalf("SPI byte %+v, want 0x12 with D/C low, CS low, at 1ms", s)
			}
			if !spi.cs {
				t.Fatal("CS left low")
			}
			if len(b.Restores) != 1 || b.Restores[0] != 0 {
				t.Fatalf("SPI pins set up at %v, want once at 0", b.Restores)
			}
			b.CheckEnd(t, 3040*ms)
		})
	}
}

func TestParseSoft(t *testing.T) {
	var r panel.LineReader
	if got := feed(&r, "soft\n"); len(got) != 1 || got[0] != panel.CommandSoft {
		t.Fatalf("got %v, want [panel.CommandSoft]", got)
	}
}

// newBootBoard returns a fake panel and a Boot wired to it.
func newBootBoard(busy func(since time.Duration, pulsed bool) bool) (*epdtest.BootBoard, uc8179.Boot) {
	b, h := epdtest.NewBootBoard(busy)
	return b, uc8179.Boot{Lines: h.Lines, Power: h.Power, Reset: h.Reset, Rail: h.Rail, Busy: h.Busy, Restore: h.Restore, Delay: h.Delay}
}
