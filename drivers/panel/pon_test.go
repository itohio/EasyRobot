package panel

import (
	"testing"
	"time"
)

func TestPonLine(t *testing.T) {
	ms := time.Millisecond
	tests := []struct {
		name string
		busy func(since time.Duration, pulsed bool) bool
		want string
	}{
		{
			name: "low only at t=0",
			busy: func(since time.Duration, pulsed bool) bool { return !pulsed || since > 0 },
			want: "pon low1=0 high1=1 low2=-1 high2=-1 last=1 cmd_ms=1 off_ms=1000 step_ms=1 window_ms=2000\n",
		},
		{
			name: "second low from 10 ms to 80 ms",
			busy: func(since time.Duration, pulsed bool) bool {
				return !pulsed || (since > 0 && since < 10*ms) || since >= 80*ms
			},
			want: "pon low1=0 high1=1 low2=10 high2=80 last=1 cmd_ms=1 off_ms=1000 step_ms=1 window_ms=2000\n",
		},
		{
			name: "second low to the end",
			busy: func(since time.Duration, pulsed bool) bool {
				return !pulsed || (since > 0 && since < 10*ms)
			},
			want: "pon low1=0 high1=1 low2=10 high2=-1 last=0 cmd_ms=1 off_ms=1000 step_ms=1 window_ms=2000\n",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, boot := newBootBoard(tt.busy)
			spi := &spiLog{b: b, cs: true}
			d := &SSD1683{
				SPI: spi,
				CS:  pin{func(v bool) { spi.cs = v }},
				DC:  pin{func(v bool) { spi.dc = v }},
			}
			var buf [128]byte
			got := AppendPon(buf[:0], boot.Pon(d))
			if string(got) != tt.want {
				t.Fatalf("got  %q\nwant %q", got, tt.want)
			}
			if len(spi.sent) != 1 {
				t.Fatalf("SPI bytes %+v, want exactly one", spi.sent)
			}
			if s := spi.sent[0]; s.v != 0x04 || s.dc || s.cs || s.at != ms {
				t.Fatalf("SPI byte %+v, want 0x04 with D/C low, CS low, at 1ms", s)
			}
			if !spi.cs {
				t.Fatal("CS left low")
			}
			if len(b.restores) != 1 || b.restores[0] != 0 {
				t.Fatalf("SPI pins set up at %v, want once at 0", b.restores)
			}
			b.checkEnd(t, 3040*ms)
		})
	}
}

func TestParsePon(t *testing.T) {
	var r LineReader
	if got := feed(&r, "pon\n"); len(got) != 1 || got[0] != CommandPon {
		t.Fatalf("got %v, want [CommandPon]", got)
	}
}
