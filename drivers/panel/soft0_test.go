package panel

import (
	"testing"
	"time"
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
			d := &SSD1683{
				SPI: spi,
				CS:  pin{func(v bool) { spi.cs = v }},
				DC:  pin{func(v bool) { spi.dc = v }},
			}
			var buf [112]byte
			got := AppendSoft0(buf[:0], boot.Soft0(d))
			if string(got) != tt.want {
				t.Fatalf("got  %q\nwant %q", got, tt.want)
			}
			if len(spi.sent) != 0 {
				t.Fatalf("SPI bytes %+v, want none", spi.sent)
			}
			if len(b.restores) != 1 || b.restores[0] != 0 {
				t.Fatalf("SPI pins set up at %v, want once at 0 as soft does", b.restores)
			}
			b.checkEnd(t, 3040*ms)
		})
	}
}

func TestParseSoft0(t *testing.T) {
	var r LineReader
	if got := feed(&r, "soft0\n"); len(got) != 1 || got[0] != CommandSoft0 {
		t.Fatalf("got %v, want [CommandSoft0]", got)
	}
}
