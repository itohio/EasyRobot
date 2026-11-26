package bringup

import (
	"testing"
	"time"

	"github.com/itohio/EasyRobot/drivers/panel"
)

func TestEdgeLine(t *testing.T) {
	ms := time.Millisecond
	tests := []struct {
		name string
		busy func(since time.Duration, pulsed bool) bool
		want string
	}{
		{
			name: "low until 40 ms, then high",
			busy: func(since time.Duration, pulsed bool) bool { return !pulsed || since >= 40*ms },
			want: "edge low_at=0 high_at=40 edges=1 last=1 off_ms=1000 step_ms=1 window_ms=2000\n",
		},
		{
			name: "stuck high",
			busy: func(time.Duration, bool) bool { return true },
			want: "edge low_at=-1 high_at=-1 edges=0 last=1 off_ms=1000 step_ms=1 window_ms=2000\n",
		},
		{
			name: "one extra edge: low again from 100 ms",
			busy: func(since time.Duration, pulsed bool) bool {
				return !pulsed || (since >= 40*ms && since < 100*ms)
			},
			want: "edge low_at=0 high_at=40 edges=2 last=0 off_ms=1000 step_ms=1 window_ms=2000\n",
		},
		{
			name: "falls late, never rises",
			busy: func(since time.Duration, pulsed bool) bool { return !pulsed || since < 7*ms },
			want: "edge low_at=7 high_at=-1 edges=1 last=0 off_ms=1000 step_ms=1 window_ms=2000\n",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, boot := newBootBoard(tt.busy)
			var buf [96]byte
			got := AppendEdge(buf[:0], Edges(boot))
			if string(got) != tt.want {
				t.Fatalf("got  %q\nwant %q", got, tt.want)
			}
			b.CheckEnd(t, 3040*time.Millisecond)
		})
	}
}

func TestParseEdge(t *testing.T) {
	var r panel.LineReader
	if got := feed(&r, "edge\n"); len(got) != 1 || got[0] != panel.CommandEdge {
		t.Fatalf("got %v, want [CommandEdge]", got)
	}
}
