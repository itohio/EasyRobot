package bringup

import (
	"testing"
	"time"

	"github.com/itohio/EasyRobot/drivers/panel"
)

func TestLongLine(t *testing.T) {
	ms := time.Millisecond
	tests := []struct {
		name string
		busy func(since time.Duration, pulsed bool) bool
		want string
	}{
		{
			name: "high for the whole window",
			busy: func(since time.Duration, pulsed bool) bool { return !pulsed || since > 0 },
			want: "long idle_at=-1 edges=0 last=1 off_ms=1000 step_ms=10 window_ms=30000\n",
		},
		{
			name: "falls at 5000 ms and stays low",
			busy: func(since time.Duration, pulsed bool) bool { return !pulsed || since < 5000*ms },
			want: "long idle_at=5000 edges=1 last=0 off_ms=1000 step_ms=10 window_ms=30000\n",
		},
		{
			name: "low only at the 0 ms instant is not counted",
			busy: func(since time.Duration, pulsed bool) bool { return pulsed && since > 0 },
			want: "long idle_at=-1 edges=0 last=1 off_ms=1000 step_ms=10 window_ms=30000\n",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, boot := newBootBoard(tt.busy)
			var buf [96]byte
			got := AppendLong(buf[:0], Long(boot))
			if string(got) != tt.want {
				t.Fatalf("got  %q\nwant %q", got, tt.want)
			}
			b.CheckEnd(t, 31040*ms)
		})
	}
}

func TestParseLong(t *testing.T) {
	var r panel.LineReader
	if got := feed(&r, "long\n"); len(got) != 1 || got[0] != panel.CommandLong {
		t.Fatalf("got %v, want [CommandLong]", got)
	}
}
