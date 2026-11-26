package bringup

import (
	"testing"
	"time"
)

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
			got := AppendBoot(buf[:0], Measure(boot))
			if string(got) != tt.want {
				t.Fatalf("got  %q\nwant %q", got, tt.want)
			}
			b.CheckEnd(t, 3040*time.Millisecond)
		})
	}
}
