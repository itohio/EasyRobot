package bringup

import (
	"bytes"
	"testing"

	"github.com/itohio/EasyRobot/drivers/panel"
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
)

func TestProbeLine(t *testing.T) {
	tests := []struct {
		name string
		// busy gives the BUSY level from what the controller has seen.
		busy     func(w *wire) bool
		wantCmds []byte
		want     string
	}{
		{
			name:     "stuck high",
			busy:     func(*wire) bool { return true },
			wantCmds: nil,
			want:     "probe before=1 after_res=1 res_wait=timeout after_swreset=skipped swreset_wait=skipped\n",
		},
		{
			name:     "released after RES, stuck after 0x12",
			busy:     func(w *wire) bool { return len(w.Cmds) > 0 },
			wantCmds: []byte{uc8179.CmdRefresh},
			want:     "probe before=0 after_res=0 res_wait=ok after_swreset=1 swreset_wait=timeout\n",
		},
		{
			name:     "high until RES, then idle",
			busy:     func(w *wire) bool { return !w.ResetLow },
			wantCmds: []byte{uc8179.CmdRefresh},
			want:     "probe before=1 after_res=0 res_wait=ok after_swreset=0 swreset_wait=ok\n",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d, w := newDisplay(t, 0)
			w.BusyFn = func() bool { return tt.busy(w) }
			var buf [96]byte
			got := AppendProbe(buf[:0], Probe(d))
			if string(got) != tt.want {
				t.Fatalf("got  %q\nwant %q", got, tt.want)
			}
			if !w.ResetLow {
				t.Fatal("RES never pulsed low")
			}
			if !bytes.Equal(w.Cmds, tt.wantCmds) {
				t.Fatalf("commands % X, want % X", w.Cmds, tt.wantCmds)
			}
		})
	}
}

func TestParseProbe(t *testing.T) {
	var r panel.LineReader
	if got := feed(&r, "probe\r\n"); len(got) != 1 || got[0] != panel.CommandProbe {
		t.Fatalf("got %v, want [CommandProbe]", got)
	}
	if got := feed(&r, "probe "); got != nil {
		t.Fatalf("partial line answered: %v", got)
	}
}
