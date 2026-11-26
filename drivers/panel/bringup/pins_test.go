package bringup

import (
	"github.com/itohio/EasyRobot/drivers/panel"
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179/epdtest"
	"testing"
	"time"
)

func TestPinsLine(t *testing.T) {
	const in1 = 0x0001_0000 // GPIO48 high
	tests := []struct {
		name string
		in   func(powered bool) uint32
		want string
	}{
		{
			name: "pad follows",
			in: func(powered bool) uint32 {
				if powered {
					return 0x0000_0080
				}
				return 0
			},
			want: "pins 7=01 inL=00000000 in1L=00010000 inH=00000080 in1H=00010000 mux7=00001a00 sel7=00000100 mux48=00001200 sel48=00000100\n",
		},
		{
			name: "pad stuck high",
			in:   func(bool) uint32 { return 0x8000_0080 },
			want: "pins 7=11 inL=80000080 in1L=00010000 inH=80000080 in1H=00010000 mux7=00001a00 sel7=00000100 mux48=00001200 sel48=00000100\n",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			powered := true
			var slept time.Duration
			p := Pins{
				Power:  epdtest.Pin{Set: func(v bool) { powered = v }},
				Inputs: func() (uint32, uint32) { return tt.in(powered), in1 },
				Setup:  func() (uint32, uint32, uint32, uint32) { return 0x1a00, 0x100, 0x1200, 0x100 },
				Delay:  func(d time.Duration) { slept += d },
			}
			var buf [160]byte
			got := AppendPins(buf[:0], p.Measure())
			if string(got) != tt.want {
				t.Fatalf("got  %q\nwant %q", got, tt.want)
			}
			if !powered {
				t.Fatal("GPIO7 left low")
			}
			if want := 2 * time.Millisecond; slept != want {
				t.Fatalf("waited %v, want %v", slept, want)
			}
		})
	}
}

func TestParsePins(t *testing.T) {
	var r panel.LineReader
	if got := feed(&r, "pins\n"); len(got) != 1 || got[0] != panel.CommandPins {
		t.Fatalf("got %v, want [panel.CommandPins]", got)
	}
}
