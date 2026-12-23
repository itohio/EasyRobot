package rx5808

import (
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
)

// fakePin is a devices.Pin that records the levels it is driven to.
type fakePin struct {
	devices.Pin // the methods the line must not call stay nil: a call would panic
	levels      []bool
}

func (p *fakePin) Set(v bool) { p.levels = append(p.levels, v) }

// PinLine drives a devices.Pin through Set only, level for level, and reports no error.
func TestPinLineDrivesThePin(t *testing.T) {
	p := &fakePin{}
	var l Line = PinLine(p)
	for _, v := range []bool{true, false, true} {
		if err := l.Set(v); err != nil {
			t.Fatal(err)
		}
	}
	if got := p.levels; len(got) != 3 || !got[0] || got[1] || !got[2] {
		t.Fatalf("pin levels = %v, want [true false true]", got)
	}
}

// A bus built over PinLines clocks a frame exactly as one built over any other Line.
func TestPinLineBusClocksAFrame(t *testing.T) {
	data, clk, le := &fakePin{}, &fakePin{}, &fakePin{}
	bus := NewBitBang(PinLine(data), PinLine(clk))
	bus.HalfPeriod = 0
	if err := bus.Device(PinLine(le)).ShiftOut(0x503B1, 25); err != nil {
		t.Fatal(err)
	}
	if len(clk.levels) != 50 || len(data.levels) != 25 || len(le.levels) != 2 || le.levels[0] || !le.levels[1] {
		t.Fatalf("edges: clk %d, data %d, le %v; want 50, 25, [false true]", len(clk.levels), len(data.levels), le.levels)
	}
}
