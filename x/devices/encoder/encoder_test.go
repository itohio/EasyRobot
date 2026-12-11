package encoder

import (
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
)

// fakePin is a pin the test drives; SetInterrupt keeps the callback so the test can raise the edges.
type fakePin struct {
	level bool
	cb    func(devices.Pin)
}

func (p *fakePin) Get() bool  { return p.level }
func (p *fakePin) Set(v bool) { p.level = v }
func (p *fakePin) High()      { p.level = true }
func (p *fakePin) Low()       { p.level = false }
func (p *fakePin) SetInterrupt(_ devices.PinChange, cb func(devices.Pin)) error {
	p.cb = cb
	return nil
}

// drive applies a sequence of (A, B) levels, one pin changing at a time as in a real encoder, raising each pin's interrupt.
func drive(a, b *fakePin, seq [][2]bool) {
	for _, ab := range seq {
		if a.level != ab[0] {
			a.level = ab[0]
			a.cb(a)
		}
		if b.level != ab[1] {
			b.level = ab[1]
			b.cb(b)
		}
	}
}

// Standard convention: A leads B counts up, (A, B) = 10, 11, 01, 00. The pedal's knob is the other way round: clockwise goes 01, 11, 10, 00
// (lofi-pedal internal/input/encoder_test.go:14), B leading, which is what Config.Reverse is for.
var (
	aLeads = [][2]bool{{true, false}, {true, true}, {false, true}, {false, false}}
	bLeads = [][2]bool{{false, true}, {true, true}, {true, false}, {false, false}}
)

func repeat(seq [][2]bool, n int) [][2]bool {
	var out [][2]bool
	for range n {
		out = append(out, seq...)
	}
	return out
}

func newEncoder(t *testing.T, reverse bool) (*Device, *fakePin, *fakePin) {
	t.Helper()
	a, b := &fakePin{}, &fakePin{}
	cfg := DefaultConfig()
	cfg.Reverse = reverse
	d := New(a, b, cfg)
	if err := d.Configure(); err != nil {
		t.Fatal(err)
	}
	return d, a, b
}

// Standard: A leading B counts +1 per edge, +4 per cycle (a detent), and the opposite order counts down.
func TestStandardAFirstCountsUp(t *testing.T) {
	d, a, b := newEncoder(t, false)
	for i, ab := range aLeads {
		before := d.Position()
		drive(a, b, [][2]bool{ab})
		if got := d.Position() - before; got != 1 {
			t.Fatalf("A-first step %d (A,B = %v): %+d, want +1", i, ab, got)
		}
	}
	drive(a, b, repeat(aLeads, 9))
	if p := d.Position(); p != 40 {
		t.Fatalf("ten A-first cycles: position %d, want +40", p)
	}
	drive(a, b, repeat(bLeads, 10))
	if p := d.Position(); p != 0 {
		t.Fatalf("ten B-first cycles after them: position %d, want 0", p)
	}
	drive(a, b, repeat(bLeads, 3))
	if p := d.Position(); p != -12 {
		t.Fatalf("three B-first cycles: position %d, want -12", p)
	}
}

// Reverse flips the sign of every count: B leading counts up, A leading counts down.
func TestReverseFlipsTheSign(t *testing.T) {
	d, a, b := newEncoder(t, true)
	for i, ab := range bLeads {
		before := d.Position()
		drive(a, b, [][2]bool{ab})
		if got := d.Position() - before; got != 1 {
			t.Fatalf("reversed, B-first step %d (A,B = %v): %+d, want +1", i, ab, got)
		}
	}
	drive(a, b, repeat(bLeads, 9))
	if p := d.Position(); p != 40 {
		t.Fatalf("reversed, ten B-first cycles: position %d, want +40", p)
	}
	drive(a, b, repeat(aLeads, 3))
	if p := d.Position(); p != 28 {
		t.Fatalf("reversed, three A-first cycles after them: position %d, want 28", p)
	}
	if got := New(a, b, Config{Reverse: true}).reverse; !got {
		t.Fatal("Config.Reverse did not reach the device through New")
	}
	if New(a, b, Config{}).reverse {
		t.Fatal("the zero Config is reversed: the default must be the standard convention")
	}
}

// A skipped state (both phases change at once) is no count, not a wrong one, in either direction.
func TestSkippedStateCountsNothing(t *testing.T) {
	for _, reverse := range []bool{false, true} {
		d, a, b := newEncoder(t, reverse)
		a.level, b.level = true, true // 00 -> 11 in one step: the interrupt sees both changed
		a.cb(a)
		if p := d.Position(); p != 0 {
			t.Fatalf("reverse=%v: a double step counted %d", reverse, p)
		}
	}
}
