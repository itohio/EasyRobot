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

func newEncoder(t *testing.T) (*Device, *fakePin, *fakePin) {
	t.Helper()
	a, b := &fakePin{}, &fakePin{}
	d := New(a, b, DefaultConfig())
	if err := d.Configure(); err != nil {
		t.Fatal(err)
	}
	return d, a, b
}

// The Gray cycle the lofi pedal's encoder produces turned clockwise, with A on GP6 and B on GP7: (A, B) = 01, 11, 10, 00, as
// lofi-pedal's internal/input/encoder_test.go:14 has it. Each edge counts +1, so a detent is +4 and ten detents +40.
var (
	clockwise        = [][2]bool{{false, true}, {true, true}, {true, false}, {false, false}}
	counterClockwise = [][2]bool{{true, false}, {true, true}, {false, true}, {false, false}}
)

func repeat(seq [][2]bool, n int) [][2]bool {
	var out [][2]bool
	for range n {
		out = append(out, seq...)
	}
	return out
}

func TestClockwiseCountsUp(t *testing.T) {
	d, a, b := newEncoder(t)
	drive(a, b, clockwise)
	if p := d.Position(); p != 4 {
		t.Fatalf("one clockwise cycle: position %d, want +4 (one count per edge)", p)
	}
	drive(a, b, repeat(clockwise, 9))
	if p := d.Position(); p != 40 {
		t.Fatalf("ten clockwise cycles: position %d, want +40", p)
	}
	// every edge of the cycle counts +1 on its own
	d.Reset()
	for i, ab := range clockwise {
		before := d.Position()
		drive(a, b, [][2]bool{ab})
		if got := d.Position() - before; got != 1 {
			t.Fatalf("clockwise step %d (A,B = %v): %+d, want +1", i, ab, got)
		}
	}
}

func TestCounterClockwiseCountsDown(t *testing.T) {
	d, a, b := newEncoder(t)
	drive(a, b, repeat(counterClockwise, 3))
	if p := d.Position(); p != -12 {
		t.Fatalf("three counter-clockwise cycles: position %d, want -12", p)
	}
	// forth and back returns to zero
	drive(a, b, repeat(clockwise, 3))
	if p := d.Position(); p != 0 {
		t.Fatalf("after three clockwise cycles: position %d, want 0", p)
	}
}

// A skipped state (both phases change at once) is no count, not a wrong one.
func TestSkippedStateCountsNothing(t *testing.T) {
	d, a, b := newEncoder(t)
	a.level, b.level = true, true // 00 -> 11 in one step: the interrupt sees both changed
	a.cb(a)
	if p := d.Position(); p != 0 {
		t.Fatalf("a double step counted %d", p)
	}
}
