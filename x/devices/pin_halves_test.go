package devices

import "testing"

// inPin and outPin each have one half of a Pin.
type inPin struct{}

func (inPin) Get() bool { return false }

type outPin struct{}

func (outPin) Set(bool) {}
func (outPin) High()    {}
func (outPin) Low()     {}

// wholePin has exactly the methods Pin had before it was split into halves.
type wholePin struct {
	inPin
	outPin
}

func (wholePin) SetInterrupt(PinChange, func(Pin)) error { return nil }

// A driver that only reads a pin asks for PinIn, one that only drives it asks for PinOut, and neither forces the other half
// on its caller. Pin is both halves and the interrupt, as before, so every type that was a Pin still is.
func TestPinHalves(t *testing.T) {
	var in PinIn = inPin{}
	var out PinOut = outPin{}
	var whole Pin = wholePin{}
	in, out = whole, whole // a Pin is a PinIn and a PinOut
	_, _ = in, out

	var _ PinIn = Pin(nil)
	var _ PinOut = Pin(nil)
	var _ PinInterrupt = Pin(nil)
}
