//go:build !tinygo && !linux

package devices

// PinChange represents one or more trigger events that can happen on a given GPIO pin
// on the RP2040. ORed PinChanges are valid input to most IRQ functions.
type PinChange uint8

// Pin change interrupt constants for SetInterrupt.
const (
	// Edge falling
	PinFalling PinChange = 4 << iota
	// Edge rising
	PinRising

	PinToggle = PinFalling | PinRising
)

// stubPin is the Pin of a platform without GPIO (macOS, Windows). It drives
// nothing: Get reads false, Set, High and Low do nothing, and SetInterrupt
// reports ErrNotSupported. NewPin does not return one; the type keeps the
// platform's NewPin the same shape as the Linux one.
type stubPin struct{}

var _ Pin = (*stubPin)(nil)

// NewPin reports ErrNotSupported: this platform has no GPIO. It takes the Linux
// NewPin's parameter, so code that opens a pin builds here and learns at run time.
func NewPin(pinNum int) (*stubPin, error) {
	return nil, ErrNotSupported
}

func (p *stubPin) Get() bool { return false }

func (p *stubPin) Set(value bool) {}

func (p *stubPin) High() {}

func (p *stubPin) Low() {}

func (p *stubPin) SetInterrupt(change PinChange, callback func(Pin)) error {
	return ErrNotSupported
}
