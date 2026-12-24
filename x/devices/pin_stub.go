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
// reports ErrNotSupported, so host code can hold it where a Pin is wanted.
type stubPin struct {
	num uint8
}

var _ Pin = (*stubPin)(nil)

// NewPin creates a stub Pin that conforms to the Pin interface.
func NewPin(num uint8) *stubPin {
	return &stubPin{num: num}
}

func (p *stubPin) Get() bool { return false }

func (p *stubPin) Set(value bool) {}

func (p *stubPin) High() {}

func (p *stubPin) Low() {}

func (p *stubPin) SetInterrupt(change PinChange, callback func(Pin)) error {
	return ErrNotSupported
}
