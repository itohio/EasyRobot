package devices

// PinIn is the input half of a GPIO pin: a driver that only reads a line asks for a PinIn.
type PinIn interface {
	// Get returns the current pin state (high = true, low = false).
	Get() bool
}

// PinOut is the output half of a GPIO pin: a driver that only drives a line asks for a PinOut.
type PinOut interface {
	// Set sets the pin state (high = true, low = false).
	Set(value bool)

	// High sets the pin to high (true).
	High()

	// Low sets the pin to low (false).
	Low()
}

// Pin represents a GPIO pin: both halves, PinIn and PinOut, and the interrupt. It is implemented by machine.Pin in
// TinyGo (through TinyGoPin), and can be implemented by Linux GPIO drivers for Raspberry Pi.
// Configuration is done by concrete implementations, not through this interface.
type Pin interface {
	PinIn
	PinOut
	PinInterrupt
}

// PinInterrupt allows configuring an interrupt callback on a pin.
type PinInterrupt interface {
	// SetInterrupt sets up an interrupt on the pin for the selected change type.
	// The callback is called with the pin as its argument.
	SetInterrupt(change PinChange, callback func(Pin)) error
}
