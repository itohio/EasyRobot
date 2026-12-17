package xiao

import "errors"

// ErrUnknownPad is returned for a pad name a board's table does not hold.
var ErrUnknownPad = errors.New("xiao: unknown pad")

// Pad is one numbered pad of a XIAO board and the chip pin behind it.
type Pad struct {
	Name string // the silk-screen name, "D0".."D10"
	Pin  uint32 // the target's machine.Pin value
}

// PadMap is a board's pad → chip-pin table.
type PadMap []Pad

// PadsSAMD21 is the XIAO SAMD21's table.
var PadsSAMD21 = PadMap{}

// PadsRP2040 is the XIAO RP2040's table.
var PadsRP2040 = PadMap{}

// Lookup returns the chip pin behind a pad name.
func (m PadMap) Lookup(name string) (uint32, error) {
	return 0, ErrUnknownPad
}
