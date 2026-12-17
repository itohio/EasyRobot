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

// PadsSAMD21 is the XIAO SAMD21's table: TinyGo 0.43.0 board_xiao.go:12-22 names each pad's port pin, and
// board_atsamd21.go gives the pin numbers (PAnn = nn, PBnn = 32+nn). The firmware file pads_samd21.go checks every entry
// against machine.D0..D10 at compile time.
var PadsSAMD21 = PadMap{
	{"D0", 2},  // PA02
	{"D1", 4},  // PA04
	{"D2", 10}, // PA10
	{"D3", 11}, // PA11
	{"D4", 8},  // PA08
	{"D5", 9},  // PA09
	{"D6", 40}, // PB08
	{"D7", 41}, // PB09
	{"D8", 7},  // PA07
	{"D9", 5},  // PA05
	{"D10", 6}, // PA06
}

// PadsRP2040 is the XIAO RP2040's table: TinyGo 0.43.0 board_xiao-rp2040.go:12-22 (Dn = GPIOnn; a machine.Pin is its GPIO
// number). pads_rp2040.go checks every entry against machine.D0..D10 at compile time.
var PadsRP2040 = PadMap{
	{"D0", 26},
	{"D1", 27},
	{"D2", 28},
	{"D3", 29},
	{"D4", 6},
	{"D5", 7},
	{"D6", 0},
	{"D7", 1},
	{"D8", 2},
	{"D9", 4},
	{"D10", 3},
}

// Lookup returns the chip pin behind a pad name.
func (m PadMap) Lookup(name string) (uint32, error) {
	for _, p := range m {
		if p.Name == name {
			return p.Pin, nil
		}
	}
	return 0, ErrUnknownPad
}
