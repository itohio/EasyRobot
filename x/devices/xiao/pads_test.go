package xiao

import (
	"errors"
	"testing"
)

// The expected pins are TinyGo 0.43.0's own: board_xiao.go:12-22 with board_atsamd21.go (PAnn = nn, PBnn = 32+nn), and
// board_xiao-rp2040.go:12-22 (Dn = GPIOnn).
var wantPads = []struct {
	name           string
	samd21, rp2040 uint32
}{
	{"D0", 2, 26},
	{"D1", 4, 27},
	{"D2", 10, 28},
	{"D3", 11, 29},
	{"D4", 8, 6},
	{"D5", 9, 7},
	{"D6", 40, 0},
	{"D7", 41, 1},
	{"D8", 7, 2},
	{"D9", 5, 4},
	{"D10", 6, 3},
}

func TestEveryPadMapsToTheBoardsChipPin(t *testing.T) {
	for _, w := range wantPads {
		if got, err := PadsSAMD21.Lookup(w.name); err != nil || got != w.samd21 {
			t.Errorf("SAMD21 %s = %d, %v, want %d", w.name, got, err, w.samd21)
		}
		if got, err := PadsRP2040.Lookup(w.name); err != nil || got != w.rp2040 {
			t.Errorf("RP2040 %s = %d, %v, want %d", w.name, got, err, w.rp2040)
		}
	}
}

func TestTheTablesHoldExactlyThePadsAndNoPinTwice(t *testing.T) {
	for name, m := range map[string]PadMap{"SAMD21": PadsSAMD21, "RP2040": PadsRP2040} {
		if len(m) != len(wantPads) {
			t.Errorf("%s holds %d pads, want %d", name, len(m), len(wantPads))
		}
		seen := map[uint32]string{}
		for _, p := range m {
			if other, ok := seen[p.Pin]; ok {
				t.Errorf("%s: pads %s and %s share pin %d", name, other, p.Name, p.Pin)
			}
			seen[p.Pin] = p.Name
		}
	}
}

func TestLookupRefusesWhatIsNotAPadName(t *testing.T) {
	for _, name := range []string{"", "D11", "d8", "8", "D08", " D8", "PA07", "GPIO2"} {
		for board, m := range map[string]PadMap{"SAMD21": PadsSAMD21, "RP2040": PadsRP2040} {
			if _, err := m.Lookup(name); !errors.Is(err, ErrUnknownPad) {
				t.Errorf("%s Lookup(%q) error = %v, want ErrUnknownPad", board, name, err)
			}
		}
	}
}
