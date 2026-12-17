package esp32i2s

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/i2s"
)

type write struct {
	pin uint8
	reg uintptr
	v   uint32
}

type fakeMatrix struct{ writes []write }

func (m *fakeMatrix) Select(pin uint8, reg uintptr, v uint32) {
	m.writes = append(m.writes, write{pin, reg, v})
}

// The exact register and value: GPIO.FUNC0_OUT_SEL_CFG is at 0x554 on both chips, four bytes a pin; the signal is IDF's.
func TestRouteWritesTheSignalToThePinsOutSelRegisterOnce(t *testing.T) {
	for _, tc := range []struct {
		name string
		chip Chip
		pin  i2s.Pin
		reg  uintptr
		v    uint32
	}{
		{"S3 pin 0", ChipS3, 0, 0x554, 23},
		{"S3 pin 8", ChipS3, 8, 0x554 + 8*4, 23},
		{"S3 pin 48", ChipS3, 48, 0x554 + 48*4, 23},
		{"C6 pin 0", ChipC6, 0, 0x554, 12},
		{"C6 pin 8", ChipC6, 8, 0x554 + 8*4, 12},
		{"C6 pin 30", ChipC6, 30, 0x554 + 30*4, 12},
	} {
		m := &fakeMatrix{}
		o, err := NewMCLKOut(m, tc.chip, tc.pin)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if len(m.writes) != 0 {
			t.Fatalf("%s: NewMCLKOut wrote: %v", tc.name, m.writes)
		}
		o.Route()
		o.Route()
		if len(m.writes) != 1 || m.writes[0] != (write{uint8(tc.pin), tc.reg, tc.v}) {
			t.Fatalf("%s: writes = %+v, want one write of %d to %#x", tc.name, m.writes, tc.v, tc.reg)
		}
	}
}

func TestMCLKOutRefusals(t *testing.T) {
	m := &fakeMatrix{}
	for _, tc := range []struct {
		name string
		chip Chip
		pin  i2s.Pin
	}{
		{"no pin", ChipS3, i2s.NoPin},
		{"no chip", ChipNone, 8},
		{"an unknown chip", Chip(9), 8},
		{"S3 pin 49", ChipS3, 49},
		{"C6 pin 31", ChipC6, 31},
	} {
		if _, err := NewMCLKOut(m, tc.chip, tc.pin); !errors.Is(err, devices.ErrInvalidValue) {
			t.Errorf("%s: err = %v, want ErrInvalidValue", tc.name, err)
		}
	}
	if len(m.writes) != 0 {
		t.Fatalf("a refused MCLKOut wrote: %v", m.writes)
	}
}
