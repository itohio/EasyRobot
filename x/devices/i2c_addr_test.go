package devices

import (
	"errors"
	"testing"
)

// validate7BitAddr accepts the 7-bit addresses 0x00..0x7F, reserved ones included (the bus decides what a
// reserved address means), and rejects everything wider with ErrInvalidValue.
func TestValidate7BitAddr(t *testing.T) {
	for addr := uint16(0); addr <= 0x7F; addr++ {
		if err := validate7BitAddr(addr); err != nil {
			t.Errorf("validate7BitAddr(%#x) = %v, want nil", addr, err)
		}
	}
	for _, addr := range []uint16{0x80, 0xFF, 0x100, 0x150, 0x3FF, 0x8000, 0xFFFF} {
		if err := validate7BitAddr(addr); !errors.Is(err, ErrInvalidValue) {
			t.Errorf("validate7BitAddr(%#x) = %v, want ErrInvalidValue", addr, err)
		}
	}
}
