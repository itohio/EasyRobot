//go:build !tinygo && linux

package devices

import (
	"errors"
	"testing"
)

// Tx refuses an address wider than 7 bits before it touches the descriptor: the bus here has none, so the
// ioctl would fail with a bad file descriptor instead. Without the check 0x150 was cut to 0x50 and talked to that device.
func TestLinuxI2CTxRejectsWideAddress(t *testing.T) {
	for _, addr := range []uint16{0x80, 0x150, 0xFFFF} {
		b := &LinuxI2C{}
		err := b.Tx(addr, []byte{1}, make([]byte, 1))
		if !errors.Is(err, ErrInvalidValue) {
			t.Errorf("Tx(%#x) = %v, want ErrInvalidValue", addr, err)
		}
		if b.addr != 0 {
			t.Errorf("Tx(%#x) set the bus address to %#x", addr, b.addr)
		}
	}
}
