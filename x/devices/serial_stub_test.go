//go:build !tinygo && !linux && !windows

package devices

import (
	"errors"
	"testing"
)

// A platform without a serial driver still compiles the programs that open a
// port; they get ErrNotSupported at run time, not a build failure.
func TestSerialStubReportsNotSupported(t *testing.T) {
	ports, err := ListSerialPorts()
	if !errors.Is(err, ErrNotSupported) || ports != nil {
		t.Errorf("ListSerialPorts = %v, %v; want nil, ErrNotSupported", ports, err)
	}
	s, err := NewSerialWithConfig("/dev/none", DefaultSerialConfig())
	if !errors.Is(err, ErrNotSupported) || s != nil {
		t.Errorf("NewSerialWithConfig = %v, %v; want nil, ErrNotSupported", s, err)
	}
	s, err = NewSerial("/dev/none")
	if !errors.Is(err, ErrNotSupported) || s != nil {
		t.Errorf("NewSerial = %v, %v; want nil, ErrNotSupported", s, err)
	}
	var serial Serial = &StubSerial{}
	if n, err := serial.Write([]byte{1}); n != 0 || !errors.Is(err, ErrNotSupported) {
		t.Errorf("Write = %d, %v", n, err)
	}
	if n, err := serial.Read(make([]byte, 1)); n != 0 || !errors.Is(err, ErrNotSupported) {
		t.Errorf("Read = %d, %v", n, err)
	}
	if serial.Buffered() != 0 {
		t.Error("Buffered != 0")
	}
	if err := (&StubSerial{}).Close(); err != nil {
		t.Errorf("Close = %v", err)
	}
}
