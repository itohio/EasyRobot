//go:build !tinygo && !linux

package devices

import (
	"errors"
	"testing"
)

// A platform without GPIO or SPI builds the programs that open them; they get ErrNotSupported and no device when they run.
func TestStubConstructorsReportNotSupported(t *testing.T) {
	p, err := NewPin(7)
	if !errors.Is(err, ErrNotSupported) || p != nil {
		t.Errorf("NewPin = %v, %v; want nil, ErrNotSupported", p, err)
	}
	s, err := NewSPI("/dev/spidev0.0")
	if !errors.Is(err, ErrNotSupported) || s != nil {
		t.Errorf("NewSPI = %v, %v; want nil, ErrNotSupported", s, err)
	}
	s, err = NewSPIWithConfig("/dev/spidev0.0", DefaultSPIConfig())
	if !errors.Is(err, ErrNotSupported) || s != nil {
		t.Errorf("NewSPIWithConfig = %v, %v; want nil, ErrNotSupported", s, err)
	}
}
