//go:build !tinygo && !linux

package devices

import (
	"errors"
	"testing"
)

// The stub bus reports what every other stub reports: ErrNotSupported, which a caller matches with errors.Is.
func TestStubSPIReportsNotSupported(t *testing.T) {
	var b StubSPI
	if err := b.Tx([]byte{1}, nil); !errors.Is(err, ErrNotSupported) {
		t.Errorf("Tx = %v, want ErrNotSupported", err)
	}
	if v, err := b.Transfer(1); !errors.Is(err, ErrNotSupported) || v != 0 {
		t.Errorf("Transfer = %d, %v, want 0, ErrNotSupported", v, err)
	}
}
