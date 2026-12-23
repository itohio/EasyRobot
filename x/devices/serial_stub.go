//go:build !tinygo && !linux && !windows

package devices

// This platform has no serial driver. The functions below keep the programs
// that open a port building here; they report ErrNotSupported when run.

// StubSerial is the serial port of a platform without a serial driver. Its
// reads and writes fail with ErrNotSupported.
type StubSerial struct{}

var _ Serial = (*StubSerial)(nil)

// ListSerialPorts reports ErrNotSupported.
func ListSerialPorts() ([]string, error) { return nil, ErrNotSupported }

// NewSerial reports ErrNotSupported.
func NewSerial(device string) (*StubSerial, error) { return nil, ErrNotSupported }

// NewSerialWithConfig reports ErrNotSupported.
func NewSerialWithConfig(device string, config SerialConfig) (*StubSerial, error) {
	return nil, ErrNotSupported
}

// Read reports ErrNotSupported.
func (*StubSerial) Read([]byte) (int, error) { return 0, ErrNotSupported }

// Write reports ErrNotSupported.
func (*StubSerial) Write([]byte) (int, error) { return 0, ErrNotSupported }

// Buffered returns 0.
func (*StubSerial) Buffered() int { return 0 }

// Close does nothing.
func (*StubSerial) Close() error { return nil }
