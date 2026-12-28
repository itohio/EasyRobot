//go:build !tinygo && !linux

package devices

// StubSPI is a stub implementation that returns errors.
// This allows code to compile on platforms without SPI support.
type StubSPI struct{}

// NewSPI reports ErrNotSupported: this platform has no SPI. It takes the Linux
// NewSPI's parameter, so code that opens a bus builds here and learns at run time.
func NewSPI(device string) (*StubSPI, error) {
	return nil, ErrNotSupported
}

// Tx reports ErrNotSupported.
func (b *StubSPI) Tx(w, r []byte) error {
	return ErrNotSupported
}

// Transfer reports ErrNotSupported.
func (b *StubSPI) Transfer(byteVal byte) (byte, error) {
	return 0, ErrNotSupported
}

// NewSPIWithConfig reports ErrNotSupported: this platform has no SPI. It takes the Linux NewSPIWithConfig's
// parameters, so code that opens a configured bus builds here and learns at run time.
func NewSPIWithConfig(device string, config SPIConfig) (*StubSPI, error) {
	return nil, ErrNotSupported
}
