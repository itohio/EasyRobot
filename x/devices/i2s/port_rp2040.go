//go:build rp2040

package i2s

// The RP2040's port is a Port as it is: this fails to compile if a method of it drifts from the interface.
var _ Port = (*RP2040)(nil)
