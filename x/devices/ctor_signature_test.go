//go:build !tinygo

package devices

import "testing"

// agreePin and agreeSPI compile only for a constructor that takes the same parameter and returns a value and an error.
// The Linux constructors are the contract: NewPin(pinNum int) (*LinuxPin, error) and NewSPI(device string)
// (*LinuxSPI, error) and NewSPIWithConfig(device string, config SPIConfig) (*LinuxSPI, error). The stub constructors must take the same parameters, so that code written for one platform builds on
// every other and reports ErrNotSupported at run time, as NewSerial already does.
func agreePin[P any](f func(int) (P, error)) {}

func agreeSPI[S any](f func(string) (S, error)) {}

func agreeSPIWithConfig[S any](f func(string, SPIConfig) (S, error)) {}

func TestPlatformConstructorsAgree(t *testing.T) {
	agreePin(NewPin)
	agreeSPI(NewSPI)
	agreeSPIWithConfig(NewSPIWithConfig)
}
