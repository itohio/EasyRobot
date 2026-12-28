//go:build !tinygo && linux

package devices

import "testing"

// Linux i2c-dev is controller mode only. LinuxI2C used to carry Listen, WaitForEvent and Reply that only returned
// ErrNotSupported, so it passed for an I2CTarget and a caller found out at run time. It is an I2C and not an I2CTarget.
func TestLinuxI2CIsNotAnI2CTarget(t *testing.T) {
	var bus any = &LinuxI2C{}
	if _, ok := bus.(I2CTarget); ok {
		t.Error("*LinuxI2C implements I2CTarget; it has no target mode")
	}
	if _, ok := bus.(I2C); !ok {
		t.Error("*LinuxI2C does not implement I2C")
	}
}
