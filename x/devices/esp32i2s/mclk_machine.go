//go:build esp32s3 || esp32c6

package esp32i2s

import (
	"machine"
	"unsafe"

	"device/esp"
	"runtime/volatile"
)

// The GPIO block offset mclk.go uses is the SVD's: this fails to compile if TinyGo's register file moves it.
var _ = [1]struct{}{}[unsafe.Offsetof(esp.GPIO_Type{}.FUNC0_OUT_SEL_CFG)^outSelBase]

// gpioMatrix is MCLKOut's matrix on the real chip.
type gpioMatrix struct{}

func (gpioMatrix) Select(pin uint8, reg uintptr, v uint32) {
	machine.Pin(pin).Configure(machine.PinConfig{Mode: machine.PinOutput})
	(*volatile.Register32)(unsafe.Add(unsafe.Pointer(esp.GPIO), reg)).Set(v)
}
