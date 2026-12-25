package esp32i2s

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/i2s"
)

// Chip says which ESP the port runs on, for the two numbers that differ: the signal the I2S block's master clock leaves on, and how many pins
// the GPIO matrix has. The build tags give it (mclk_esp32s3.go, mclk_esp32c6.go).
type Chip uint8

const (
	// ChipNone is the zero Chip: no ESP chip is known, and NewMCLKOut returns an error wrapping devices.ErrInvalidValue
	// for it.
	ChipNone Chip = iota
	// ChipS3 is the ESP32-S3: its master clock signal is SignalMCLKOutS3 and its GPIO matrix has 49 pins (GPIO0 to
	// GPIO48). The file mclk_esp32s3.go sets thisChip to it.
	ChipS3
	// ChipC6 is the ESP32-C6: its master clock signal is SignalMCLKOutC6 and its GPIO matrix has 31 pins (GPIO0 to
	// GPIO30). The file mclk_esp32c6.go sets thisChip to it.
	ChipC6
)

// The I2S block's master clock output as a GPIO matrix signal, from ESP-IDF at commit a2c3a03446a23e173a92424d38a70934b5f6e9e5:
// components/soc/esp32s3/include/soc/gpio_sig_map.h:53 "I2S0_MCLK_OUT_IDX 23" and components/soc/esp32c6/include/soc/gpio_sig_map.h:29
// "I2S_MCLK_OUT_IDX 12". It is the clock TinyGo's I2S runs at 256 fs and divides BCK and WS from (machine_esp32xx_i2s.go:87,248,290), so a pad
// carrying it is locked to them.
const (
	SignalMCLKOutS3 = 23
	SignalMCLKOutC6 = 12
)

// outSelBase is the offset of FUNC0_OUT_SEL_CFG in the GPIO block, the same on both chips (device/esp esp32s3.go:13164, esp32c6.go:11740); pin n's
// register is four bytes per pin above it. Pins is how many there are: GPIO0 to GPIO48 on the S3, GPIO0 to GPIO30 on the C6 (TinyGo's Pin constants).
const outSelBase = 0x554

func (c Chip) signal() (sig uint32, pins uint8, ok bool) {
	switch c {
	case ChipS3:
		return SignalMCLKOutS3, 49, true
	case ChipC6:
		return SignalMCLKOutC6, 31, true
	}
	return 0, 0, false
}

// matrix is the one thing the chip does for MCLKOut: make the pin an output, then write v to the GPIO block register at offset reg. The write is
// in mclk_machine.go.
type matrix interface {
	Select(pin uint8, reg uintptr, v uint32)
}

// MCLKOut puts the I2S block's own master clock on a pin, so a chip that wants one (the PCM1802's SCKI) gets a clock locked to BCK and LRCK.
//
// It does that by writing the signal index to the pin's FUNCn_OUT_SEL_CFG register in the GPIO matrix, and nothing else. This is a deviation from
// TinyGo's API: TinyGo exports no way to route a signal to a pin (Pin.configure(config, signal) is unexported, machine_esp32s3.go:164 and
// machine_esp32c6.go:135), and its I2S refuses a master clock (machine_esp32xx_i2s.go:123, MainClockOutput). The write goes to one register per
// pin, GPIO.FUNC0_OUT_SEL_CFG + 4 x pin, after the pin is made an output with TinyGo's Pin.Configure (which sets the pad's IO_MUX function and
// output enable); it touches nothing in the I2S block. TinyGo does the same for its own signals, so a change to how it routes pins can break this
// silently: nothing here reads the pad back, and the host test pins the write that this code makes, not what TinyGo does. The ask that would remove the
// deviation is upstream support for MainClockOutput on the ESP.
type MCLKOut struct {
	m    matrix
	reg  uintptr
	sig  uint32
	pin  uint8
	done bool
}

// NewMCLKOut returns it by value (no allocation), and is the master clock output for pin on chip, written through m (mclk_machine.go for the real chip). It refuses no pin, a chip with no
// table entry, and a pin the chip does not have, which would write past the register array.
func NewMCLKOut(m matrix, chip Chip, pin i2s.Pin) (MCLKOut, error) {
	sig, pins, ok := chip.signal()
	if !ok {
		return MCLKOut{}, fmt.Errorf("esp32i2s: chip %d has no master clock signal in the table: %w", chip, devices.ErrInvalidValue)
	}
	if pin == i2s.NoPin {
		return MCLKOut{}, fmt.Errorf("esp32i2s: no master clock pin: %w", devices.ErrInvalidValue)
	}
	if uint8(pin) >= pins {
		return MCLKOut{}, fmt.Errorf("esp32i2s: pin %d on a chip with %d: %w", pin, pins, devices.ErrInvalidValue)
	}
	return MCLKOut{m: m, reg: outSelBase + 4*uintptr(pin), sig: sig, pin: uint8(pin)}, nil
}

// Route makes the pin an output and writes the signal index once. Calling it again does nothing.
func (o *MCLKOut) Route() {
	if o.done {
		return
	}
	o.m.Select(o.pin, o.reg, o.sig)
	o.done = true
}
