package i2s

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/devices"
)

// lastPin is the highest GPIO number of the RP2040.
const lastPin = 29

// checkPin reports whether pin is a GPIO of the chip that the bit clock and the word clock (BCK and BCK+1) do not use.
func checkPin(bck, pin Pin) error {
	if pin > lastPin || pin == bck || pin == bck+1 {
		return fmt.Errorf("i2s: pin %d is not a free GPIO of the chip: %w", pin, devices.ErrInvalidValue)
	}
	return nil
}

// checkLine checks what the two kinds of line have in common: the data pin, the master clock and its pin.
func checkLine(bck, pin Pin, mclk int, mclkPin Pin) error {
	if err := checkPin(bck, pin); err != nil {
		return err
	}
	if mclk != 0 && mclk != MCLKRatio {
		return fmt.Errorf("i2s: master clock %d fs, the port makes %d fs or none: %w", mclk, MCLKRatio, devices.ErrNotSupported)
	}
	if mclk != 0 {
		if err := checkPin(bck, mclkPin); err != nil {
			return err
		}
		if mclkPin == pin {
			return fmt.Errorf("i2s: master clock on the data pin %d: %w", pin, devices.ErrInvalidValue)
		}
	}
	return nil
}

// resolveMCLK is the master clock pin the two lines ask for: NoPin when neither needs one. Two chips that both need it must have it on
// the same pin, and it is not the other line's data pin. The two data pins may be the same pin: the port then reads back what it sends.
func resolveMCLK(rx RXLine, tx TXLine) (Pin, error) {
	pin := NoPin
	for _, l := range [...]struct {
		ratio int
		pin   Pin
	}{{rx.MCLK, rx.MCLKPin}, {tx.MCLK, tx.MCLKPin}} {
		if l.ratio == 0 {
			continue
		}
		if pin != NoPin && pin != l.pin {
			return NoPin, fmt.Errorf("i2s: the two chips want the master clock on pins %d and %d: %w", pin, l.pin, devices.ErrInvalidValue)
		}
		pin = l.pin
	}
	if pin != NoPin && (pin == rx.Pin || pin == tx.Pin) {
		return NoPin, fmt.Errorf("i2s: master clock pin %d is also a data pin: %w", pin, devices.ErrInvalidValue)
	}
	return pin, nil
}
