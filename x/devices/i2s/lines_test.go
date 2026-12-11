package i2s

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
)

func TestCheckLinePins(t *testing.T) {
	const bck = 10 // LRCK is 11
	for _, c := range []struct {
		name    string
		pin     Pin
		mclk    int
		mclkPin Pin
		err     error
	}{
		{"data pin", 13, 0, NoPin, nil},
		{"data pin and master clock", 13, MCLKRatio, 14, nil},
		{"the bit clock pin", 10, 0, NoPin, devices.ErrInvalidValue},
		{"the word clock pin", 11, 0, NoPin, devices.ErrInvalidValue},
		{"not a GPIO", 30, 0, NoPin, devices.ErrInvalidValue},
		{"no pin", NoPin, 0, NoPin, devices.ErrInvalidValue},
		{"a master clock ratio the port cannot make", 13, 384, 14, devices.ErrNotSupported},
		{"a master clock with no pin", 13, MCLKRatio, NoPin, devices.ErrInvalidValue},
		{"a master clock on the word clock pin", 13, MCLKRatio, 11, devices.ErrInvalidValue},
		{"a master clock on the data pin", 13, MCLKRatio, 13, devices.ErrInvalidValue},
		{"an unused master clock pin is not checked", 13, 0, 99, nil},
	} {
		err := checkLine(bck, c.pin, c.mclk, c.mclkPin)
		if !errors.Is(err, c.err) || (c.err == nil) != (err == nil) {
			t.Errorf("%s: %v, want %v", c.name, err, c.err)
		}
	}
}

func TestResolveMCLK(t *testing.T) {
	rx := RXLine{Pin: 13, MCLK: MCLKRatio, MCLKPin: 14}
	tx := TXLine{Pin: 12}
	if pin, err := resolveMCLK(rx, tx); err != nil || pin != 14 {
		t.Errorf("the receiver asks: pin %d err %v, want 14", pin, err)
	}
	if pin, err := resolveMCLK(RXLine{Pin: 13}, tx); err != nil || pin != NoPin {
		t.Errorf("nobody asks: pin %d err %v, want none", pin, err)
	}
	// two chips on the same master clock pin are fine; on two pins, not
	if pin, err := resolveMCLK(rx, TXLine{Pin: 12, MCLK: MCLKRatio, MCLKPin: 14}); err != nil || pin != 14 {
		t.Errorf("both on pin 14: pin %d err %v", pin, err)
	}
	if _, err := resolveMCLK(rx, TXLine{Pin: 12, MCLK: MCLKRatio, MCLKPin: 15}); !errors.Is(err, devices.ErrInvalidValue) {
		t.Errorf("two pins: %v, want ErrInvalidValue", err)
	}
	// the master clock pin is not the other chip's data pin
	if _, err := resolveMCLK(rx, TXLine{Pin: 14}); !errors.Is(err, devices.ErrInvalidValue) {
		t.Errorf("master clock on the transmit data pin: %v, want ErrInvalidValue", err)
	}
	// the digital loop: both data pins the same, no error
	if _, err := resolveMCLK(RXLine{Pin: 13}, TXLine{Pin: 13}); err != nil {
		t.Errorf("shared data pin: %v", err)
	}
}
