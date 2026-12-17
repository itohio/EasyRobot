package pads

import (
	"errors"
	"strings"
	"testing"

	types "github.com/itohio/EasyRobot/types/control"
	"github.com/itohio/EasyRobot/x/devices/servo"
	"github.com/itohio/EasyRobot/x/devices/xiao"
)

func servoOn(pad string, pin uint32) *types.ServoMotorConfig {
	return &types.ServoMotorConfig{Pad: pad, Pin: pin, MinUs: 600, MaxUs: 2400, DefaultUs: 1500, MaxAngle: 170}
}

// want is the motor a config on pin should become: the pin from the table, the pulse range from the config.
func want(pin uint32) servo.Motor {
	return servo.NewMotorConfig(servo.WithPin(pin), servo.WithMicroseconds(600, 2400, 1500, 170))
}

func TestPadsBecomeEachBoardsPins(t *testing.T) {
	cfg := []*types.ServoMotorConfig{servoOn("D8", 0), servoOn("D9", 0), servoOn("D10", 0)}
	for _, c := range []struct {
		board string
		table xiao.PadMap
		pins  [3]uint32
	}{
		{"SAMD21", xiao.PadsSAMD21, [3]uint32{7, 5, 6}},
		{"RP2040", xiao.PadsRP2040, [3]uint32{2, 4, 3}},
	} {
		got, err := Motors(c.table, cfg)
		if err != nil || len(got) != 3 {
			t.Fatalf("%s: %v, %d motors", c.board, err, len(got))
		}
		for i, pin := range c.pins {
			if got[i] != want(pin) {
				t.Errorf("%s motor %d = %+v, want %+v", c.board, i, got[i], want(pin))
			}
		}
	}
}

func TestARawPinWithNoPadIsRefusedWholeConfig(t *testing.T) {
	// Pin 9 is a valid chip pin on both boards; it must not be driven unnamed.
	got, err := Motors(xiao.PadsRP2040, []*types.ServoMotorConfig{servoOn("D8", 0), servoOn("", 9)})
	if !errors.Is(err, ErrNoPad) {
		t.Fatalf("error = %v, want ErrNoPad", err)
	}
	if !strings.Contains(err.Error(), "motor 1") || !strings.Contains(err.Error(), "pin 9") {
		t.Errorf("error %q does not name motor 1 and pin 9", err)
	}
	if got != nil {
		t.Errorf("a refused config returned %d motors, want none", len(got))
	}
}

func TestAnUnknownPadIsRefused(t *testing.T) {
	got, err := Motors(xiao.PadsSAMD21, []*types.ServoMotorConfig{servoOn("D11", 0)})
	if !errors.Is(err, xiao.ErrUnknownPad) || got != nil {
		t.Errorf("got %v, %v, want ErrUnknownPad and no motors", got, err)
	}
}

func TestANamedPadWinsOverTheDeprecatedPin(t *testing.T) {
	got, err := Motors(xiao.PadsRP2040, []*types.ServoMotorConfig{servoOn("D9", 9)})
	if err != nil || len(got) != 1 || got[0].Pin != 4 {
		t.Errorf("got %+v, %v, want pin 4 from pad D9", got, err)
	}
}
