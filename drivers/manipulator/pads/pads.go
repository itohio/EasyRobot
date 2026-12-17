// Package pads turns the host's servo config, which names pads, into the motors the firmware drives. It holds no machine
// types, so the host can test it.
package pads

import (
	"errors"
	"fmt"

	types "github.com/itohio/EasyRobot/types/control"
	"github.com/itohio/EasyRobot/x/devices/servo"
	"github.com/itohio/EasyRobot/x/devices/xiao"
)

// ErrNoPad is returned for a servo config that names no pad.
var ErrNoPad = errors.New("pads: servo config names no pad")

// Motors resolves each config's pad through table and carries its pulse range over. One config that names no pad, or a pad
// the table lacks, refuses the whole list: a half-applied arm is worse than none. The deprecated raw Pin is never used; a
// config that sets only it is the old host, and is refused so that its pin is not driven on the wrong pad.
func Motors(table xiao.PadMap, configs []*types.ServoMotorConfig) ([]servo.Motor, error) {
	motors := make([]servo.Motor, len(configs))
	for i, c := range configs {
		if c.Pad == "" {
			return nil, fmt.Errorf("motor %d: raw pin %d and no pad (name the pad, for example D8): %w", i, c.Pin, ErrNoPad)
		}
		pin, err := table.Lookup(c.Pad)
		if err != nil {
			return nil, fmt.Errorf("motor %d, pad %q: %w", i, c.Pad, err)
		}
		motors[i] = servo.NewMotorConfig(servo.WithPin(pin), servo.WithMicroseconds(c.MinUs, c.MaxUs, c.DefaultUs, c.MaxAngle))
	}
	return motors, nil
}
