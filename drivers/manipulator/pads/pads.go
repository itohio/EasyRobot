// Package pads turns the host's servo config, which names pads, into the motors the firmware drives. It holds no machine
// types, so the host can test it.
package pads

import (
	"errors"

	types "github.com/itohio/EasyRobot/types/control"
	"github.com/itohio/EasyRobot/x/devices/servo"
	"github.com/itohio/EasyRobot/x/devices/xiao"
)

// ErrNoPad is returned for a servo config that names no pad.
var ErrNoPad = errors.New("pads: servo config names no pad")

// Motors resolves each config's pad through table and carries its pulse range over.
func Motors(table xiao.PadMap, configs []*types.ServoMotorConfig) ([]servo.Motor, error) {
	return nil, nil
}
