// Package limits turns the host's per-joint Motion constraints into the motion profiles the firmware runs. It holds no
// machine types, so the host can test it.
package limits

import (
	"errors"

	types "github.com/itohio/EasyRobot/types/control"
	vaj "github.com/itohio/EasyRobot/x/math/control/motion"
)

// The limits a joint runs with when the host sends none: what the firmware used before it read the host's Motion.
const (
	// DefaultSpeed is the joint speed limit, in degrees per second.
	DefaultSpeed float32 = 100
	// DefaultAcceleration is the joint acceleration limit, in degrees per second squared.
	DefaultAcceleration float32 = 100
	// DefaultJerk is the joint jerk limit, in degrees per second cubed.
	DefaultJerk float32 = 100
)

// ErrBadLimit is returned for a limit the profile cannot take.
var ErrBadLimit = errors.New("limits: bad motion limit")

// ErrCount is returned when the host sends limits for some other number of joints than the arm has.
var ErrCount = errors.New("limits: motion limits do not match the joints")

// Profiles returns one profile per joint. Stub: not implemented yet.
func Profiles(motion []*types.Constraints, joints int) ([]vaj.VAJ1D, error) {
	return nil, nil
}
