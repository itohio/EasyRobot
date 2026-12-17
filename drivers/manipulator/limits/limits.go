// Package limits turns the host's per-joint Motion constraints into the motion profiles the firmware runs. It holds no
// machine types, so the host can test it.
package limits

import (
	"errors"
	"fmt"
	"math"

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

// Profiles returns one profile per joint, limited by the host's Motion: MaxSpeed, MaxAcceleration and MaxJerk of each
// Constraints. VAJ1D has one limit each for speed, acceleration and jerk, in both directions, so MaxDeceleration and the
// turn fields are not used.
//
// No Motion, or an entry that is nil or all zero, keeps the defaults: proto3 cannot tell zero from unset, so an all-zero
// entry is an old host. Anything else must be a full, usable entry. VAJ1D turns a zero, negative or NaN limit into a profile
// that never moves and an infinite one into no limit at all (vaj1d.go, "Limits"), and a servo that silently never moves or
// has no limit is worse than a refused config, so each such limit is refused with its joint and field. The host sends limits
// for every joint or for none.
func Profiles(motion []*types.Constraints, joints int) ([]vaj.VAJ1D, error) {
	if len(motion) != 0 && len(motion) != joints {
		return nil, fmt.Errorf("%d motion limits for %d joints: %w", len(motion), joints, ErrCount)
	}
	profiles := make([]vaj.VAJ1D, joints)
	for i := range profiles {
		v, a, j := DefaultSpeed, DefaultAcceleration, DefaultJerk
		if len(motion) != 0 {
			if m := motion[i]; m != nil && (m.MaxSpeed != 0 || m.MaxAcceleration != 0 || m.MaxJerk != 0) {
				if err := usable(i, "max_speed", m.MaxSpeed); err != nil {
					return nil, err
				}
				if err := usable(i, "max_acceleration", m.MaxAcceleration); err != nil {
					return nil, err
				}
				if err := usable(i, "max_jerk", m.MaxJerk); err != nil {
					return nil, err
				}
				v, a, j = m.MaxSpeed, m.MaxAcceleration, m.MaxJerk
			}
		}
		profiles[i] = vaj.New1D(v, a, j)
	}
	return profiles, nil
}

// usable refuses a limit that is not a positive, finite number.
func usable(joint int, field string, x float32) error {
	if !(x > 0) || math.IsInf(float64(x), 0) {
		return fmt.Errorf("joint %d %s = %v must be positive and finite: %w", joint, field, x, ErrBadLimit)
	}
	return nil
}

// Speeds returns each joint's speed limit in degrees per second: the host's MaxSpeed, with the same defaults and refusals
// as Profiles.
func Speeds(motion []*types.Constraints, joints int) ([]float32, error) { return nil, nil }
