package thrusters

import (
	"errors"

	"github.com/itohio/EasyRobot/x/math/mat"
	"github.com/itohio/EasyRobot/x/math/vec"
)

var (
	// ErrInvalidMass is returned for a body mass of 0 or less.
	ErrInvalidMass = errors.New("thrusters: body mass must be positive")
	// ErrInvalidInertia is returned when the body's inertia matrix is singular: its determinant is within
	// mat.SingularityTolerance of 0, or it cannot be inverted.
	ErrInvalidInertia = errors.New("thrusters: inertia matrix is singular")
	// ErrMismatchedInput is declared for a thruster and command count mismatch; nothing in this package returns it.
	ErrMismatchedInput = errors.New("thrusters: thruster and command counts do not match")
	// ErrInfeasible is returned when there are no thrusters, when the allocation cannot be solved, or when the desired
	// wrench cannot be met within the thruster limits (a command saturates, or the achieved wrench differs from the
	// desired one).
	ErrInfeasible = errors.New("thrusters: desired wrench infeasible under limits")
	// ErrCommandLimit is returned when a command lies outside its thruster's ThrustLimit or TorqueLimit.
	ErrCommandLimit = errors.New("thrusters: command violates thruster limits")
)

// Range is a closed interval from Min to Max, used for the thrust and torque limits.
type Range struct {
	Min float32
	Max float32
}

// Clamp returns v limited to [Min, Max]. It does not check that Min is not above Max, and a NaN is returned unchanged.
func (r Range) Clamp(v float32) float32 {
	if v < r.Min {
		return r.Min
	}
	if v > r.Max {
		return r.Max
	}
	return v
}

// Contains reports whether v is within [Min, Max], the ends included; it is false for a NaN.
func (r Range) Contains(v float32) bool {
	return v >= r.Min && v <= r.Max
}

// Thruster is one thruster: its Position relative to the point the body's inertia is about, the Direction a positive
// thrust pushes the body (not normalised: the thrust scales it as given), the TorqueAxis of the reaction torque (the
// torque command scales it), and the ThrustLimit and TorqueLimit it accepts.
type Thruster struct {
	Position    vec.Vector3D
	Direction   vec.Vector3D
	TorqueAxis  vec.Vector3D
	ThrustLimit Range
	TorqueLimit Range
}

// Command is what one thruster is told: a Thrust and a reaction Torque, each limited by the thruster's ranges.
type Command struct {
	Thrust float32
	Torque float32
}

// ThrusterCommand pairs a Thruster with the Command it is given.
type ThrusterCommand struct {
	Thruster Thruster
	Command  Command
}

// Body is the rigid body the thrusters push: its Mass, which must be positive, and its Inertia matrix, which must not
// be singular.
type Body struct {
	Mass    float32
	Inertia mat.Matrix3x3
}

// BodyState is a total force and torque on the body and the linear and angular accelerations they cause (force over
// mass; inverse inertia times torque).
type BodyState struct {
	Force        vec.Vector3D
	Torque       vec.Vector3D
	LinearAccel  vec.Vector3D
	AngularAccel vec.Vector3D
}
