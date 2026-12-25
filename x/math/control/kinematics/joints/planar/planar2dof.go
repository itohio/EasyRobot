package planar

import (
	"fmt"

	"github.com/chewxy/math32"
	kintypes "github.com/itohio/EasyRobot/x/math/control/kinematics/types"
	"github.com/itohio/EasyRobot/x/math/mat"
	mattype "github.com/itohio/EasyRobot/x/math/mat/types"
)

const planarEffectorSize = 6

var _ kintypes.Bidirectional = (*p2d)(nil)

type p2d struct {
	c            [2]Config
	params       [2]float32
	pos          [planarEffectorSize]float32
	dimensions   kintypes.Dimensions
	capabilities kintypes.Capabilities
}

// New2DOF builds a yaw + pitch arm. Every Config must Validate; errors wrap
// kintypes.ErrInvalidConfig.
func New2DOF(cfg [2]Config) (*p2d, error) {
	for i := range cfg {
		if err := cfg[i].Validate(); err != nil {
			return nil, fmt.Errorf("planar: joint %d: %w", i, err)
		}
	}
	return &p2d{
		c: cfg,
		dimensions: kintypes.Dimensions{
			StateRows:    2,
			StateCols:    1,
			ControlSize:  2,
			ActuatorSize: 2,
		},
		capabilities: kintypes.Capabilities{
			Holonomic:        true,
			SupportsLateral:  true,
			SupportsVertical: true,
			ConstraintRank:   2,
		},
	}, nil
}

func (p *p2d) Dimensions() kintypes.Dimensions {
	return p.dimensions
}

func (p *p2d) Capabilities() kintypes.Capabilities {
	return p.capabilities
}

func (p *p2d) ConstraintSet() kintypes.Constraints {
	return kintypes.Constraints{}
}

// Forward reads the 2×1 joint column `[a0, a1]` and writes the effector
// `[x, y, z, roll, pitch, yaw]` (with unused orientation slots zeroed) into
// `destination`.
func (p *p2d) Forward(state mattype.Matrix, destination mattype.Matrix, controls mattype.Matrix) error {
	if err := ensureColumn(state, len(p.params)); err != nil {
		return err
	}
	if err := ensureColumn(destination, planarEffectorSize); err != nil {
		return err
	}

	stateView := column(state)
	for i := range p.params {
		p.params[i] = stateView[i][0]
	}

	a0 := p.c[0].Limit(p.params[0])
	a1 := p.c[1].Limit(p.params[1])
	p.params[0] = a0
	p.params[1] = a1

	l0 := p.c[0].Length
	l1 := p.c[1].Length

	x := l0 + l1*math32.Cos(a1)
	z := l1 * math32.Sin(a1)

	p.pos[0] = x * math32.Cos(a0)
	p.pos[1] = x * math32.Sin(a0)
	p.pos[2] = z
	p.pos[3] = 0
	p.pos[4] = a1
	p.pos[5] = a0

	destView := column(destination)
	for i := 0; i < planarEffectorSize; i++ {
		destView[i][0] = p.pos[i]
	}
	return nil
}

// Backward consumes a desired effector column `[x, y, z, …]` where only
// positions are used and writes joint angles into the 2×1 `controls` column.
//
// The reachable targets are the surface at distance l1 from the pivot, a point
// l0 from the yaw axis: (ρ − l0)² + z² = l1², with ρ the signed distance from
// the axis. Two candidates are tried in order: the yaw towards the target
// (ρ > 0), then the yaw turned by π with the foot behind the axis (ρ < 0). Angles
// are wrapped into the limits mod 2π; the first in-limit candidate is exact and
// returns nil. Otherwise `controls` still receives a best-effort, in-limit
// solution and the error is kintypes.ErrUnreachable (the target is off the
// surface: the arm is aimed at it, yaw towards the target) or
// kintypes.ErrJointLimit (on the surface but only past a limit: the candidate
// with the least violation, clamped). A NaN/Inf target returns
// kintypes.ErrNonFinite with `controls` untouched. `state`, if given, must be
// 2×1; it is not needed by the analytic solution.
func (p *p2d) Backward(state mattype.Matrix, destination mattype.Matrix, controls mattype.Matrix) error {
	if err := ensureColumn(destination, planarEffectorSize); err != nil {
		return err
	}
	if err := ensureColumn(controls, len(p.params)); err != nil {
		return err
	}
	if state != nil {
		if err := ensureColumn(state, len(p.params)); err != nil {
			return err
		}
	}

	destView := column(destination)
	x := destView[0][0]
	y := destView[1][0]
	z := destView[2][0]
	for _, v := range [3]float32{x, y, z} {
		if math32.IsNaN(v) || math32.IsInf(v, 0) {
			return kintypes.ErrNonFinite
		}
	}

	err := p.solve(x, y, z)

	controlsView := column(controls)
	for i := range p.params {
		controlsView[i][0] = p.params[i]
	}

	return err
}

// solve writes the solution (or best effort) into p.params.
func (p *p2d) solve(x, y, z float32) error {
	l0, l1 := p.c[0].Length, p.c[1].Length
	tol := reachTol * l1

	yaw := math32.Atan2(y, x)
	// y*y + x*x, not x*x + y*y: on arm64 the compiler fuses the sum into a multiply-add and the operand order decides the
	// last bit of rho, so this order keeps the controls the bits the previous solver gave.
	rho := math32.Sqrt(y*y + x*x)

	var best [2]float32
	bestViolation := float32(-1)
	for dir := range 2 {
		a0, s := yaw, rho
		if dir == 1 {
			a0, s = yaw+math32.Pi, -rho // foot behind the yaw axis
		}
		xp := s - l0
		if math32.Abs(math32.Sqrt(xp*xp+z*z)-l1) > tol {
			continue
		}
		w0, v0 := p.c[0].wrap(a0)
		w1, v1 := p.c[1].wrap(math32.Atan2(z, xp))
		if v0+v1 == 0 {
			p.params = [2]float32{w0, w1}
			return nil
		}
		if bestViolation < 0 || v0+v1 < bestViolation {
			best, bestViolation = [2]float32{w0, w1}, v0+v1
		}
	}
	if bestViolation >= 0 {
		p.params = best
		return kintypes.ErrJointLimit
	}

	// Off the surface: aim at the target, yaw towards it.
	w0, _ := p.c[0].wrap(yaw)
	w1, _ := p.c[1].wrap(math32.Atan2(z, rho-l0))
	p.params = [2]float32{w0, w1}
	return kintypes.ErrUnreachable
}

// column returns a row view of m without copying when m is already a
// mat.Matrix (Matrix.View allocates).
func column(m mattype.Matrix) mat.Matrix {
	if v, ok := m.(mat.Matrix); ok {
		return v
	}
	return m.View().(mat.Matrix)
}

func ensureColumn(m mattype.Matrix, rows int) error {
	if m == nil {
		return kintypes.ErrInvalidDimensions
	}
	if m.Rows() != rows || m.Cols() < 1 {
		return kintypes.ErrInvalidDimensions
	}
	return nil
}
