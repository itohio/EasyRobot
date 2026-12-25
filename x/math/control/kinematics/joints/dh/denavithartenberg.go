package dh

import (
	"fmt"

	"github.com/chewxy/math32"
	kintypes "github.com/itohio/EasyRobot/x/math/control/kinematics/types"
	"github.com/itohio/EasyRobot/x/math/mat"
	mattype "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/vec"
)

const effectorSize = 7

// Solver tuning. λ and linear step caps scale with the chain size (sum of
// link offsets), so the solver behaves the same in metres or millimetres.
const (
	lambdaInit     = 1e-2     // initial damping, × chain scale
	lambdaMin      = 3e-3     // damping floor, × chain scale: singular values σ ≪ λmin·scale are damped (relative σ cutoff)
	lambdaMax      = 1e2      // damping ceiling, × chain scale: steps become negligible, the solve has stalled
	lambdaDown     = 0.25     // λ factor after an accepted step
	lambdaUp       = 4        // λ factor after a rejected step
	maxAngleStep   = 0.35     // rad per iteration for θ/α joints
	maxLinearStep  = 0.1      // × chain scale per iteration for r/d joints
	maxTargetStep  = 0.2      // × chain scale: Cartesian error used per step is clamped to this length
	crawlWindow    = 8        // iterations per progress check while a joint is blocked
	crawlRatio     = 0.81     // residual² ratio over a window above which a blocked solve counts as stalled (< 10 % distance gain)
	liftIterations = 30       // extra iterations with limits lifted to classify a blocked failure
	liftGain       = 1.0 / 16 // residual² ratio (4× closer) lifting the limits must reach to report ErrJointLimit
	maxRestarts    = 4        // restarts (reshape at a limit-blocked joint, or perturb off a stationary point) within the shared iteration budget
	perturbAngle   = 0.2      // rad: restart nudge for θ/α joints
	perturbLinear  = 0.05     // × chain scale: restart nudge for r/d joints
	stationaryTol  = 1e-2     // |Jᵀe| ≤ tol·‖J‖·|e|: the lifted solve sits at a residual minimum (unreachable)
)

var (
	_ kintypes.Bidirectional = (*DenavitHartenberg)(nil)

	identity4 = mat.Matrix4x4{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}
)

// DenavitHartenberg is a serial chain of DH joints. It owns preallocated
// solver workspaces, so an instance is not safe for concurrent use: use one
// instance per goroutine (per leg).
type DenavitHartenberg struct {
	c             []Config
	eps           float32
	maxIterations int
	params        []float32
	pos           [effectorSize]float32
	H0i           []mat.Matrix4x4
	constraints   kintypes.Constraints
	dimensions    kintypes.Dimensions
	capabilities  kintypes.Capabilities

	// Inverse-kinematics workspace, allocated once in New.
	jac   []float32 // 3×dof position Jacobian, row-major
	dq    []float32 // joint step
	q     []float32 // last accepted iterate
	best  []float32 // lowest-residual iterate over all restarts
	scale float32   // Σ Config.maxOffset: bound on |effector − base| and unit for λ

	lifted bool // limits ignored (failure classification only)
}

// New validates every joint (see Config.Validate), eps > 0 (position
// tolerance in the chain's length unit) and maxIterations >= 0, and returns a
// chain with all solver buffers preallocated. Errors wrap
// kintypes.ErrInvalidConfig.
func New(eps float32, maxIterations int, cfg ...Config) (*DenavitHartenberg, error) {
	if !(eps > 0) || math32.IsInf(eps, 0) {
		return nil, fmt.Errorf("%w: dh: eps must be finite and > 0, got %g", kintypes.ErrInvalidConfig, eps)
	}
	if maxIterations < 0 {
		return nil, fmt.Errorf("%w: dh: maxIterations must be >= 0, got %d", kintypes.ErrInvalidConfig, maxIterations)
	}
	dof := len(cfg)
	if dof == 0 {
		return nil, fmt.Errorf("%w: dh: at least one joint required", kintypes.ErrInvalidConfig)
	}
	var scale float32
	for i := range cfg {
		if err := cfg[i].Validate(); err != nil {
			return nil, fmt.Errorf("dh: joint %d: %w", i, err)
		}
		scale += cfg[i].maxOffset()
	}
	if scale == 0 {
		scale = 1
	}

	lower, upper := mat.New(dof, 1), mat.New(dof, 1)
	for i := range cfg {
		lower[i][0], upper[i][0] = cfg[i].Min, cfg[i].Max
	}

	return &DenavitHartenberg{
		eps:           eps,
		maxIterations: maxIterations,
		c:             append([]Config(nil), cfg...),
		params:        make([]float32, dof),
		H0i:           make([]mat.Matrix4x4, dof+1),
		jac:           make([]float32, 3*dof),
		dq:            make([]float32, dof),
		q:             make([]float32, dof),
		best:          make([]float32, dof),
		scale:         scale,
		dimensions: kintypes.Dimensions{
			StateRows:    dof,
			StateCols:    1,
			ControlSize:  dof,
			ActuatorSize: dof,
		},
		capabilities: kintypes.Capabilities{
			Holonomic:      true,
			Underactuated:  false,
			ConstraintRank: dof,
		},
		constraints: kintypes.Constraints{StateLower: lower, StateUpper: upper},
	}, nil
}

// Dimensions returns the dimensions of the chain: a state of DOF rows and one column, and DOF controls and actuators.
func (p *DenavitHartenberg) Dimensions() kintypes.Dimensions {
	return p.dimensions
}

// Capabilities returns holonomic, not underactuated, with a constraint rank equal to the number of joints.
func (p *DenavitHartenberg) Capabilities() kintypes.Capabilities {
	return p.capabilities
}

// ConstraintSet returns the joint limits as the bounds of the state: StateLower and StateUpper are DOF×1 columns of
// each joint's Config.Min and Config.Max; every other field is nil. The matrices are built once by New and shared by
// every call.
func (p *DenavitHartenberg) ConstraintSet() kintypes.Constraints {
	return p.constraints
}

// Forward interprets `state` as a DOF×1 joint parameter column vector and
// writes the end-effector pose `[x, y, z, qx, qy, qz, qw]` into `destination`.
// Joint values are clamped to their limits.
func (p *DenavitHartenberg) Forward(state mattype.Matrix, destination mattype.Matrix, controls mattype.Matrix) error {
	if err := p.loadState(state); err != nil {
		return err
	}
	if err := ensureColumn(destination, effectorSize); err != nil {
		return err
	}

	if err := p.forwardInternal(); err != nil {
		return err
	}

	view := column(destination)
	for i := range effectorSize {
		view[i][0] = p.pos[i]
	}
	return nil
}

// Backward consumes a desired position `[x, y, z, …]` from `destination`
// (orientation rows are ignored) and writes joint parameters into the
// `controls` column vector; `state` seeds the solver.
//
// The solver is damped least squares, Δq = Jᵀ(JJᵀ + λ²I)⁻¹e, with adaptive λ
// (Levenberg–Marquardt accept/reject), the Cartesian error clamped per step, a
// per-joint step cap, angle wrapping into the limits, and joints that sit on a
// limit while the step pushes them outward removed from the step (active set).
// If a solve ends blocked by a limit or stalled, it restarts (at most
// maxRestarts times, sharing the maxIterations budget) from a reshaped pose
// at the most proximal blocked angular joint (elbow flipped and the joint
// re-aimed at the target, re-aimed, or aimed away from it), or nudged off the
// stationary point. It does not allocate.
//
// Input errors (dimensions; kintypes.ErrNonFinite for a NaN/Inf target
// position or seed) return before solving and leave `controls` untouched.
// Otherwise `controls` is always written, with the best (lowest-residual)
// in-limit solution found. On failure the error is kintypes.ErrUnreachable (target
// farther from the base than the chain can extend, or a residual minimum with
// no joint blocked), kintypes.ErrJointLimit (the best solution is blocked by a
// joint limit) or kintypes.ErrNoConvergence (iteration budget spent).
func (p *DenavitHartenberg) Backward(state mattype.Matrix, destination mattype.Matrix, controls mattype.Matrix) error {
	if err := p.loadState(state); err != nil {
		return err
	}
	if err := p.loadEffector(destination); err != nil {
		return err
	}
	if err := ensureColumn(controls, len(p.params)); err != nil {
		return err
	}
	if !finite(p.pos[:3]) || !finite(p.params) {
		return kintypes.ErrNonFinite
	}

	err := p.inverseInternal()

	view := column(controls)
	for i, val := range p.params {
		view[i][0] = val
	}
	return err
}

// computeFrames clamps p.params to the limits (unless p.lifted), fills H0i
// and the effector position p.pos[0:3]. It does not allocate.
func (p *DenavitHartenberg) computeFrames() error {
	p.H0i[0] = identity4
	var A mat.Matrix4x4
	for i := range p.c {
		cfg := &p.c[i]
		if !p.lifted {
			p.params[i] = cfg.Limit(p.params[i])
		}
		if !cfg.transform(p.params[i], &A) {
			return kintypes.ErrUnsupportedOperation
		}
		mul4(&p.H0i[i+1], &p.H0i[i], &A)
	}
	n := len(p.c)
	p.pos[0] = p.H0i[n][0][3]
	p.pos[1] = p.H0i[n][1][3]
	p.pos[2] = p.H0i[n][2][3]
	return nil
}

func (p *DenavitHartenberg) forwardInternal() error {
	if err := p.computeFrames(); err != nil {
		return err
	}
	quat := p.H0i[len(p.c)].View().Quaternion()
	copy(p.pos[3:], quat.View().(vec.Vector))
	return nil
}

// mul4 computes dst = a·b; dst must not alias a or b.
func mul4(dst, a, b *mat.Matrix4x4) {
	for r := range 4 {
		for c := range 4 {
			dst[r][c] = a[r][0]*b[0][c] + a[r][1]*b[1][c] + a[r][2]*b[2][c] + a[r][3]*b[3][c]
		}
	}
}
