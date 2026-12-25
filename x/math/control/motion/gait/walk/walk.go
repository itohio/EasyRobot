// Package walk turns a body twist into servo commands for a legged robot, one
// tick at a time: gait scheduler → footholds → stance/swing feet in the world →
// body→hip transforms → analytic leg IK → ServoMap degrees. Step does not
// allocate.
//
// Footholds (Raibert-style): leg i with neutral foot nᵢ
// (body frame) touches down at pᵢ* = nᵢ + ½·T_st·(v + ω×nᵢ), so its stance
// sweeps symmetrically through the neutral point. Stance feet stay fixed in
// the world while the body moves.
//
// Reach clipping: every sub-step the slew-limited twist is scaled uniformly
// for all legs (never distorted) to the largest scale at which, continuing at
// that twist, every leg's plan keeps its required margin inside its reachable
// annulus sector. A leg's plan is: a planted foot from where it really is
// through the rest of its stance and the swing from that lift-off point to its
// next foothold, a swinging foot through the rest of its swing (and, if its
// foothold is frozen, the stance on it), and the steady cycle after that.
// The required margin is min(Margin, the plan under a safe fallback): standing
// still, or holding the previously applied twist, whichever falls less below
// Margin. The fallback always qualifies, so a robot that cannot stop safely
// slows down along its previous twist as far as the plan allows, or keeps it
// (Applied, Scale), and the margin never ratchets down through a choice. A
// NaN plan margin (e.g. a huge rotation over a very long gait cycle) is
// infeasible. Margin is therefore kept from any state
// that has it, up to the plan check's sampling error (planSamplingError,
// 0.2 mm, asserted against a dense check); a state that has already lost it
// (e.g. Margin raised, or a twist step without slew limit landing a frozen
// foothold short) is not driven below its best fallback's plan. The scale can
// drop within one sub-step (reach takes precedence over the slew limit).
//
// Swing (§3): from the lift-off point to the predicted touchdown point, the
// horizontal motion is minimum jerk (10τ³ − 15τ⁴ + 6τ⁵), delayed by
// LiftFraction at both ends so the foot lifts and lands vertically, and the
// height is the lift-to-touchdown line plus H·(1 − cos 2πτ)/2, apex = H at
// mid-swing. The body-frame foothold p* is re-planned from the current twist
// each sub-step until the horizontal progress reaches freezeAt (½), then
// frozen; the world target is p* on the touchdown pose predicted from the
// current twist. The horizontal update covers the remaining min-jerk fraction
// of the remaining distance, so a twist change moves a swinging foot
// continuously, and late in the swing only by the change of the predicted
// body motion over the remaining swing time.
//
// Step sub-steps dt (at most maxSubStep = 25 ms, and at most half the
// shortest stance or swing phase, so no phase is skipped and the clip acts
// often enough; New rejects phases below MinPhaseTime = 20 ms, so a Step runs
// at most 100 sub-steps), processes at most MaxStepDt = 1 s per call (longer
// dt is clamped and reported with ErrDtTooLong), rejects non-finite commands
// or dt with kintypes.ErrNonFinite and commands above MaxCommandSpeed or
// MaxCommandYawRate with ErrCommandTooLarge. The yaw is kept in (−π, π].
// A Walker, like its chain.LegSolver, is not safe for concurrent use.
package walk

import (
	"errors"
	"fmt"

	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/control/kinematics/chain"
	kintypes "github.com/itohio/EasyRobot/x/math/control/kinematics/types"
	"github.com/itohio/EasyRobot/x/math/control/motion/gait/scheduler"
	"github.com/itohio/EasyRobot/x/math/vec"
)

// Twist is the body velocity in the body frame: VX forward, VY left (m/s), W
// yaw rate about z (rad/s, counter-clockwise).
type Twist struct {
	VX, VY, W float32
}

func (t Twist) scaled(s float32) Twist { return Twist{t.VX * s, t.VY * s, t.W * s} }

// Config configures a Walker.
type Config struct {
	Body    chain.Body        // every leg must be coxa–femur–tibia shaped (chain.Planar3)
	Pattern scheduler.Pattern // Pattern.Legs == len(Body.Mounts), same leg order
	Period  float32           // gait cycle, s
	// SwingHeight is the swing apex above the lift-off→touchdown line, m.
	SwingHeight float32
	// LiftFraction ∈ [0, 0.4) is the share of the swing at each end with
	// vertical motion only (lift-off and landing without scuffing).
	LiftFraction float32
	// Margin is the reach margin (m, see legReach) every planned stance foot
	// keeps; the twist is scaled down to honour it.
	Margin float32
	// MaxAccel (m/s²) and MaxAngAccel (rad/s²) slew-limit the commanded twist;
	// 0 disables the limit. A legged body cannot change speed instantly: stance
	// feet planned for the old twist must still reach their lift-off point.
	MaxAccel, MaxAngAccel float32
}

// hipFrame caches a mount: hip position and the cosine/sine of its yaw.
type hipFrame struct {
	x, y, z, cos, sin float32
}

// legState is the per-leg contact bookkeeping.
type legState struct {
	stance   bool
	lift     vec.Vector3D // world lift-off point of the current swing
	target   vec.Vector3D // world touchdown target, re-predicted every sub-step
	foothold vec.Vector3D // body-frame touchdown point p*, re-planned until frozen
	frozen   bool         // foothold no longer re-planned (see freezeAt)
	tau      float32      // swing progress at the previous sub-step
}

// Walker runs the per-tick pipeline. It is not safe for concurrent use.
type Walker struct {
	cfg     Config
	body    chain.Body
	sched   *scheduler.Scheduler
	solver  *chain.LegSolver
	reach   []legReach
	hips    []hipFrame
	legs    []legState
	feet    []vec.Vector3D // world foot targets
	q       [][]float32    // joint angles per leg (IK seeds and results)
	errs    []error
	req     []float32 // per-leg margin the clip requires (see clip)
	held    []float32 // per-leg plan margin when holding the applied twist
	servo   []int     // first servo index of each leg
	nServo  int
	pose    chain.Pose
	raw     Twist // slew-limited command, before reach scaling
	scale   float32
	applied Twist   // raw·scale: the twist the body moves with
	maxSub  float32 // longest sub-step, s (see maxSubStep)
	bind    int     // leg that failed the last feasibility check
}

// Plan check and clip search parameters.
const (
	stanceSamples = 4    // stance segment sampled at stanceSamples+1 points
	swingSamples  = 12   // swing segment sampled at swingSamples+1 points
	refineIters   = 8    // golden-section steps per refined dip
	refineBand    = 5e-3 // m: sampled dips this close to the smallest are refined
	clipGrid      = 16   // scale grid k/clipGrid scanned downwards
	clipIters     = 8    // bisection steps inside one grid cell
	clipFastStep  = 1.0 / 256
	// maxSubStep caps a sub-step (s); sub-steps are also at most half the
	// shortest stance or swing phase.
	maxSubStep = 0.025
	// freezeAt is the horizontal swing progress after which the body-frame
	// foothold p* is no longer re-planned from the current twist.
	freezeAt = 0.5
)

// MaxStepDt is the longest dt (s) one Step processes; a longer dt is clamped
// to it and Step returns ErrDtTooLong (bounded work per call).
const MaxStepDt = 1

// MinPhaseTime (s) is the shortest stance or swing phase New accepts. Step
// sub-steps at most half the shortest phase, so one Step runs at most
// 2·MaxStepDt/MinPhaseTime = 100 sub-steps.
const MinPhaseTime = 0.02

// MaxCommandSpeed (m/s, |VX| and |VY|) and MaxCommandYawRate (rad/s, |W|)
// bound the command Step accepts. They are far beyond any legged robot (the
// reach clip scales real commands down long before) and keep the plan
// arithmetic finite; Step rejects a larger command with ErrCommandTooLarge.
const (
	MaxCommandSpeed   = 100
	MaxCommandYawRate = 100
)

// planSamplingError (m) bounds how far the sampled plan check (legMargin) can
// overestimate a plan's true minimum margin; the kept margin can fall short of
// Margin by this much.
const planSamplingError = 2e-4

var (
	// ErrDtTooLong reports a dt above MaxStepDt; Step processed MaxStepDt.
	ErrDtTooLong = errors.New("walk: dt longer than MaxStepDt, clamped")
	// ErrCommandTooLarge reports a command above MaxCommandSpeed or
	// MaxCommandYawRate; Step changed nothing.
	ErrCommandTooLarge = errors.New("walk: command above MaxCommandSpeed or MaxCommandYawRate")
)

// New validates the configuration and places the body at the origin, yaw 0,
// at the height that puts the neutral feet on the ground plane z = 0, with all
// feet at their neutral points. The walker keeps a deep copy of cfg.Body.
// Errors wrap kintypes.ErrInvalidConfig (a leg that is not coxa–femur–tibia
// shaped also kintypes.ErrUnsupportedOperation), or are the scheduler's
// errors for a bad pattern or period.
func New(cfg Config) (*Walker, error) {
	b := cfg.Body.Clone()
	cfg.Body = b
	if err := b.Validate(); err != nil {
		return nil, err
	}
	n := len(b.Mounts)
	if cfg.Pattern.Legs != n {
		return nil, fmt.Errorf("%w: walk: pattern %q has %d legs, body %d", kintypes.ErrInvalidConfig, cfg.Pattern.Name, cfg.Pattern.Legs, n)
	}
	if !finiteNonNeg(cfg.SwingHeight, cfg.Margin, cfg.MaxAccel, cfg.MaxAngAccel) {
		return nil, fmt.Errorf("%w: walk: SwingHeight, Margin, MaxAccel and MaxAngAccel must be finite and >= 0", kintypes.ErrInvalidConfig)
	}
	if !(cfg.LiftFraction >= 0 && cfg.LiftFraction < 0.4) {
		return nil, fmt.Errorf("%w: walk: LiftFraction %g not in [0, 0.4)", kintypes.ErrInvalidConfig, cfg.LiftFraction)
	}
	sched, err := scheduler.New(cfg.Pattern, cfg.Period)
	if err != nil {
		return nil, fmt.Errorf("walk: %w", err)
	}
	solver, err := b.NewLegSolver()
	if err != nil {
		return nil, err
	}
	w := &Walker{
		cfg:    cfg,
		body:   b,
		sched:  sched,
		solver: solver,
		reach:  make([]legReach, n),
		hips:   make([]hipFrame, n),
		legs:   make([]legState, n),
		feet:   make([]vec.Vector3D, n),
		q:      make([][]float32, n),
		errs:   make([]error, n),
		req:    make([]float32, n),
		held:   make([]float32, n),
		servo:  make([]int, n),
		scale:  1,
	}
	var height float32
	for i, m := range b.Mounts {
		p3, err := m.Leg.Planar3()
		if err != nil {
			return nil, fmt.Errorf("%w: walk: leg %d: %w", kintypes.ErrInvalidConfig, i, err)
		}
		if w.reach[i], err = newLegReach(p3); err != nil {
			return nil, fmt.Errorf("walk: leg %d: %w", i, err)
		}
		height -= b.Neutral[i][2] / float32(n)
		w.q[i] = make([]float32, len(m.Leg.Joints))
		w.servo[i] = w.nServo
		w.hips[i] = hipFrame{x: m.Hip[0], y: m.Hip[1], z: m.Hip[2], cos: math32.Cos(m.Yaw), sin: math32.Sin(m.Yaw)}
		w.nServo += len(m.Leg.Joints)
		phase := min(sched.StanceTime(i), sched.SwingTime(i))
		if !(phase >= MinPhaseTime) {
			return nil, fmt.Errorf("%w: walk: leg %d: shortest phase %g s < MinPhaseTime %g s", kintypes.ErrInvalidConfig, i, phase, float32(MinPhaseTime))
		}
		if i == 0 || phase/2 < w.maxSub {
			w.maxSub = phase / 2
		}
		w.maxSub = min(w.maxSub, maxSubStep)
	}
	w.pose = chain.Pose{Z: height}
	for i := range b.Mounts {
		if m := w.planMargin(i, Twist{}); m < cfg.Margin {
			return nil, fmt.Errorf("%w: walk: leg %d: standing and stepping in place keep a reach margin of %.4f m < Margin %.4f m (neutral foot or SwingHeight out of reach)", kintypes.ErrInvalidConfig, i, m, cfg.Margin)
		}
		w.feet[i] = w.pose.ToWorld(b.Neutral[i])
		w.legs[i] = legState{stance: true, target: w.feet[i]}
	}
	if err := w.solver.SolveLegs(w.pose, w.feet, w.q, w.errs); err != nil {
		return nil, fmt.Errorf("walk: neutral stance: %w", err)
	}
	return w, nil
}

func finiteNonNeg(vs ...float32) bool {
	for _, v := range vs {
		if !(v >= 0) || math32.IsInf(v, 1) {
			return false
		}
	}
	return true
}

// Plan margins below take a floor: a result below floor + refineBand is the
// plan's minimum (to the sampling error), a larger one only certifies that the
// minimum is above floor. With early set, evaluation stops at the first part
// of the plan below floor. Pass +Inf for the exact value.
