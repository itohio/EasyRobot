// Stepping the walker and its accessors.

package walk

import (
	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/control/kinematics/chain"
	kintypes "github.com/itohio/EasyRobot/x/math/control/kinematics/types"
	"github.com/itohio/EasyRobot/x/math/control/motion/gait/scheduler"
	"github.com/itohio/EasyRobot/x/math/ease"
	"github.com/itohio/EasyRobot/x/math/vec"
)

// Step advances the gait by dt seconds with commanded twist cmd and writes
// servo degrees for every joint into servoDeg (legs in body order, each leg's
// joints base to tip; len == total joint count, else
// kintypes.ErrInvalidDimensions). A non-finite cmd or dt returns
// kintypes.ErrNonFinite, and |cmd.VX| or |cmd.VY| above MaxCommandSpeed or
// |cmd.W| above MaxCommandYawRate returns ErrCommandTooLarge; both change
// nothing and write no servo. Non-positive dt holds the gait
// and the body; dt above MaxStepDt is clamped to it and, absent an IK or servo
// error, returns ErrDtTooLong. dt is split into sub-steps of at most
// maxSubStep and half the shortest stance or swing phase. Each sub-step
// slew-limits the command and scales it to the legs' reach from the current
// state (Applied, Scale). On an IK or servo error every servo still receives
// the best-effort, clamped command and the first error is returned. No
// allocation.
func (w *Walker) Step(dt float32, cmd Twist, servoDeg []float32) error {
	if len(servoDeg) != w.nServo {
		return kintypes.ErrInvalidDimensions
	}
	if !finite(dt, cmd.VX, cmd.VY, cmd.W) {
		return kintypes.ErrNonFinite
	}
	if math32.Abs(cmd.VX) > MaxCommandSpeed || math32.Abs(cmd.VY) > MaxCommandSpeed || math32.Abs(cmd.W) > MaxCommandYawRate {
		return ErrCommandTooLarge
	}
	dt = math32.Max(dt, 0)
	var long error
	if dt > MaxStepDt {
		dt, long = MaxStepDt, ErrDtTooLong
	}
	n := max(1, int(math32.Ceil(dt/w.maxSub)))
	h := dt / float32(n)
	for range n {
		w.subStep(h, cmd)
	}

	err := w.solver.SolveLegs(w.pose, w.feet, w.q, w.errs)
	for i, m := range w.body.Mounts {
		off := w.servo[i]
		if serr := m.Leg.ToServo(w.q[i], servoDeg[off:off+len(m.Leg.Joints)]); err == nil {
			err = serr
		}
	}
	if err == nil {
		err = long
	}
	return err
}

func finite(vs ...float32) bool {
	for _, v := range vs {
		if math32.IsNaN(v) || math32.IsInf(v, 0) {
			return false
		}
	}
	return true
}

func (w *Walker) subStep(dt float32, cmd Twist) {
	w.slew(cmd, dt)
	w.scale, w.applied = w.clip(w.raw)
	w.sched.Advance(dt)
	w.pose = advance(w.pose, w.applied, dt)
	for i := range w.legs {
		w.updateFoot(i)
	}
}

func (w *Walker) updateFoot(i int) {
	ls := w.sched.Leg(i)
	st := &w.legs[i]
	if ls.Stance {
		if !st.stance { // touchdown: land on the last predicted target
			w.feet[i] = st.target
			st.stance = true
		}
		return
	}
	if st.stance { // lift-off
		st.stance = false
		st.frozen = false
		st.lift = w.feet[i]
		st.tau = 0
	}
	tau := ls.Progress
	if !st.frozen {
		st.foothold = Foothold(w.body.Neutral[i], w.applied, w.sched.StanceTime(i))
		st.frozen = w.horizontal(tau) >= freezeAt
	}
	remaining := (1 - tau) * w.sched.SwingTime(i)
	st.target = advance(w.pose, w.applied, remaining).ToWorld(st.foothold)

	foot := &w.feet[i]
	if h0 := w.horizontal(st.tau); h0 >= 1 {
		foot[0], foot[1] = st.target[0], st.target[1]
	} else {
		k := (w.horizontal(tau) - h0) / (1 - h0)
		foot[0] += k * (st.target[0] - foot[0])
		foot[1] += k * (st.target[1] - foot[1])
	}
	foot[2] = st.lift[2] + (st.target[2]-st.lift[2])*ease.MinimumJerk(tau) + w.cfg.SwingHeight*bump(tau)
	st.tau = tau
}

// Body returns a deep copy of the body the walker drives (allocates).
func (w *Walker) Body() chain.Body { return w.body.Clone() }

// Pose returns the body pose in the world.
func (w *Walker) Pose() chain.Pose { return w.pose }

// Applied returns the twist the body moved with at the last Step: the
// slew-limited command times Scale, or, when no scale keeps the margin and
// stopping would not either, a fraction of the previously applied twist
// (slowing down) or the previous twist itself (held).
func (w *Walker) Applied() Twist { return w.applied }

// Scale returns the reach scale applied to the slew-limited command, in
// [0, 1]; 0 also while slowing down along or holding the previous twist (see
// Applied).
func (w *Walker) Scale() float32 { return w.scale }

// State returns the scheduler state of the last Step.
func (w *Walker) State() scheduler.State { return w.sched.State() }

// Feet returns the world foot targets of the last Step. The slice is owned by
// the walker; do not modify it.
func (w *Walker) Feet() []vec.Vector3D { return w.feet }

// Joints returns the joint angles (radians) of the last Step, per leg. The
// slices are owned by the walker; do not modify them.
func (w *Walker) Joints() [][]float32 { return w.q }

// margin is the reach margin of leg i's current foot target.
func (w *Walker) margin(i int) float32 {
	return w.reach[i].margin(w.body.FootInLeg(i, w.pose, w.feet[i]))
}
