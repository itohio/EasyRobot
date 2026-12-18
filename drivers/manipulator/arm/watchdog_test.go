package arm

import (
	"testing"
	"time"

	types "github.com/itohio/EasyRobot/types/control"
)

// The silence watchdog is tested with the clock the arm is given: every Tick is told how much time passed, and the tests
// never sleep. A far setpoint makes the joint move on every tick it is allowed to, so a tick that holds is visible.

// tickN runs n ticks of dt and returns how many of them drove the servos.
func tickN(t *testing.T, a *Arm, o *out, n int, dt time.Duration) (driven int) {
	t.Helper()
	before := len(o.sets)
	for i := 0; i < n; i++ {
		if err := a.Tick(dt); err != nil {
			t.Fatal(err)
		}
	}
	return len(o.sets) - before
}

// After DirectTimeout of silence the arm holds: the servos are not driven again, so they keep their last pulse; they are not
// moved to a default and not detached.
func TestDirectHoldsTheLastAnglesAfterTheTimeout(t *testing.T) {
	a, o := configured(t)
	if err := a.Target(direct(180, 90, 90)); err != nil {
		t.Fatal(err)
	}
	perTick := int(DirectTimeout / tick)
	// Silence below the timeout still moves the joints: 9 ticks of 20 ms is 180 ms.
	if got := tickN(t, a, o, perTick-1, tick); got != perTick-1 {
		t.Fatalf("%d of the first %d ticks drove the servos, want all", got, perTick-1)
	}
	lastBefore := append([]float32(nil), o.last()...)
	// The tick that reaches 200 ms holds, and so does every later one.
	if got := tickN(t, a, o, 50, tick); got != 0 {
		t.Fatalf("%d ticks after the timeout drove the servos, want 0 (hold)", got)
	}
	for i, got := range o.last() {
		if got != lastBefore[i] {
			t.Errorf("joint %d changed from %v to %v while holding", i, lastBefore[i], got)
		}
	}
	state, err := a.Track(100 * time.Millisecond)
	if err != nil {
		t.Fatal(err)
	}
	if state.JointAngles[0] != lastBefore[0] || state.JointVelocities[0] != 0 {
		t.Fatalf("the state while holding: angle %v velocity %v, want %v and 0", state.JointAngles[0], state.JointVelocities[0], lastBefore[0])
	}
}

// The boundary is the named constant: 199 ms of silence still moves, the 200th millisecond holds.
func TestDirectTimeoutIsAtTheNamedConstant(t *testing.T) {
	a, o := configured(t)
	if err := a.Target(direct(180, 90, 90)); err != nil {
		t.Fatal(err)
	}
	if got := tickN(t, a, o, 1, DirectTimeout-time.Millisecond); got != 1 {
		t.Fatal("a tick 1 ms short of the timeout held")
	}
	if got := tickN(t, a, o, 1, time.Millisecond); got != 0 {
		t.Fatal("a tick that reaches the timeout still drove the servos")
	}
}

// The next DIRECT message after a hold resumes: the joints walk toward the new angles again.
func TestDirectResumesWithTheNextMessage(t *testing.T) {
	a, o := configured(t)
	if err := a.Target(direct(180, 90, 90)); err != nil {
		t.Fatal(err)
	}
	tickN(t, a, o, int(DirectTimeout/tick), tick)
	held := append([]float32(nil), o.last()...)
	if got := tickN(t, a, o, 5, tick); got != 0 {
		t.Fatalf("not holding: %d ticks drove the servos", got)
	}

	if err := a.Target(direct(0, 90, 90)); err != nil {
		t.Fatal(err)
	}
	if got := tickN(t, a, o, 1, tick); got != 1 {
		t.Fatal("the tick after a new message did not drive the servos")
	}
	want := held[0] - stepOf(100)
	if got := o.last()[0]; got != want {
		t.Fatalf("joint 0 after resuming: %v, want %v (one step from %v toward 0)", got, want, held[0])
	}
}

// A host that keeps streaming is never held, however long it runs.
func TestAStreamingHostIsNeverHeld(t *testing.T) {
	a, o := configured(t)
	for i := 0; i < 500; i++ { // 10 s at 50 Hz
		if err := a.Target(direct(float32(90+i%2), 90, 90)); err != nil {
			t.Fatal(err)
		}
		if got := tickN(t, a, o, 1, tick); got != 1 {
			t.Fatalf("tick %d held although a message arrived on every tick", i)
		}
	}
}

// A message the arm refuses is not a sign of life: it does not restart the silence.
func TestARefusedMessageDoesNotFeedTheWatchdog(t *testing.T) {
	a, o := configured(t)
	if err := a.Target(direct(180, 90, 90)); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < int(DirectTimeout/tick)+3; i++ {
		_ = a.Target(direct(1, 2)) // the wrong count
		tickN(t, a, o, 1, tick)
	}
	if got := tickN(t, a, o, 1, tick); got != 0 {
		t.Fatal("refused messages kept the arm out of the hold")
	}
}

// The watchdog leaves TIMED alone: a move that takes longer than the timeout runs on.
func TestTheWatchdogLeavesTimedAlone(t *testing.T) {
	a, o := configured(t)
	if err := a.Target(timedTarget(1000, 120, 90, 90)); err != nil {
		t.Fatal(err)
	}
	if got := tickN(t, a, o, 51, tick); got < 50 {
		t.Fatalf("a TIMED move longer than the DIRECT timeout drove the servos on %d of 51 ticks", got)
	}
	if got := o.last()[0]; got != 120 {
		t.Fatalf("the TIMED move ended at %v, want 120", got)
	}
}

// timedTarget is a TIMED target of ms milliseconds to angles.
func timedTarget(ms uint32, angles ...float32) *types.ManipulatorTarget {
	return &types.ManipulatorTarget{Mode: types.ManipulatorMode_MANIPULATOR_MODE_TIMED, DurationMs: ms, JointAngles: angles}
}
