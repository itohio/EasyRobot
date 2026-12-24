package zupt

import (
	"math"
	"testing"

	"github.com/itohio/EasyRobot/x/math/nav/eskf"
	"github.com/itohio/EasyRobot/x/math/nav/estimator"
)

var _ estimator.Resetter = (*Filter)(nil)

// out is everything a Filter shows after one sample.
type out struct {
	att     [4]float32
	vel     [3]float32
	pos     [3]float32
	resting bool
	err     error
}

func newStack(t *testing.T) (*Filter, *eskf.Filter) {
	t.Helper()
	in := new(eskf.Filter)
	if err := eskf.Init(in, eskf.DefaultConfig()); err != nil {
		t.Fatal(err)
	}
	z := new(Filter)
	if err := Init(z, in, DefaultConfig()); err != nil {
		t.Fatal(err)
	}
	return z, in
}

// play feeds one body's rest, a stroke and a rest to z and records every output.
func play(z *Filter, seed uint64) []out {
	h := newHand(seed, 0.016, 0.0006, 0.031, 0.016, [3]float64{0.01, -0.006, 0.008})
	var res []out
	sample := func(wa [3]float64) {
		acc, gyro := h.sample(wa)
		err := z.Update(dt, acc, gyro)
		res = append(res, out{z.Attitude(), z.Velocity(), z.Position(), z.Resting(), err})
	}
	for range 3 * rate {
		sample([3]float64{})
	}
	for i := range int(0.7*rate) + 1 {
		sample(stroke(float64(i)*dt, 0.05, 0.7))
	}
	for range 3 * rate {
		sample([3]float64{})
	}
	return res
}

func sameBits(a, b []float32) bool {
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return false
		}
	}
	return true
}

// After Reset a Filter, and the estimator it wraps, behave as new ones on a fresh sequence, bit for bit.
func TestResetMakesTheFilterAsGoodAsNew(t *testing.T) {
	z, _ := newStack(t)
	first := play(z, 1)
	var moved, rested bool
	for _, o := range first {
		moved = moved || o.vel != [3]float32{}
		rested = rested || o.resting
	}
	if !moved || !rested {
		t.Fatalf("the first sequence must both move and rest (moved %v, rested %v)", moved, rested)
	}

	z.Reset()
	got := play(z, 2)
	fresh, _ := newStack(t)
	want := play(fresh, 2)
	for i := range want {
		g, w := got[i], want[i]
		if !sameBits(g.att[:], w.att[:]) || !sameBits(g.vel[:], w.vel[:]) || !sameBits(g.pos[:], w.pos[:]) || g.resting != w.resting || g.err != w.err {
			t.Fatalf("sample %d after Reset: %+v, a new filter gives %+v", i, g, w)
		}
	}
}

// Reset also restarts the wrapped estimator, which the wrapper otherwise only reads.
func TestResetRestartsTheWrappedEstimator(t *testing.T) {
	z, in := newStack(t)
	play(z, 1)
	if !in.Ready() {
		t.Fatal("the wrapped estimator should be ready after a sequence")
	}
	z.Reset()
	if in.Ready() || z.Ready() {
		t.Errorf("after Reset: wrapped Ready %v, wrapper Ready %v, want false", in.Ready(), z.Ready())
	}
}

// motionOnly shows only estimator.Motion of the filter it wraps, so it has no Reset.
type motionOnly struct{ estimator.Motion }

// A wrapped estimator without a Reset keeps its state; the wrapper's own state is cleared.
func TestResetOfAWrapperAroundAnEstimatorWithoutReset(t *testing.T) {
	in := new(eskf.Filter)
	if err := eskf.Init(in, eskf.DefaultConfig()); err != nil {
		t.Fatal(err)
	}
	z := new(Filter)
	if err := Init(z, motionOnly{in}, DefaultConfig()); err != nil {
		t.Fatal(err)
	}
	play(z, 1)
	z.Reset()
	if z.Resting() || z.Velocity() != [3]float32{} || z.Position() != [3]float32{} {
		t.Errorf("after Reset: resting %v velocity %v position %v, want not resting and zero", z.Resting(), z.Velocity(), z.Position())
	}
	if !in.Ready() {
		t.Error("a wrapped estimator with no Reset was restarted anyway")
	}
	// The filter works again: it starts from the wrapped estimator's position, takes samples and rests.
	got := play(z, 2)
	rested := false
	for _, o := range got {
		rested = rested || o.resting
	}
	if !rested {
		t.Error("the filter never rested after Reset")
	}
}

// A Filter that was never Init'ed can be Reset (a no-op) without panicking, and Reset allocates nothing.
func TestResetOfAnUninitialisedFilterAndAllocations(t *testing.T) {
	var z Filter
	z.Reset()
	f, _ := newStack(t)
	play(f, 1)
	if n := testing.AllocsPerRun(20, func() { f.Reset() }); n != 0 {
		t.Errorf("%v allocations per Reset, want 0", n)
	}
}
