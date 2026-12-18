package timed

import (
	"math"
	"testing"
	"time"

	types "github.com/itohio/EasyRobot/types/control"
)

// TIMED runs at 50 Hz and TRACK at 10 Hz: a hundred ticks of 20 ms are two seconds and hold twenty TRACK ticks, the 5th,
// 10th and so on, so the first TRACK update still comes 100 ms after start.
func TestTrackRunsEveryFifthTick(t *testing.T) {
	var c Clock
	var at []int
	for i := 1; i <= 100; i++ {
		if c.Tick() {
			at = append(at, i)
		}
	}
	if len(at) != 20 || at[0] != 5 || at[1] != 10 || at[19] != 100 {
		t.Errorf("TRACK ticks = %v, want 5, 10 ... 100", at)
	}
	if TimedPeriod != 20*time.Millisecond || TimedPeriod*TrackEvery != 100*time.Millisecond {
		t.Errorf("TimedPeriod %v x TrackEvery %d = %v, want 20 ms and 100 ms", TimedPeriod, TrackEvery, TimedPeriod*TrackEvery)
	}
}

func TestSecondsIsTheElapsedTime(t *testing.T) {
	for d, want := range map[time.Duration]float32{20 * time.Millisecond: 0.02, 100 * time.Millisecond: 0.1, 1500 * time.Microsecond: 0.0015, 0: 0} {
		if got := Seconds(d); math.Abs(float64(got-want)) > 1e-6 {
			t.Errorf("Seconds(%v) = %v, want %v", d, got, want)
		}
	}
}

// The step path allocates nothing: it runs 50 times a second on a chip with a small heap. Begin allocates nothing either
// when it accepts the command.
func TestTheStepPathAllocatesNothing(t *testing.T) {
	c := NewController(3)
	from, to, speed := []float32{0, 0, 0}, []float32{30, 20, 10}, limits3(100)
	ang, vel := make([]float32, 3), make([]float32, 3)
	if n := testing.AllocsPerRun(100, func() {
		if err := c.Begin(from, to, 60000, types.EaseCurve_EASE_CURVE_MINIMUM_JERK, speed); err != nil {
			t.Fatal(err)
		}
	}); n != 0 {
		t.Errorf("Begin allocates %v times, want 0", n)
	}
	if err := c.Begin(from, to, 60000, types.EaseCurve_EASE_CURVE_COSINE, speed); err != nil {
		t.Fatal(err)
	}
	if n := testing.AllocsPerRun(1000, func() { c.Step(0.02, ang, vel) }); n != 0 {
		t.Errorf("Step allocates %v times, want 0", n)
	}
}
