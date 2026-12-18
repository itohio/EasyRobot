package timed

import "time"

const (
	// TimedPeriod is the arm loop's tick, 20 ms (50 Hz): TIMED moves are stepped on every tick, the same as the servo PWM
	// frame, so the servos get a new angle each frame.
	TimedPeriod = 20 * time.Millisecond
	// TrackEvery is how many ticks make one TRACK update and one state message: 5, so both stay at 10 Hz (100 ms), as they
	// were before TIMED existed.
	TrackEvery = 5
)

// Clock counts the loop's ticks and says which are TRACK ticks.
type Clock struct{ n int }

// Tick counts one tick of TimedPeriod and reports whether it is a TRACK tick.
func (c *Clock) Tick() (track bool) {
	c.n++
	if c.n < TrackEvery {
		return false
	}
	c.n = 0
	return true
}

// Seconds converts an elapsed time to seconds in float32, without float64: the TIMED path is float32 only, and the chips
// it runs on have no float64 hardware.
func Seconds(d time.Duration) float32 { return float32(d.Microseconds()) * 1e-6 }
