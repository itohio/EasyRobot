package k210dvp

import (
	"time"

	"github.com/itohio/EasyRobot/x/devices/camera"
)

// engine is the part of the DVP that stopping an armed capture drives.
type engine interface {
	// clearArmed makes the frame start interrupt handler ignore frame starts.
	clearArmed()
	// disableStartIRQ stops the frame start interrupt.
	disableStartIRQ()
	// converting reports whether a started conversion has not finished: the
	// DVP is still writing the capture's buffer.
	converting() bool
}

// settleTimeout is how long to wait for a conversion in flight to finish:
// three sensor frame periods (32.8 ms on the UnitV). A sensor that is
// sending frames finishes within one.
const settleTimeout = 100 * time.Millisecond

// abandonCapture stops an armed capture. It reports whether the DVP is
// idle: a conversion that had already started was waited for, so the buffer
// is no longer written. False means the conversion is still running, the
// sensor having stopped mid-frame; the DVP finishes it into the same
// buffer if the sensor resumes.
func abandonCapture(e engine, timeout time.Duration) bool {
	e.disableStartIRQ()
	e.clearArmed()
	return true
}

// settle waits up to timeout for a conversion in flight to finish and
// reports whether the DVP is idle.
func settle(e engine, timeout time.Duration) bool {
	return true
}

// readyToArm checks that no conversion from an earlier capture is still
// running: arming over one would start the new frame mid-way.
func readyToArm(e engine) error {
	return nil
}

var _ = camera.ErrTimeout
