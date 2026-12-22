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
	// setOutputs switches the DVP's memory writes (both outputs) on or off.
	// With them off, a conversion still consumes the sensor's frame but
	// writes nothing.
	setOutputs(on bool)
	// converting reports whether a started conversion has not finished: the
	// DVP is still writing the capture's buffer.
	converting() bool
}

// settleTimeout is how long to wait for a conversion in flight to finish:
// three sensor frame periods (32.8 ms on the UnitV). A sensor that is
// sending frames finishes within one.
const settleTimeout = 100 * time.Millisecond

// abandonCapture stops an armed capture so that the DVP never writes its
// buffer again: the handler is disarmed, the interrupt switched off and the
// outputs switched off, in that order (a frame start landing in between can
// then only be ignored). A conversion that had already started is waited
// for, so that the DVP is idle; it reports whether it is. False means the
// conversion is still running, the sensor having stopped mid-frame. It
// writes nothing: when the sensor resumes it consumes the rest of the frame
// and ends. The outputs stay off until readyToArm has seen it end.
func abandonCapture(e engine, timeout time.Duration) bool {
	e.clearArmed()
	e.disableStartIRQ()
	e.setOutputs(false)
	return settle(e, timeout)
}

// settle waits up to timeout for a conversion in flight to finish and
// reports whether the DVP is idle.
func settle(e engine, timeout time.Duration) bool {
	end := time.Now().Add(timeout)
	for e.converting() {
		if time.Now().After(end) {
			return false
		}
	}
	return true
}

// readyToArm checks that no conversion from an earlier capture is still
// running: arming over one would start the new frame mid-way. It returns
// camera.ErrTimeout, leaving the outputs off, if the sensor does not let that
// conversion finish; otherwise it switches the outputs on again.
func readyToArm(e engine) error {
	if !settle(e, settleTimeout) {
		return camera.ErrTimeout
	}
	e.setOutputs(true)
	return nil
}
