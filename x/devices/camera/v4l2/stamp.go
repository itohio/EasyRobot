package v4l2

import "time"

// stampOf is the Unix-ns time a buffer's frame is stamped with, given the
// clock pair read once after the queue was drained and before any processing.
// The buffer's own time (when the driver captured it, so it also counts the
// time the ready buffer waited) is used when it is non-zero and not after the
// monotonic reading: wall - (mono - buffer time). Any other time (zero, or a
// CLOCK_REALTIME stamp, which is far after the monotonic reading) falls back to
// the wall reading, which is still before any processing. kernel says which.
func stampOf(ts timeval, wall, mono int64) (at int64, kernel bool) {
	bt := ts.Sec*int64(time.Second) + ts.Usec*int64(time.Microsecond)
	if bt <= 0 || bt > mono {
		return wall, false
	}
	return wall - (mono - bt), true
}
