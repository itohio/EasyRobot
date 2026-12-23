//go:build linux

package v4l2

import (
	"time"

	"golang.org/x/sys/unix"
)

// clockNow reads one clock pair: wall time (Unix ns) and CLOCK_MONOTONIC (ns), the clock a V4L2 driver stamps its
// buffers with when it reports monotonic time. Tests replace it. A failed monotonic reading is 0, which no buffer
// time is not after, so stampOf falls back.
var clockNow = func() (wall, mono int64) {
	var ts unix.Timespec
	if err := unix.ClockGettime(unix.CLOCK_MONOTONIC, &ts); err != nil {
		return time.Now().UnixNano(), 0
	}
	return time.Now().UnixNano(), ts.Nano()
}
