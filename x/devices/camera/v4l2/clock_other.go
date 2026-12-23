//go:build !linux

package v4l2

import "time"

// clockNow has no monotonic clock to read off Linux: the reading is 0, so stampOf falls back to the wall time.
// No frame is produced off Linux; the function exists so the stamping logic and its tests build everywhere.
var clockNow = func() (wall, mono int64) { return time.Now().UnixNano(), 0 }
