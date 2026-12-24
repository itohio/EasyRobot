package c64

import "github.com/itohio/EasyRobot/x/buffer"

var (
	// Pool is the shared buffer pool of complex64 slices; Get returns slices that are not zeroed.
	Pool = buffer.Pool[complex64]{}
)
