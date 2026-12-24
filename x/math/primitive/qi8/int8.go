package qi8

import "github.com/itohio/EasyRobot/x/buffer"

var (
	// Pool is the shared buffer pool of int8 slices; Get returns slices that are not zeroed.
	Pool = buffer.Pool[int8]{}
)
