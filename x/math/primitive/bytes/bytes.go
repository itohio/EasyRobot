package qi8

import "github.com/itohio/EasyRobot/x/buffer"

var (
	// Pool is a buffer.Pool of []byte, whose zero value is ready and whose slices from Get are not zeroed. This directory
	// declares package qi8, not bytes, and nothing in the module imports it (qi8.Pool is the pool of []int8, qu8.Pool of
	// []uint8).
	Pool = buffer.Pool[byte]{}
)
