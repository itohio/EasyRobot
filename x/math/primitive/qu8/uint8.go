package qu8

import "github.com/itohio/EasyRobot/x/buffer"

var (
	// Pool is the shared buffer.Pool of []uint8 that types.MakeTensorData draws from and types.ReleaseTensorData returns
	// to; its zero value is ready (the first Get or Put sets up the default tiers), and a buffer from Get is not zeroed.
	Pool = buffer.Pool[uint8]{}
)
