package fp32

import "github.com/itohio/EasyRobot/x/buffer"

var (
	// Pool is the shared float32 buffer pool. Buffers from Get are not zeroed; return them with Put.
	Pool = buffer.Pool[float32]{}
)
