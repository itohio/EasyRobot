package chain

import (
	"github.com/itohio/EasyRobot/x/buffer"
)

// StreamResetter is what Chain and Adapter need of an intermediate buffer: write, read, size and empty it.
// They never initialise or grow it, so it asks for buffer.Resetter where Streamer asks for buffer.Initializer.
// Every Streamer is a StreamResetter.
type StreamResetter[T any] interface {
	buffer.Writer[T]
	buffer.Reader[T]
	buffer.Resetter
}

var _ StreamResetter[any] = Streamer[any](nil)
