package chain

import (
	"github.com/itohio/EasyRobot/x/buffer"
)

// Streamer is a constraint for types that implement both Writer and Reader interfaces and can be emptied.
// Used for buffer types in Chain and Adapter processors, which only ever Reset the buffer between calls.
type Streamer[T any] interface {
	buffer.Writer[T]
	buffer.Reader[T]
	buffer.Resetter
}

// Processor processes data from source type SRC to destination type DST.
// Processors are used by Chain and Adapter to transform data in pipelines.
type Processor[DST, SRC any] interface {
	// Process processes the data from SRC to DST.
	// Returns the number of samples written to dst.
	// If dst is nil, calculates theoretical maximum dst size.
	Process(dst buffer.Writer[DST], src buffer.Reader[SRC]) int

	// Reset resets the processor state.
	Reset()
}
