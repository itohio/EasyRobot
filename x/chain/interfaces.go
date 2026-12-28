package chain

import (
	"github.com/itohio/EasyRobot/x/buffer"
)

// Streamer is a constraint for types that implement both Writer and Reader interfaces.
// Used for buffer types in Chain and Adapter processors.
type Streamer[T any] interface {
	buffer.Writer[T]
	buffer.Reader[T]
	buffer.Initializer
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

// Sizer is an optional interface of a Processor: it says how many samples the processor writes for a given number
// of input samples, without a Process(nil, ...) call. Chain and Adapter ask it, when the processor has it, wherever
// they size a buffer or a result; a processor without it is asked through Process with a nil dst, as before.
type Sizer interface {
	// OutLen returns the theoretical maximum number of samples Process writes after reading in samples (in is 0
	// when there is no source to measure).
	OutLen(in int) int
}
