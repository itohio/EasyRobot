package chain

import (
	"io"

	"github.com/itohio/EasyRobot/x/buffer"
)

// sizeReader is a helper that reports a fixed size for size calculations.
// Used by Chain and Adapter when calculating theoretical output sizes.
type sizeReader[T any] struct {
	size int
	cap  int
}

// Read implements buffer.Reader interface.
// Always returns EOF immediately - this reader is only used for size calculations.
func (r *sizeReader[T]) Read(p []T) (n int, err error) {
	return 0, io.EOF
}

// Len returns the reported size (if the reader implements Len interface).
// This allows size calculations to work with processors that check source length.
func (r *sizeReader[T]) Len() int {
	return r.size
}

// Cap returns the cap field, which Chain and Adapter leave 0: only Len carries the size.
func (r *sizeReader[T]) Cap() int {
	return r.cap
}

// An intermediate buffer holds the size its producer is estimated to write plus 1/slackDivisor of it (20 %), and
// at least minBufSize samples.
const (
	slackDivisor = 5
	minBufSize   = 64
)

// bufferSize returns the capacity of an intermediate buffer for a producer estimated to write n samples.
func bufferSize(n int) int {
	return max(n+n/slackDivisor, minBufSize)
}

// passThrough copies src to dst in small steps, so an empty Chain needs no buffer. It returns the samples dst gained (its Len
// counts samples in every buffer type, where Write's n counts bits for a BitRing); with a nil dst it returns what src holds.
func passThrough[T any](dst buffer.Writer[T], src buffer.Reader[T]) int {
	if src == nil {
		return 0
	}
	if dst == nil {
		return src.Len()
	}
	var step [64]T
	before := dst.Len()
	for held := src.Len(); held > 0; {
		k := min(held, len(step))
		src.Read(step[:k])
		dst.Write(step[:k])
		left := src.Len()
		if left >= held { // src gave nothing: do not spin
			break
		}
		held = left
	}
	return dst.Len() - before
}
