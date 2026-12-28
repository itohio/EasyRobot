package buffer

import (
	"errors"
	"io"
)

// InitError represents an error during buffer initialization.
type InitError struct {
	Message string
}

// Error returns the message prefixed with "buffer.Init: ".
func (e *InitError) Error() string {
	return "buffer.Init: " + e.Message
}

// Writer is a buffer that takes elements. What Write does when the buffer is
// full is the implementation's, and the implementations differ; n counts
// elements (for Bits and BitRing: bytes, each holding BitsLength() bits):
//
//   - Values grows and never fails: n is len(p), err nil.
//   - Ring takes what fits. Full (or zero capacity): n 0, err io.ErrShortWrite.
//     Room for only some of p: n is less than len(p) and err is nil, so a
//     caller must compare n with len(p); io.Writer asks for a non-nil error
//     there.
//   - Bits grows and never fails: n is len(p), err nil.
//   - BitRing writes bytes until it is full, then stops: n is the number of
//     bytes written so far, err io.ErrShortWrite. A write that fits whole
//     returns err nil.
type Writer[T any] interface {
	// Write stores p; see Writer for what a full buffer does.
	Write(p []T) (n int, err error)
	// Len is the number of elements held. BitRing counts values of
	// BitsLength() bits; Bits counts the bytes of its packed storage.
	Len() int
	// Cap is the number of elements the buffer holds without growing, in the
	// same unit as Len.
	Cap() int
}

// Reader is a buffer that gives elements back. What Read does when the buffer
// holds fewer than len(p) elements is the same for every implementation
// except in what n counts:
//
//   - len(p) is 0: n 0, err nil.
//   - Empty: n 0, err io.EOF.
//   - Fewer than len(p) held: the held ones are copied and n counts them with
//     err io.EOF (not a nil error), so a short read also means "drained".
//   - Enough held: n counts len(p) elements and err is nil.
//
// n is elements for Values and Ring, and bits (elements times BitsLength())
// for Bits and BitRing. Bits counts a value only when all BitsLength() of its
// bits are held.
type Reader[T any] interface {
	// Read fills p; see Reader for what an empty or short buffer does.
	Read(p []T) (n int, err error)
	// Len is the number of elements held. BitRing counts values of
	// BitsLength() bits; Bits counts the bytes of its packed storage.
	Len() int
	// Cap is the number of elements the buffer holds without growing, in the
	// same unit as Len.
	Cap() int
}

// Resetter is a buffer that can be emptied in place. A consumer that only starts a buffer over takes this and nothing else.
type Resetter interface {
	// Reset empties the buffer.
	Reset()
}

// Resizer is a buffer that can be (re)initialised and grown in place. Init takes the bits per value (numBits, ignored by
// buffers of whole elements), the initial length and the capacity; it returns an error if the arguments are invalid. Grow
// makes room for n more elements.
type Resizer interface {
	Init(numBits, len, cap int) error
	Grow(n int)
}

// Initializer is a buffer that can be (re)initialised, grown and reset in place: a Resizer and a Resetter that also
// reports its capacity.
type Initializer interface {
	Resizer
	Resetter
	Cap() int
}

// BitsReader is a Reader of packed bytes that also reports how many bits have been written and the
// number of bits per value.
type BitsReader interface {
	Reader[byte]
	// Bits returns the number of bits written.
	Bits() int
	// BitsLength returns the number of bits per value.
	BitsLength() int
}

// BitsWriter is a Writer of packed bytes that also reports how many bits have been written and the
// number of bits per value.
type BitsWriter interface {
	Writer[byte]
	// Bits returns the number of bits written.
	Bits() int
	// BitsLength returns the number of bits per value.
	BitsLength() int
}

// Viewer gives direct access to the buffer's unread elements without copying. The returned slice aliases
// the buffer and is valid only until the next buffer modification.
type Viewer[T any] interface {
	Items() []T
}

// ViewReader is an interface for zero-copy read operations using views.
// Useful for in-place processing scenarios where you want to access the backing array directly.
type ViewReader[T any] interface {
	// ReadView returns a list of slices pointing to portions of the buffer that are populated
	// and readable. The slices point to data from the read position up to the write position,
	// accounting for wraparound if necessary.
	// The slices are valid only until the next buffer modification.
	// Returns nil if no data is available.
	ReadView() [][]T

	// CommitRead advances the read pointer by n elements.
	// Returns an error if trying to advance beyond available data.
	CommitRead(n int) error
}

// ViewWriter is an interface for zero-copy write operations using views.
// Useful for in-place processing scenarios where you want to access the backing array directly.
type ViewWriter[T any] interface {
	// WriteView returns a list of slices pointing to portions of the buffer that are not populated
	// and writable. The slices point to space from the write position up to the read position,
	// accounting for wraparound if necessary.
	// The slices are valid only until the next buffer modification.
	// Returns nil if no space is available.
	WriteView() [][]T

	// CommitWrite advances the write pointer by n elements.
	// Returns an error if trying to advance beyond available space.
	CommitWrite(n int) error
}

var _ Writer[byte] = (*Values[byte])(nil)
var _ Reader[byte] = (*Values[byte])(nil)
var _ Initializer = (*Values[byte])(nil)
var _ Viewer[byte] = (*Values[byte])(nil)

// Values is a generic buffer that mimics bytes.Buffer functionality.
// It uses a provided backing slice and grows it as needed.
// When instantiated with byte type, it implements io.Reader and io.Writer.
type Values[T any] struct {
	buf []T
	off int // read/write offset
}

// New creates a new Buffer using the provided backing slice.
// The buffer starts with the backing slice's length and capacity.
func New[T any](backing []T) *Values[T] {
	return &Values[T]{buf: backing}
}

// Write appends the contents of p to the buffer, growing the buffer as needed.
// Returns the number of elements written, which is always len(p) and a nil error.
func (b *Values[T]) Write(p []T) (n int, err error) {
	if len(p) == 0 {
		return 0, nil
	}
	b.grow(len(p))
	n = copy(b.buf[len(b.buf):cap(b.buf)], p)
	if n < len(p) {
		// Need to extend the slice
		b.buf = append(b.buf, p[n:]...)
		n = len(p)
	} else {
		b.buf = b.buf[:len(b.buf)+n]
	}
	return n, nil
}

// Read reads the next len(p) elements from the buffer or until the buffer is drained.
// Returns the number of elements read and io.EOF if fewer elements were read than requested.
func (b *Values[T]) Read(p []T) (n int, err error) {
	if len(p) == 0 {
		return 0, nil
	}
	if b.off >= len(b.buf) {
		return 0, io.EOF
	}
	n = copy(p, b.buf[b.off:])
	b.off += n
	// Return EOF if we read fewer items than requested
	if n < len(p) {
		return n, io.EOF
	}
	return n, nil
}

// WriteItem appends a single element to the buffer.
func (b *Values[T]) WriteItem(c T) error {
	b.grow(1)
	if len(b.buf) < cap(b.buf) {
		b.buf = b.buf[:len(b.buf)+1]
		b.buf[len(b.buf)-1] = c
	} else {
		b.buf = append(b.buf, c)
	}
	return nil
}

// ReadItem reads and returns the next element from the buffer.
// Returns io.EOF if the buffer is empty.
func (b *Values[T]) ReadItem() (T, error) {
	var zero T
	if b.off >= len(b.buf) {
		return zero, io.EOF
	}
	c := b.buf[b.off]
	b.off++
	return c, nil
}

// Len returns the number of unread elements in the buffer.
func (b *Values[T]) Len() int {
	return len(b.buf) - b.off
}

// Cap returns the capacity of the buffer's underlying slice.
func (b *Values[T]) Cap() int {
	return cap(b.buf)
}

// Reset resets the buffer to be empty, but it retains the underlying storage.
func (b *Values[T]) Reset() {
	b.buf = b.buf[:0]
	b.off = 0
}

// Grow grows the buffer's capacity, if necessary, to guarantee space for
// another n elements. After Grow(n), at least n elements can be written to the
// buffer without another allocation.
func (b *Values[T]) Grow(n int) {
	if n < 0 {
		panic("Buffer.Grow: negative count")
	}
	b.grow(n)
}

// grow ensures the buffer has capacity for at least n more elements.
func (b *Values[T]) grow(n int) {
	if cap(b.buf)-len(b.buf) >= n {
		return
	}
	// Double the capacity, but ensure we have at least n more elements
	newCap := 2*cap(b.buf) + n
	if newCap < 4 {
		newCap = 4
	}
	newBuf := make([]T, len(b.buf), newCap)
	copy(newBuf, b.buf)
	b.buf = newBuf
}

// Truncate discards all but the first n unread elements from the buffer
// but continues to use the same allocated storage.
// It panics if n is negative or greater than the length of the buffer.
func (b *Values[T]) Truncate(n int) {
	if n < 0 || n > b.Len() {
		panic("Buffer.Truncate: invalid count")
	}
	b.buf = b.buf[:b.off+n]
}

// Items returns a slice of length b.Len() holding the unread portion of the buffer.
// The slice is valid for use only until the next buffer modification.
func (b *Values[T]) Items() []T {
	return b.buf[b.off:]
}

// Next returns a slice containing the next n elements from the buffer,
// advancing the buffer as if the elements had been returned by Read.
// If there are fewer than n elements in the buffer, Next returns the entire buffer.
// The slice is valid only until the next call to a read or write method.
func (b *Values[T]) Next(n int) []T {
	m := b.Len()
	if n > m {
		n = m
	}
	data := b.buf[b.off : b.off+n]
	b.off += n
	return data
}

// UnreadByte unreads the last element returned by the most recent successful
// read operation that returned at least one element.
func (b *Values[T]) UnreadByte() error {
	if b.off == 0 {
		return io.ErrUnexpectedEOF
	}
	b.off--
	return nil
}

// Init initializes the buffer with the given parameters.
// For Values buffer, numBits is ignored (not applicable).
// Returns an error if bufLen or bufCap are invalid.
func (b *Values[T]) Init(numBits, bufLen, bufCap int) error {
	if bufLen < 0 {
		return errors.New("buffer.Init: length must be non-negative")
	}
	if bufCap < bufLen {
		return errors.New("buffer.Init: capacity must be >= length")
	}
	b.buf = make([]T, bufLen, bufCap)
	b.off = 0
	return nil
}

// Ensure Buffer[byte] implements io.Reader and io.Writer
var (
	_ io.Reader = (*Values[byte])(nil)
	_ io.Writer = (*Values[byte])(nil)
)
