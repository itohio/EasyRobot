// byteRing: the byte-oriented ring used for compressed or raw-format streams.

package audio

import (
	"context"
	"fmt"
	"io"
	"sync"

	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/marshaller/types"
)

// byteRing is a ring buffer for audio bytes (used for output devices).
// Conversion from tensor to bytes happens in WriteFrames.
// Read reads bytes directly (non-blocking).
type byteRing struct {
	ring     *buffer.Ring[byte]
	format   string
	channels int
	mu       sync.Mutex
	notEmpty chan struct{} // Signaled when buffer becomes non-empty (buffered, size 1)
	notFull  chan struct{} // Signaled when buffer becomes non-full (buffered, size 1)
	ctx      context.Context
}

// newByteRing creates a new byte ring buffer for output devices.
// The context is used to cancel blocking operations when the marshaller is closed.
func newByteRing(format string, channels, capacityBytes int, ctx context.Context) (*byteRing, error) {
	if ctx == nil {
		ctx = context.Background()
	}

	backing := make([]byte, 0, capacityBytes)
	ring := buffer.NewRing(backing)

	return &byteRing{
		ring:     ring,
		format:   format,
		channels: channels,
		ctx:      ctx,
		notEmpty: make(chan struct{}, 1), // Buffered channel, size 1
		notFull:  make(chan struct{}, 1), // Buffered channel, size 1
	}, nil
}

// signalNotEmpty signals that the buffer is no longer empty (non-blocking).
func (br *byteRing) signalNotEmpty() {
	select {
	case br.notEmpty <- struct{}{}:
	default:
		// Channel already has a signal pending, no need to send again
	}
}

// signalNotFull signals that the buffer is no longer full (non-blocking).
func (br *byteRing) signalNotFull() {
	select {
	case br.notFull <- struct{}{}:
	default:
		// Channel already has a signal pending, no need to send again
	}
}

// unblock wakes up all waiting goroutines. Should be called when context is cancelled.
func (br *byteRing) unblock() {
	br.signalNotEmpty()
	br.signalNotFull()
}

// Len returns the number of bytes currently in the buffer.
func (br *byteRing) Len() int {
	br.mu.Lock()
	defer br.mu.Unlock()
	return br.ring.Len()
}

// Cap returns the capacity of the ring buffer in bytes.
func (br *byteRing) Cap() int {
	br.mu.Lock()
	defer br.mu.Unlock()
	return br.ring.Cap()
}

// Available returns the number of bytes that can be written.
func (br *byteRing) Available() int {
	br.mu.Lock()
	defer br.mu.Unlock()
	return br.ring.Available()
}

// Empty returns true if the buffer is empty.
func (br *byteRing) Empty() bool {
	return br.Len() == 0
}

// Full returns true if the buffer is full.
func (br *byteRing) Full() bool {
	return br.Available() == 0
}

// Reset clears the buffer.
func (br *byteRing) Reset() {
	br.mu.Lock()
	defer br.mu.Unlock()
	br.ring.Reset()
}

// Format returns the audio format string.
func (br *byteRing) Format() string {
	return br.format
}

// Channels returns the number of channels.
func (br *byteRing) Channels() int {
	return br.channels
}

// WriteFrames writes frames from a tensor directly to the byte ring buffer.
// Converts from tensor type to bytes automatically.
// Blocks until all data is written (waits if buffer is full).
// Returns the number of frames written.
func (br *byteRing) WriteFrames(t types.Tensor) (int, error) {
	if t == nil || t.Empty() {
		return 0, fmt.Errorf("tensor is nil or empty")
	}

	// Validate tensor shape
	shape := t.Shape()
	if len(shape) != 2 {
		return 0, fmt.Errorf("tensor must be 2D [frames, channels] for audio")
	}

	tensorChannels := shape[1]
	if tensorChannels != br.channels {
		return 0, fmt.Errorf("channel count mismatch: tensor has %d channels, byteRing expects %d", tensorChannels, br.channels)
	}

	frames := shape[0]
	if frames == 0 {
		return 0, nil
	}

	// Convert tensor to PCM bytes
	tensorData := t.Data()
	if tensorData == nil {
		return 0, fmt.Errorf("tensor data is nil")
	}

	sampleSize := sampleSizeFromFormat(br.format)
	bytesNeeded := frames * br.channels * sampleSize

	// Convert tensor data to bytes
	pcmData, err := tensorToPCM(tensorData, br.format, br.channels, frames)
	if err != nil {
		return 0, fmt.Errorf("failed to convert tensor to PCM: %w", err)
	}

	// Write all bytes, blocking if buffer is full
	offset := 0
	for offset < bytesNeeded {
		select {
		case <-br.ctx.Done():
			return offset / (br.channels * sampleSize), br.ctx.Err()
		default:
		}

		br.mu.Lock()
		// Check if buffer has space
		available := br.ring.Available()

		if available == 0 {
			// Buffer is full, wait for space
			br.mu.Unlock()
			select {
			case <-br.notFull:
				// Buffer has space, continue loop
			case <-br.ctx.Done():
				return offset / (br.channels * sampleSize), br.ctx.Err()
			}
			continue
		}

		// Calculate how much we can write
		toWrite := bytesNeeded - offset
		if toWrite > available {
			toWrite = available
		}

		// Write data
		n, err := br.ring.Write(pcmData[offset : offset+toWrite])
		if err != nil && err != io.ErrShortWrite {
			br.mu.Unlock()
			return offset / (br.channels * sampleSize), err
		}

		offset += n
		// Signal that buffer is no longer empty
		if n > 0 {
			br.signalNotEmpty()
		}
		br.mu.Unlock()
	}

	return frames, nil
}

// Read reads bytes directly from the ring buffer (non-blocking).
// Returns the number of bytes read.
func (br *byteRing) Read(p []byte) (int, error) {
	if len(p) == 0 {
		return 0, nil
	}

	br.mu.Lock()
	defer br.mu.Unlock()

	// Non-blocking read - return what's available
	n, err := br.ring.Read(p)
	if err != nil && err != io.EOF {
		return n, err
	}

	// Signal that buffer is no longer full
	if n > 0 {
		br.signalNotFull()
	}

	return n, nil
}
