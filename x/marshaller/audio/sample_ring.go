package audio

import (
	"context"
	"fmt"
	"sync"

	"github.com/itohio/EasyRobot/x/buffer"
	tensortypes "github.com/itohio/EasyRobot/x/math/tensor/types"
)

// ringInterface defines methods that are not type-dependent.
type ringInterface interface {
	Len() int
	Cap() int
	Available() int
	Reset()
}

// sampleRing is a type-agnostic ring buffer for audio samples.
// Uses a single any field with type dispatch pattern for optimized access.
type sampleRing struct {
	ring     any // *buffer.Ring[int16], *buffer.Ring[int32], *buffer.Ring[float32], or *buffer.Ring[uint8]
	dtype    tensortypes.DataType
	channels int
	mu       sync.Mutex    // Protects ring buffer
	notEmpty chan struct{} // Signaled when buffer becomes non-empty (buffered, size 1)
	notFull  chan struct{} // Signaled when buffer becomes non-full (buffered, size 1)
	ctx      context.Context
	cancel   context.CancelFunc
}

// newSampleRing creates a new sample ring buffer for the given data type and capacity.
// The context is used to cancel blocking operations when the marshaller/unmarshaller is closed.
func newSampleRing(dtype tensortypes.DataType, channels, capacity int, ctx context.Context) (*sampleRing, error) {
	var ring any

	switch dtype {
	case tensortypes.INT16:
		backing := make([]int16, 0, capacity)
		ring = buffer.NewRing(backing)
	case tensortypes.INT32:
		backing := make([]int32, 0, capacity)
		ring = buffer.NewRing(backing)
	case tensortypes.FP32:
		backing := make([]float32, 0, capacity)
		ring = buffer.NewRing(backing)
	case tensortypes.UINT8:
		backing := make([]uint8, 0, capacity)
		ring = buffer.NewRing(backing)
	default:
		return nil, fmt.Errorf("unsupported sample type: %v", dtype)
	}

	if ctx == nil {
		ctx = context.Background()
	}

	sr := &sampleRing{
		ring:     ring,
		dtype:    dtype,
		channels: channels,
		ctx:      ctx,
		cancel:   func() {},              // No-op since we use the provided context
		notEmpty: make(chan struct{}, 1), // Buffered channel, size 1
		notFull:  make(chan struct{}, 1), // Buffered channel, size 1
	}

	return sr, nil
}

// signalNotEmpty signals that the buffer is no longer empty (non-blocking).
func (sr *sampleRing) signalNotEmpty() {
	select {
	case sr.notEmpty <- struct{}{}:
	default:
		// Channel already has a signal pending, no need to send again
	}
}

// signalNotFull signals that the buffer is no longer full (non-blocking).
func (sr *sampleRing) signalNotFull() {
	select {
	case sr.notFull <- struct{}{}:
	default:
		// Channel already has a signal pending, no need to send again
	}
}

// unblock wakes up all waiting goroutines. Should be called when context is cancelled.
func (sr *sampleRing) unblock() {
	sr.signalNotEmpty()
	sr.signalNotFull()
}

// Write writes samples to the ring buffer using type dispatch.
func (sr *sampleRing) Write(samples any) (int, error) {
	switch r := sr.ring.(type) {
	case *buffer.Ring[int16]:
		data, ok := samples.([]int16)
		if !ok {
			return 0, fmt.Errorf("type mismatch: expected []int16, got %T", samples)
		}
		return r.Write(data)
	case *buffer.Ring[int32]:
		data, ok := samples.([]int32)
		if !ok {
			return 0, fmt.Errorf("type mismatch: expected []int32, got %T", samples)
		}
		return r.Write(data)
	case *buffer.Ring[float32]:
		data, ok := samples.([]float32)
		if !ok {
			return 0, fmt.Errorf("type mismatch: expected []float32, got %T", samples)
		}
		return r.Write(data)
	case *buffer.Ring[uint8]:
		data, ok := samples.([]uint8)
		if !ok {
			return 0, fmt.Errorf("type mismatch: expected []uint8, got %T", samples)
		}
		return r.Write(data)
	default:
		return 0, fmt.Errorf("unsupported sample type: %v", sr.dtype)
	}
}

// Read reads samples from the ring buffer using type dispatch.
func (sr *sampleRing) Read(samples any) (int, error) {
	switch r := sr.ring.(type) {
	case *buffer.Ring[int16]:
		data, ok := samples.([]int16)
		if !ok {
			return 0, fmt.Errorf("type mismatch: expected []int16, got %T", samples)
		}
		return r.Read(data)
	case *buffer.Ring[int32]:
		data, ok := samples.([]int32)
		if !ok {
			return 0, fmt.Errorf("type mismatch: expected []int32, got %T", samples)
		}
		return r.Read(data)
	case *buffer.Ring[float32]:
		data, ok := samples.([]float32)
		if !ok {
			return 0, fmt.Errorf("type mismatch: expected []float32, got %T", samples)
		}
		return r.Read(data)
	case *buffer.Ring[uint8]:
		data, ok := samples.([]uint8)
		if !ok {
			return 0, fmt.Errorf("type mismatch: expected []uint8, got %T", samples)
		}
		return r.Read(data)
	default:
		return 0, fmt.Errorf("unsupported sample type: %v", sr.dtype)
	}
}

// Len returns the number of samples currently in the buffer.
func (sr *sampleRing) Len() int {
	if r, ok := sr.ring.(ringInterface); ok {
		return r.Len()
	}
	return 0
}

// Cap returns the capacity of the ring buffer.
func (sr *sampleRing) Cap() int {
	if r, ok := sr.ring.(ringInterface); ok {
		return r.Cap()
	}
	return 0
}

// Available returns the number of samples that can be written.
func (sr *sampleRing) Available() int {
	if r, ok := sr.ring.(ringInterface); ok {
		return r.Available()
	}
	return 0
}

// Empty returns true if the buffer is empty.
func (sr *sampleRing) Empty() bool {
	return sr.Len() == 0
}

// Full returns true if the buffer is full.
func (sr *sampleRing) Full() bool {
	return sr.Available() == 0
}

// Reset clears the buffer.
func (sr *sampleRing) Reset() {
	if r, ok := sr.ring.(ringInterface); ok {
		r.Reset()
	}
}

// Dtype returns the data type of samples in this ring buffer.
func (sr *sampleRing) Dtype() tensortypes.DataType {
	return sr.dtype
}

// Channels returns the number of channels.
func (sr *sampleRing) Channels() int {
	return sr.channels
}
