//go:build !wasm
// +build !wasm

// Moving audio through a malgo device: frame and sample reads and writes.

package audio

import (
	"context"
	"fmt"
	"sync/atomic"
	"time"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
)

// readFrame reads a frame from the device.
// Flow: malgo -> channel -> converter goroutine -> sampleRing -> return samples
func (d *malgoDevice) readFrame(timeout time.Duration) ([]byte, error) {
	// Converter goroutine handles conversion from channel to sampleRing
	// Just read from sampleRing
	frameSize := d.frameSize
	if frameSize == 0 {
		frameSize = 1024
	}

	ctx, cancel := context.WithTimeout(d.ctx, timeout)
	defer cancel()

	for {
		// Allocate tensor for reading (callee allocates)
		shape := tensor.NewShape(frameSize, d.channels)
		t := tensor.New(d.dtype, shape)
		if t.Empty() {
			return nil, fmt.Errorf("failed to allocate tensor")
		}

		// Read directly into tensor
		framesRead, err := d.sampleRing.ReadFrames(t, frameSize)
		if err == nil && framesRead > 0 {
			atomic.AddInt64(&d.stats.queueLen, -1)

			// Convert tensor data back to PCM bytes for backward compatibility
			tensorData := t.Data()
			if tensorData == nil {
				t.Release()
				return nil, fmt.Errorf("tensor data is nil")
			}

			pcmData, convErr := tensorToPCM(tensorData, d.format, d.channels, framesRead)
			if convErr != nil {
				t.Release()
				return nil, fmt.Errorf("failed to convert samples to PCM: %w", convErr)
			}

			// Release tensor (device is done with it)
			// Convert to tensor.Tensor interface for Releaser check
			var tensorInterface tensor.Tensor = t
			if releaser, ok := tensorInterface.(types.Releaser); ok {
				releaser.Release()
			}

			return pcmData, nil
		}

		// Release tensor if read failed
		var tensorInterface tensor.Tensor = t
		if releaser, ok := tensorInterface.(types.Releaser); ok {
			releaser.Release()
		}

		// Check if we should continue waiting
		select {
		case <-ctx.Done():
			if ctx.Err() == context.DeadlineExceeded {
				return nil, fmt.Errorf("timeout reading from device %s", d.id)
			}
			return nil, ctx.Err()
		default:
			// If buffer is empty, wait a short time before retrying
			if d.sampleRing.Empty() {
				select {
				case <-time.After(1 * time.Millisecond):
					continue
				case <-ctx.Done():
					return nil, fmt.Errorf("timeout reading from device %s", d.id)
				}
			}
		}
	}
}

// writeFrame writes a frame to the device (legacy API - converts bytes to samples).
// Flow: bytes -> samples -> sampleRing -> [goroutine converts] -> bytes channel -> malgo
func (d *malgoDevice) writeFrame(buf []byte) error {
	// Convert PCM bytes to samples and write to sampleRing
	sampleSize := sampleSizeFromFormat(d.format)
	frames := len(buf) / (sampleSize * d.channels)
	if frames == 0 {
		return fmt.Errorf("insufficient data for a frame")
	}

	// Convert PCM to samples
	samples, err := pcmToTensor(buf, d.format, d.channels, frames, d.dtype)
	if err != nil {
		return fmt.Errorf("failed to convert PCM to samples: %w", err)
	}

	// Write to sampleRing - converter goroutine will handle conversion to bytes
	_, err = d.sampleRing.Write(samples)
	if err != nil {
		return fmt.Errorf("failed to write to sampleRing: %w", err)
	}

	return nil
}

// readSamples reads samples directly from sampleRing (new API).
// Returns samples in device format (int16, int32, float32, uint8).
// Converter goroutine handles conversion from channel to sampleRing.
func (d *malgoDevice) readSamples(timeout time.Duration, maxFrames int) (any, int, error) {
	// Converter goroutine handles conversion from channel to sampleRing
	// Just read from sampleRing
	if maxFrames <= 0 {
		maxFrames = d.frameSize
		if maxFrames == 0 {
			maxFrames = 1024
		}
	}

	ctx, cancel := context.WithTimeout(d.ctx, timeout)
	defer cancel()

	for {
		// Allocate tensor for reading (callee allocates)
		shape := tensor.NewShape(maxFrames, d.channels)
		t := tensor.New(d.dtype, shape)
		if t.Empty() {
			return nil, 0, fmt.Errorf("failed to allocate tensor")
		}

		// Read directly into tensor
		framesRead, err := d.sampleRing.ReadFrames(t, maxFrames)
		if err == nil && framesRead > 0 {
			atomic.AddInt64(&d.stats.queueLen, -1)

			// Return tensor data (caller is responsible for releasing tensor)
			tensorData := t.Data()
			if tensorData == nil {
				var tensorInterface tensor.Tensor = t
				if releaser, ok := tensorInterface.(types.Releaser); ok {
					releaser.Release()
				}
				return nil, 0, fmt.Errorf("tensor data is nil")
			}

			// Note: Caller must release the tensor
			return tensorData, framesRead, nil
		}

		// Release tensor if read failed
		var tensorInterface tensor.Tensor = t
		if releaser, ok := tensorInterface.(types.Releaser); ok {
			releaser.Release()
		}

		// Check if we should continue waiting
		select {
		case <-ctx.Done():
			if ctx.Err() == context.DeadlineExceeded {
				return nil, 0, fmt.Errorf("timeout reading from device %s", d.id)
			}
			return nil, 0, ctx.Err()
		default:
			if d.sampleRing.Empty() {
				select {
				case <-time.After(1 * time.Millisecond):
					continue
				case <-ctx.Done():
					return nil, 0, fmt.Errorf("timeout reading from device %s", d.id)
				}
			}
		}
	}
}

// writeSamples writes samples from a tensor directly to byteRing (new API).
// Conversion from tensor to bytes happens in WriteFrames.
// Malgo callback reads bytes directly from byteRing (non-blocking).
func (d *malgoDevice) writeSamples(t tensor.Tensor) error {
	if d.byteRing == nil {
		return fmt.Errorf("byteRing not initialized for output device")
	}
	// Write directly from tensor to byteRing (converts to bytes internally)
	_, err := d.byteRing.WriteFrames(t)
	if err != nil {
		return fmt.Errorf("failed to write to byteRing: %w", err)
	}

	return nil
}
