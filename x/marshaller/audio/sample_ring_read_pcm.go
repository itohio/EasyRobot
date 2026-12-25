// PCM reads out of sampleRing (ReadSamples and the per-dtype readers, blocking and not).

package audio

import (
	"encoding/binary"
	"fmt"
	"io"

	"github.com/itohio/EasyRobot/x/buffer"
)

// ReadSamples reads samples from the ring buffer and converts to bytes.
// Uses type dispatch pattern - no switches in hot loops.
// scratch buffers are preallocated to avoid allocations.
func (sr *sampleRing) ReadSamples(pcmData []byte, format string, maxFrames int, scratchInt16 []int16, scratchInt32 []int32, scratchFloat32 []float32, scratchUint8 []uint8) (int, error) {
	switch r := sr.ring.(type) {
	case *buffer.Ring[int16]:
		return sr.readSamplesInt16(r, pcmData, format, maxFrames, scratchInt16)
	case *buffer.Ring[int32]:
		return sr.readSamplesInt32(r, pcmData, format, maxFrames, scratchInt32)
	case *buffer.Ring[float32]:
		return sr.readSamplesFloat32(r, pcmData, format, maxFrames, scratchFloat32)
	case *buffer.Ring[uint8]:
		return sr.readSamplesUint8(r, pcmData, format, maxFrames, scratchUint8)
	default:
		return 0, fmt.Errorf("unsupported sample type: %v", sr.dtype)
	}
}

// readSamplesInt16 reads int16 samples and converts to bytes (no switches in loop).
// scratch is a preallocated buffer to avoid allocations.
// Reads up to maxFrames (or all available if maxFrames is 0), non-blocking.
// For blocking reads, use ReadFrames instead.
func (sr *sampleRing) readSamplesInt16(r *buffer.Ring[int16], pcmData []byte, format string, maxFrames int, scratch []int16) (int, error) {
	sr.mu.Lock()
	availableSamples := r.Len()
	sr.mu.Unlock()

	if availableSamples == 0 {
		return 0, nil
	}

	framesAvailable := availableSamples / sr.channels
	if framesAvailable == 0 {
		return 0, nil
	}

	// Limit to maxFrames if specified
	if maxFrames > 0 && framesAvailable > maxFrames {
		framesAvailable = maxFrames
	}

	samplesNeeded := framesAvailable * sr.channels
	if len(scratch) < samplesNeeded {
		samples := int16Pool.Get(samplesNeeded)
		defer int16Pool.Put(samples)
		return sr.readSamplesInt16WithBuffer(r, pcmData, format, samples[:samplesNeeded], framesAvailable)
	}
	return sr.readSamplesInt16WithBuffer(r, pcmData, format, scratch[:samplesNeeded], framesAvailable)
}

// readSamplesInt16Blocking blocks until maxFrames are read
func (sr *sampleRing) readSamplesInt16Blocking(r *buffer.Ring[int16], pcmData []byte, format string, samples []int16, maxFrames int) (int, error) {
	offset := 0
	samplesNeeded := maxFrames * sr.channels

	for offset < samplesNeeded {
		select {
		case <-sr.ctx.Done():
			return offset / sr.channels, sr.ctx.Err()
		default:
		}

		sr.mu.Lock()
		available := r.Len()
		if available == 0 {
			sr.mu.Unlock()
			select {
			case <-sr.notEmpty:
				// Buffer has data, continue loop
			case <-sr.ctx.Done():
				return offset / sr.channels, sr.ctx.Err()
			}
			continue
		}

		toRead := samplesNeeded - offset
		if toRead > available {
			toRead = available
		}

		n, err := r.Read(samples[offset : offset+toRead])
		if err != nil && err != io.EOF {
			sr.mu.Unlock()
			return offset / sr.channels, err
		}

		offset += n
		if n > 0 {
			sr.signalNotFull()
		}
		sr.mu.Unlock()
	}

	// Convert to bytes
	framesRead := maxFrames
	sampleSize := sampleSizeFromFormat(format)
	if len(pcmData) < framesRead*sr.channels*sampleSize {
		return 0, fmt.Errorf("insufficient output buffer")
	}

	if format == "S16" {
		for i := 0; i < framesRead*sr.channels; i++ {
			binary.LittleEndian.PutUint16(pcmData[i*2:(i+1)*2], uint16(samples[i]))
		}
	} else {
		return 0, fmt.Errorf("unsupported format conversion: INT16 to %s", format)
	}

	return framesRead, nil
}

// readSamplesInt16WithBuffer does the actual conversion (no switches in loop).
func (sr *sampleRing) readSamplesInt16WithBuffer(r *buffer.Ring[int16], pcmData []byte, format string, samples []int16, framesAvailable int) (int, error) {
	sr.mu.Lock()
	n, err := r.Read(samples)
	if err != nil && err != io.EOF {
		sr.mu.Unlock()
		return 0, fmt.Errorf("failed to read from sampleRing: %w", err)
	}

	framesRead := n / sr.channels
	// Signal that buffer is no longer full
	if n > 0 {
		sr.signalNotFull()
	}
	sr.mu.Unlock()

	if framesRead == 0 {
		return 0, nil
	}

	sampleSize := sampleSizeFromFormat(format)
	if len(pcmData) < framesRead*sr.channels*sampleSize {
		return 0, fmt.Errorf("insufficient output buffer")
	}

	if format == "S16" {
		for i := 0; i < framesRead*sr.channels; i++ {
			binary.LittleEndian.PutUint16(pcmData[i*2:(i+1)*2], uint16(samples[i]))
		}
	} else {
		return 0, fmt.Errorf("unsupported format conversion: INT16 to %s", format)
	}

	return framesRead, nil
}

// readSamplesInt32 reads int32 samples and converts to bytes (no switches in loop).
// scratch is a preallocated buffer to avoid allocations.
// Reads up to maxFrames (or all available if maxFrames is 0), non-blocking.
// For blocking reads, use ReadFrames instead.
func (sr *sampleRing) readSamplesInt32(r *buffer.Ring[int32], pcmData []byte, format string, maxFrames int, scratch []int32) (int, error) {
	sr.mu.Lock()
	availableSamples := r.Len()
	sr.mu.Unlock()

	if availableSamples == 0 {
		return 0, nil
	}

	framesAvailable := availableSamples / sr.channels
	if framesAvailable == 0 {
		return 0, nil
	}

	// Limit to maxFrames if specified
	if maxFrames > 0 && framesAvailable > maxFrames {
		framesAvailable = maxFrames
	}

	samplesNeeded := framesAvailable * sr.channels
	if len(scratch) < samplesNeeded {
		samples := int32Pool.Get(samplesNeeded)
		defer int32Pool.Put(samples)
		return sr.readSamplesInt32WithBuffer(r, pcmData, format, samples[:samplesNeeded], framesAvailable)
	}
	return sr.readSamplesInt32WithBuffer(r, pcmData, format, scratch[:samplesNeeded], framesAvailable)
}

// readSamplesInt32Blocking blocks until maxFrames are read
func (sr *sampleRing) readSamplesInt32Blocking(r *buffer.Ring[int32], pcmData []byte, format string, samples []int32, maxFrames int) (int, error) {
	offset := 0
	samplesNeeded := maxFrames * sr.channels

	for offset < samplesNeeded {
		select {
		case <-sr.ctx.Done():
			return offset / sr.channels, sr.ctx.Err()
		default:
		}

		sr.mu.Lock()
		available := r.Len()
		if available == 0 {
			sr.mu.Unlock()
			select {
			case <-sr.notEmpty:
				// Buffer has data, continue loop
			case <-sr.ctx.Done():
				return offset / sr.channels, sr.ctx.Err()
			}
			continue
		}

		toRead := samplesNeeded - offset
		if toRead > available {
			toRead = available
		}

		n, err := r.Read(samples[offset : offset+toRead])
		if err != nil && err != io.EOF {
			sr.mu.Unlock()
			return offset / sr.channels, err
		}

		offset += n
		if n > 0 {
			sr.signalNotFull()
		}
		sr.mu.Unlock()
	}

	// Convert to bytes
	framesRead := maxFrames
	sampleSize := sampleSizeFromFormat(format)
	if len(pcmData) < framesRead*sr.channels*sampleSize {
		return 0, fmt.Errorf("insufficient output buffer")
	}

	if format == "S32" {
		for i := 0; i < framesRead*sr.channels; i++ {
			binary.LittleEndian.PutUint32(pcmData[i*4:(i+1)*4], uint32(samples[i]))
		}
	} else if format == "S24" {
		for i := 0; i < framesRead*sr.channels; i++ {
			val := samples[i]
			pcmData[i*3] = byte(val)
			pcmData[i*3+1] = byte(val >> 8)
			pcmData[i*3+2] = byte(val >> 16)
		}
	} else {
		return 0, fmt.Errorf("unsupported format conversion: INT32 to %s", format)
	}

	return framesRead, nil
}

// readSamplesInt32WithBuffer does the actual conversion (no switches in loop).
func (sr *sampleRing) readSamplesInt32WithBuffer(r *buffer.Ring[int32], pcmData []byte, format string, samples []int32, framesAvailable int) (int, error) {
	sr.mu.Lock()
	n, err := r.Read(samples)
	if err != nil && err != io.EOF {
		sr.mu.Unlock()
		return 0, fmt.Errorf("failed to read from sampleRing: %w", err)
	}

	framesRead := n / sr.channels
	// Signal that buffer is no longer full
	if n > 0 {
		sr.signalNotFull()
	}
	sr.mu.Unlock()

	if framesRead == 0 {
		return 0, nil
	}

	sampleSize := sampleSizeFromFormat(format)
	if len(pcmData) < framesRead*sr.channels*sampleSize {
		return 0, fmt.Errorf("insufficient output buffer")
	}

	if format == "S32" {
		for i := 0; i < framesRead*sr.channels; i++ {
			binary.LittleEndian.PutUint32(pcmData[i*4:(i+1)*4], uint32(samples[i]))
		}
	} else if format == "S24" {
		// Convert 32-bit int32 back to 24-bit PCM
		// Take only the lower 24 bits (sign-extended values are already correct)
		for i := 0; i < framesRead*sr.channels; i++ {
			val := samples[i]
			// Write 3 bytes (little-endian), taking only lower 24 bits
			pcmData[i*3] = byte(val)         // LSB
			pcmData[i*3+1] = byte(val >> 8)  // Middle byte
			pcmData[i*3+2] = byte(val >> 16) // MSB (bits 16-23, sign bit preserved)
		}
	} else {
		return 0, fmt.Errorf("unsupported format conversion: INT32 to %s", format)
	}

	return framesRead, nil
}

// readSamplesFloat32 reads float32 samples and converts to bytes (no switches in loop).
// scratch is a preallocated buffer to avoid allocations.
// Reads up to maxFrames (or all available if maxFrames is 0), non-blocking.
// For blocking reads, use ReadFrames instead.
func (sr *sampleRing) readSamplesFloat32(r *buffer.Ring[float32], pcmData []byte, format string, maxFrames int, scratch []float32) (int, error) {
	sr.mu.Lock()
	availableSamples := r.Len()
	sr.mu.Unlock()

	if availableSamples == 0 {
		return 0, nil
	}

	framesAvailable := availableSamples / sr.channels
	if framesAvailable == 0 {
		return 0, nil
	}

	// Limit to maxFrames if specified
	if maxFrames > 0 && framesAvailable > maxFrames {
		framesAvailable = maxFrames
	}

	samplesNeeded := framesAvailable * sr.channels
	if len(scratch) < samplesNeeded {
		samples := float32Pool.Get(samplesNeeded)
		defer float32Pool.Put(samples)
		return sr.readSamplesFloat32WithBuffer(r, pcmData, format, samples[:samplesNeeded], framesAvailable)
	}
	return sr.readSamplesFloat32WithBuffer(r, pcmData, format, scratch[:samplesNeeded], framesAvailable)
}

// readSamplesFloat32Blocking blocks until maxFrames are read
func (sr *sampleRing) readSamplesFloat32Blocking(r *buffer.Ring[float32], pcmData []byte, format string, samples []float32, maxFrames int) (int, error) {
	offset := 0
	samplesNeeded := maxFrames * sr.channels

	for offset < samplesNeeded {
		select {
		case <-sr.ctx.Done():
			return offset / sr.channels, sr.ctx.Err()
		default:
		}

		sr.mu.Lock()
		available := r.Len()
		if available == 0 {
			sr.mu.Unlock()
			select {
			case <-sr.notEmpty:
				// Buffer has data, continue loop
			case <-sr.ctx.Done():
				return offset / sr.channels, sr.ctx.Err()
			}
			continue
		}

		toRead := samplesNeeded - offset
		if toRead > available {
			toRead = available
		}

		n, err := r.Read(samples[offset : offset+toRead])
		if err != nil && err != io.EOF {
			sr.mu.Unlock()
			return offset / sr.channels, err
		}

		offset += n
		if n > 0 {
			sr.signalNotFull()
		}
		sr.mu.Unlock()
	}

	// Convert to bytes
	framesRead := maxFrames
	sampleSize := sampleSizeFromFormat(format)
	if len(pcmData) < framesRead*sr.channels*sampleSize {
		return 0, fmt.Errorf("insufficient output buffer")
	}

	if format == "F32" {
		for i := 0; i < framesRead*sr.channels; i++ {
			bits := uint32(samples[i])
			binary.LittleEndian.PutUint32(pcmData[i*4:(i+1)*4], bits)
		}
	} else if format == "S16" {
		maxVal := float32(32767.0)
		for i := 0; i < framesRead*sr.channels; i++ {
			val := int16(samples[i] * maxVal)
			if val > 32767 {
				val = 32767
			} else if val < -32768 {
				val = -32768
			}
			binary.LittleEndian.PutUint16(pcmData[i*2:(i+1)*2], uint16(val))
		}
	} else if format == "S32" {
		maxVal := float32(2147483648.0)
		for i := 0; i < framesRead*sr.channels; i++ {
			val := int32(samples[i] * maxVal)
			if val > 2147483647 {
				val = 2147483647
			} else if val < -2147483648 {
				val = -2147483648
			}
			binary.LittleEndian.PutUint32(pcmData[i*4:(i+1)*4], uint32(val))
		}
	} else {
		return 0, fmt.Errorf("unsupported format conversion: FP32 to %s", format)
	}

	return framesRead, nil
}

// readSamplesFloat32WithBuffer does the actual conversion (no switches in loop).
func (sr *sampleRing) readSamplesFloat32WithBuffer(r *buffer.Ring[float32], pcmData []byte, format string, samples []float32, framesAvailable int) (int, error) {
	sr.mu.Lock()
	n, err := r.Read(samples)
	if err != nil && err != io.EOF {
		sr.mu.Unlock()
		return 0, fmt.Errorf("failed to read from sampleRing: %w", err)
	}

	framesRead := n / sr.channels
	// Signal that buffer is no longer full
	if n > 0 {
		sr.signalNotFull()
	}
	sr.mu.Unlock()

	if framesRead == 0 {
		return 0, nil
	}

	sampleSize := sampleSizeFromFormat(format)
	if len(pcmData) < framesRead*sr.channels*sampleSize {
		return 0, fmt.Errorf("insufficient output buffer")
	}

	if format == "F32" {
		for i := 0; i < framesRead*sr.channels; i++ {
			bits := uint32(samples[i])
			binary.LittleEndian.PutUint32(pcmData[i*4:(i+1)*4], bits)
		}
	} else if format == "S16" {
		maxVal := float32(32767.0)
		for i := 0; i < framesRead*sr.channels; i++ {
			val := int16(samples[i] * maxVal)
			if val > 32767 {
				val = 32767
			} else if val < -32768 {
				val = -32768
			}
			binary.LittleEndian.PutUint16(pcmData[i*2:(i+1)*2], uint16(val))
		}
	} else if format == "S32" {
		maxVal := float32(2147483647.0)
		for i := 0; i < framesRead*sr.channels; i++ {
			val := int32(samples[i] * maxVal)
			if val > 2147483647 {
				val = 2147483647
			} else if val < -2147483648 {
				val = -2147483648
			}
			binary.LittleEndian.PutUint32(pcmData[i*4:(i+1)*4], uint32(val))
		}
	} else {
		return 0, fmt.Errorf("unsupported format conversion: FP32 to %s", format)
	}

	return framesRead, nil
}

// readSamplesUint8 reads uint8 samples and converts to bytes (no switches in loop).
// scratch is a preallocated buffer to avoid allocations.
// readSamplesUint8 reads uint8 samples and converts to bytes (no switches in loop).
// scratch is a preallocated buffer to avoid allocations.
// Reads up to maxFrames (or all available if maxFrames is 0), non-blocking.
// For blocking reads, use ReadFrames instead.
func (sr *sampleRing) readSamplesUint8(r *buffer.Ring[uint8], pcmData []byte, format string, maxFrames int, scratch []uint8) (int, error) {
	sr.mu.Lock()
	availableSamples := r.Len()
	sr.mu.Unlock()

	if availableSamples == 0 {
		return 0, nil
	}

	framesAvailable := availableSamples / sr.channels
	if framesAvailable == 0 {
		return 0, nil
	}

	// Limit to maxFrames if specified
	if maxFrames > 0 && framesAvailable > maxFrames {
		framesAvailable = maxFrames
	}

	samplesNeeded := framesAvailable * sr.channels
	if len(scratch) < samplesNeeded {
		samples := uint8Pool.Get(samplesNeeded)
		defer uint8Pool.Put(samples)
		return sr.readSamplesUint8WithBuffer(r, pcmData, format, samples[:samplesNeeded], framesAvailable)
	}
	return sr.readSamplesUint8WithBuffer(r, pcmData, format, scratch[:samplesNeeded], framesAvailable)
}

// readSamplesUint8Blocking blocks until maxFrames are read
func (sr *sampleRing) readSamplesUint8Blocking(r *buffer.Ring[uint8], pcmData []byte, format string, samples []uint8, maxFrames int) (int, error) {
	offset := 0
	samplesNeeded := maxFrames * sr.channels

	for offset < samplesNeeded {
		select {
		case <-sr.ctx.Done():
			return offset / sr.channels, sr.ctx.Err()
		default:
		}

		sr.mu.Lock()
		available := r.Len()
		if available == 0 {
			sr.mu.Unlock()
			select {
			case <-sr.notEmpty:
				// Buffer has data, continue loop
			case <-sr.ctx.Done():
				return offset / sr.channels, sr.ctx.Err()
			}
			continue
		}

		toRead := samplesNeeded - offset
		if toRead > available {
			toRead = available
		}

		n, err := r.Read(samples[offset : offset+toRead])
		if err != nil && err != io.EOF {
			sr.mu.Unlock()
			return offset / sr.channels, err
		}

		offset += n
		if n > 0 {
			sr.signalNotFull()
		}
		sr.mu.Unlock()
	}

	// Convert to bytes
	framesRead := maxFrames
	sampleSize := sampleSizeFromFormat(format)
	if len(pcmData) < framesRead*sr.channels*sampleSize {
		return 0, fmt.Errorf("insufficient output buffer")
	}

	if format == "U8" {
		copy(pcmData, samples[:framesRead*sr.channels])
	} else {
		return 0, fmt.Errorf("unsupported format conversion: UINT8 to %s", format)
	}

	return framesRead, nil
}

// readSamplesUint8WithBuffer does the actual conversion (no switches in loop).
func (sr *sampleRing) readSamplesUint8WithBuffer(r *buffer.Ring[uint8], pcmData []byte, format string, samples []uint8, framesAvailable int) (int, error) {
	sr.mu.Lock()
	n, err := r.Read(samples)
	if err != nil && err != io.EOF {
		sr.mu.Unlock()
		return 0, fmt.Errorf("failed to read from sampleRing: %w", err)
	}

	framesRead := n / sr.channels
	// Signal that buffer is no longer full
	if n > 0 {
		sr.signalNotFull()
	}
	sr.mu.Unlock()

	if framesRead == 0 {
		return 0, nil
	}

	sampleSize := sampleSizeFromFormat(format)
	if len(pcmData) < framesRead*sr.channels*sampleSize {
		return 0, fmt.Errorf("insufficient output buffer")
	}

	if format == "U8" {
		copy(pcmData, samples[:framesRead*sr.channels])
	} else {
		return 0, fmt.Errorf("unsupported format conversion: UINT8 to %s", format)
	}

	return framesRead, nil
}
