// PCM writes into sampleRing (WriteSamples and the per-dtype writers).

package audio

import (
	"encoding/binary"
	"fmt"
	"io"

	"github.com/itohio/EasyRobot/x/buffer"
)

// WriteSamples converts bytes to samples and writes to the ring buffer (non-blocking).
// Writes as much as possible, drops remainder if buffer is full.
// Uses type dispatch pattern - no switches in hot loops.
// scratch buffers are preallocated to avoid allocations.
func (sr *sampleRing) WriteSamples(pcmData []byte, format string, scratchInt16 []int16, scratchInt32 []int32, scratchFloat32 []float32, scratchUint8 []uint8) (int, error) {
	switch r := sr.ring.(type) {
	case *buffer.Ring[int16]:
		return sr.writeSamplesInt16(r, pcmData, format, scratchInt16)
	case *buffer.Ring[int32]:
		return sr.writeSamplesInt32(r, pcmData, format, scratchInt32)
	case *buffer.Ring[float32]:
		return sr.writeSamplesFloat32(r, pcmData, format, scratchFloat32)
	case *buffer.Ring[uint8]:
		return sr.writeSamplesUint8(r, pcmData, format, scratchUint8)
	default:
		return 0, fmt.Errorf("unsupported sample type: %v", sr.dtype)
	}
}

// writeSamplesInt16 converts bytes to int16 samples and writes (no switches in loop).
// scratch is a preallocated buffer to avoid allocations.
func (sr *sampleRing) writeSamplesInt16(r *buffer.Ring[int16], pcmData []byte, format string, scratch []int16) (int, error) {
	sampleSize := sampleSizeFromFormat(format)
	if len(pcmData) < sampleSize*sr.channels {
		return 0, fmt.Errorf("insufficient PCM data")
	}

	frames := len(pcmData) / (sampleSize * sr.channels)
	if frames == 0 {
		return 0, nil
	}

	samplesNeeded := frames * sr.channels
	if len(scratch) < samplesNeeded {
		// Fallback to pool if scratch too small
		samples := int16Pool.Get(samplesNeeded)
		defer int16Pool.Put(samples)
		return sr.writeSamplesInt16WithBuffer(r, pcmData, format, samples[:samplesNeeded], frames)
	}

	return sr.writeSamplesInt16WithBuffer(r, pcmData, format, scratch[:samplesNeeded], frames)
}

// writeSamplesInt16WithBuffer does the actual conversion (no switches in loop).
// Non-blocking: writes as much as possible, drops remainder if buffer full.
func (sr *sampleRing) writeSamplesInt16WithBuffer(r *buffer.Ring[int16], pcmData []byte, format string, samples []int16, frames int) (int, error) {
	if format == "S16" {
		for i := 0; i < frames*sr.channels; i++ {
			samples[i] = int16(binary.LittleEndian.Uint16(pcmData[i*2 : (i+1)*2]))
		}
	} else {
		return 0, fmt.Errorf("unsupported format conversion: %s to INT16", format)
	}

	// Write non-blocking - write as much as possible, drop remainder if buffer full
	samplesNeeded := frames * sr.channels
	sr.mu.Lock()
	available := r.Available()
	if available == 0 {
		// Buffer full - drop all samples
		sr.mu.Unlock()
		return 0, nil
	}

	toWrite := samplesNeeded
	if toWrite > available {
		toWrite = available
	}

	n, err := r.Write(samples[:toWrite])
	if err != nil && err != io.ErrShortWrite {
		sr.mu.Unlock()
		return 0, err
	}

	framesWritten := n / sr.channels
	if n > 0 {
		sr.signalNotEmpty()
	}
	sr.mu.Unlock()

	return framesWritten, nil
}

// writeSamplesInt32 converts bytes to int32 samples and writes (no switches in loop).
// scratch is a preallocated buffer to avoid allocations.
func (sr *sampleRing) writeSamplesInt32(r *buffer.Ring[int32], pcmData []byte, format string, scratch []int32) (int, error) {
	sampleSize := sampleSizeFromFormat(format)
	if len(pcmData) < sampleSize*sr.channels {
		return 0, fmt.Errorf("insufficient PCM data")
	}

	frames := len(pcmData) / (sampleSize * sr.channels)
	if frames == 0 {
		return 0, nil
	}

	samplesNeeded := frames * sr.channels
	if len(scratch) < samplesNeeded {
		// Fallback to pool if scratch too small
		samples := int32Pool.Get(samplesNeeded)
		defer int32Pool.Put(samples)
		return sr.writeSamplesInt32WithBuffer(r, pcmData, format, samples[:samplesNeeded], frames)
	}

	return sr.writeSamplesInt32WithBuffer(r, pcmData, format, scratch[:samplesNeeded], frames)
}

// writeSamplesInt32WithBuffer does the actual conversion (no switches in loop).
func (sr *sampleRing) writeSamplesInt32WithBuffer(r *buffer.Ring[int32], pcmData []byte, format string, samples []int32, frames int) (int, error) {

	if format == "S32" {
		for i := 0; i < frames*sr.channels; i++ {
			samples[i] = int32(binary.LittleEndian.Uint32(pcmData[i*4 : (i+1)*4]))
		}
	} else if format == "S24" {
		// Convert 24-bit PCM to 32-bit int32 with proper sign extension
		// 24-bit samples are stored in 3 bytes (little-endian)
		// We expand them to 32-bit by sign-extending the MSB
		for i := 0; i < frames*sr.channels; i++ {
			// Read 3 bytes (little-endian)
			b0 := uint32(pcmData[i*3])   // LSB
			b1 := uint32(pcmData[i*3+1]) // Middle byte
			b2 := uint32(pcmData[i*3+2]) // MSB (sign bit is bit 7)

			// Combine bytes: b0 | (b1 << 8) | (b2 << 16)
			val := int32(b0 | (b1 << 8) | (b2 << 16))

			// Sign extend: if MSB of b2 is set (negative), extend sign to 32-bit
			if (b2 & 0x80) != 0 {
				// Sign extend: set bits 24-31 to 1
				val |= ^int32(0xFFFFFF) // 0xFFFFFF00
			}
			samples[i] = val
		}
	} else {
		return 0, fmt.Errorf("unsupported format conversion: %s to INT32", format)
	}

	// Write non-blocking - write as much as possible, drop remainder if buffer full
	samplesNeeded := frames * sr.channels
	sr.mu.Lock()
	available := r.Available()
	if available == 0 {
		// Buffer full - drop all samples
		sr.mu.Unlock()
		return 0, nil
	}

	toWrite := samplesNeeded
	if toWrite > available {
		toWrite = available
	}

	n, err := r.Write(samples[:toWrite])
	if err != nil && err != io.ErrShortWrite {
		sr.mu.Unlock()
		return 0, err
	}

	framesWritten := n / sr.channels
	if n > 0 {
		sr.signalNotEmpty()
	}
	sr.mu.Unlock()

	return framesWritten, nil
}

// writeSamplesFloat32 converts bytes to float32 samples and writes (no switches in loop).
// scratch is a preallocated buffer to avoid allocations.
func (sr *sampleRing) writeSamplesFloat32(r *buffer.Ring[float32], pcmData []byte, format string, scratch []float32) (int, error) {
	sampleSize := sampleSizeFromFormat(format)
	if len(pcmData) < sampleSize*sr.channels {
		return 0, fmt.Errorf("insufficient PCM data")
	}

	frames := len(pcmData) / (sampleSize * sr.channels)
	if frames == 0 {
		return 0, nil
	}

	samplesNeeded := frames * sr.channels
	if len(scratch) < samplesNeeded {
		// Fallback to pool if scratch too small
		samples := float32Pool.Get(samplesNeeded)
		defer float32Pool.Put(samples)
		return sr.writeSamplesFloat32WithBuffer(r, pcmData, format, samples[:samplesNeeded], frames)
	}

	return sr.writeSamplesFloat32WithBuffer(r, pcmData, format, scratch[:samplesNeeded], frames)
}

// writeSamplesFloat32WithBuffer does the actual conversion (no switches in loop).
func (sr *sampleRing) writeSamplesFloat32WithBuffer(r *buffer.Ring[float32], pcmData []byte, format string, samples []float32, frames int) (int, error) {

	if format == "F32" {
		for i := 0; i < frames*sr.channels; i++ {
			bits := binary.LittleEndian.Uint32(pcmData[i*4 : (i+1)*4])
			samples[i] = float32(bits)
		}
	} else if format == "S16" {
		maxVal := float32(32768.0)
		for i := 0; i < frames*sr.channels; i++ {
			val := int16(binary.LittleEndian.Uint16(pcmData[i*2 : (i+1)*2]))
			samples[i] = float32(val) / maxVal
		}
	} else if format == "S32" {
		maxVal := float32(2147483648.0)
		for i := 0; i < frames*sr.channels; i++ {
			val := int32(binary.LittleEndian.Uint32(pcmData[i*4 : (i+1)*4]))
			samples[i] = float32(val) / maxVal
		}
	} else {
		return 0, fmt.Errorf("unsupported format conversion: %s to FP32", format)
	}

	// Write non-blocking - write as much as possible, drop remainder if buffer full
	samplesNeeded := frames * sr.channels
	sr.mu.Lock()
	available := r.Available()
	if available == 0 {
		// Buffer full - drop all samples
		sr.mu.Unlock()
		return 0, nil
	}

	toWrite := samplesNeeded
	if toWrite > available {
		toWrite = available
	}

	n, err := r.Write(samples[:toWrite])
	if err != nil && err != io.ErrShortWrite {
		sr.mu.Unlock()
		return 0, err
	}

	framesWritten := n / sr.channels
	if n > 0 {
		sr.signalNotEmpty()
	}
	sr.mu.Unlock()

	return framesWritten, nil
}

// writeSamplesUint8 converts bytes to uint8 samples and writes (no switches in loop).
// scratch is a preallocated buffer to avoid allocations.
func (sr *sampleRing) writeSamplesUint8(r *buffer.Ring[uint8], pcmData []byte, format string, scratch []uint8) (int, error) {
	sampleSize := sampleSizeFromFormat(format)
	if len(pcmData) < sampleSize*sr.channels {
		return 0, fmt.Errorf("insufficient PCM data")
	}

	frames := len(pcmData) / (sampleSize * sr.channels)
	if frames == 0 {
		return 0, nil
	}

	samplesNeeded := frames * sr.channels
	if len(scratch) < samplesNeeded {
		// Fallback to pool if scratch too small
		samples := uint8Pool.Get(samplesNeeded)
		defer uint8Pool.Put(samples)
		return sr.writeSamplesUint8WithBuffer(r, pcmData, format, samples[:samplesNeeded], frames)
	}

	return sr.writeSamplesUint8WithBuffer(r, pcmData, format, scratch[:samplesNeeded], frames)
}

// writeSamplesUint8WithBuffer does the actual conversion (no switches in loop).
func (sr *sampleRing) writeSamplesUint8WithBuffer(r *buffer.Ring[uint8], pcmData []byte, format string, samples []uint8, frames int) (int, error) {

	if format == "U8" {
		copy(samples, pcmData[:frames*sr.channels])
	} else {
		return 0, fmt.Errorf("unsupported format conversion: %s to UINT8", format)
	}

	// Write non-blocking - write as much as possible, drop remainder if buffer full
	samplesNeeded := frames * sr.channels
	sr.mu.Lock()
	available := r.Available()
	if available == 0 {
		// Buffer full - drop all samples
		sr.mu.Unlock()
		return 0, nil
	}

	toWrite := samplesNeeded
	if toWrite > available {
		toWrite = available
	}

	n, err := r.Write(samples[:toWrite])
	if err != nil && err != io.ErrShortWrite {
		sr.mu.Unlock()
		return 0, err
	}

	framesWritten := n / sr.channels
	if n > 0 {
		sr.signalNotEmpty()
	}
	sr.mu.Unlock()

	return framesWritten, nil
}
