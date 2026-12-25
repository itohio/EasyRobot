// Tensor-frame access to sampleRing: ReadFrames and WriteFrames with their dtype conversions.

package audio

import (
	"fmt"
	"io"

	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/marshaller/types"
	convtypes "github.com/itohio/EasyRobot/x/types"
)

// ReadFrames reads frames directly into a preallocated tensor.
// Validates that tensor dtype matches sample type.
// Blocks until all requested frames are read (waits if buffer is empty).
// Returns the number of frames read.
func (sr *sampleRing) ReadFrames(t types.Tensor, numFrames int) (int, error) {
	if t == nil || t.Empty() {
		return 0, fmt.Errorf("tensor is nil or empty")
	}

	// Validate tensor shape
	shape := t.Shape()
	if len(shape) != 2 {
		return 0, fmt.Errorf("tensor must be 2D [frames, channels] for audio")
	}

	tensorChannels := shape[1]
	if tensorChannels != sr.channels {
		return 0, fmt.Errorf("channel count mismatch: tensor has %d channels, sampleRing expects %d", tensorChannels, sr.channels)
	}

	// Ensure tensor has enough capacity
	tensorFrames := shape[0]
	if tensorFrames < numFrames {
		numFrames = tensorFrames
	}

	if numFrames == 0 {
		return 0, nil
	}

	samplesNeeded := numFrames * sr.channels
	tensorData := t.Data()
	if tensorData == nil {
		return 0, fmt.Errorf("tensor data is nil")
	}

	// Read all samples, blocking if buffer is empty
	offset := 0
	for offset < samplesNeeded {
		// Check context before acquiring lock
		select {
		case <-sr.ctx.Done():
			return offset / sr.channels, sr.ctx.Err()
		default:
		}

		sr.mu.Lock()
		// Check if buffer has data
		available := sr.Len()

		if available == 0 {
			// Buffer is empty, wait for data
			sr.mu.Unlock()
			select {
			case <-sr.notEmpty:
				// Buffer has data, continue loop
			case <-sr.ctx.Done():
				return offset / sr.channels, sr.ctx.Err()
			}
			continue
		}

		// Calculate how much we can read
		toRead := samplesNeeded - offset
		if toRead > available {
			toRead = available
		}

		// Read data
		var n int
		var err error
		if t.DataType() == sr.dtype {
			// Fast path: types match
			switch r := sr.ring.(type) {
			case *buffer.Ring[int16]:
				data := tensorData.([]int16)
				n, err = r.Read(data[offset : offset+toRead])
			case *buffer.Ring[int32]:
				data := tensorData.([]int32)
				n, err = r.Read(data[offset : offset+toRead])
			case *buffer.Ring[float32]:
				data := tensorData.([]float32)
				n, err = r.Read(data[offset : offset+toRead])
			case *buffer.Ring[uint8]:
				data := tensorData.([]uint8)
				n, err = r.Read(data[offset : offset+toRead])
			}
		} else {
			// Slow path: convert types - read into temp buffer then convert
			sr.mu.Unlock()
			return sr.readFramesWithConversion(t, offset, samplesNeeded, numFrames)
		}

		if err != nil && err != io.EOF {
			sr.mu.Unlock()
			return offset / sr.channels, err
		}

		offset += n
		// Signal that buffer is no longer full
		if n > 0 {
			sr.signalNotFull()
		}
		sr.mu.Unlock()
	}

	return numFrames, nil
}

// readFramesWithConversion handles reading when types don't match
func (sr *sampleRing) readFramesWithConversion(t types.Tensor, offset, samplesNeeded, numFrames int) (int, error) {
	// Read in chunks with blocking
	tensorData := t.Data()
	readOffset := 0
	for readOffset < samplesNeeded {
		select {
		case <-sr.ctx.Done():
			return readOffset / sr.channels, sr.ctx.Err()
		default:
		}

		sr.mu.Lock()
		available := sr.Len()

		if available == 0 {
			sr.mu.Unlock()
			select {
			case <-sr.notEmpty:
				// Buffer has data, continue loop
			case <-sr.ctx.Done():
				return readOffset / sr.channels, sr.ctx.Err()
			}
			continue
		}

		toRead := samplesNeeded - readOffset
		if toRead > available {
			toRead = available
		}

		// Read into temp buffer and convert
		var n int
		var err error
		switch r := sr.ring.(type) {
		case *buffer.Ring[int16]:
			tempBuf := int16Pool.Get(toRead)
			n, err = r.Read(tempBuf[:toRead])
			if err == nil || err == io.EOF {
				convtypes.ConvertAny(tensorData, tempBuf[:n])
			}
			int16Pool.Put(tempBuf)
		case *buffer.Ring[int32]:
			tempBuf := int32Pool.Get(toRead)
			n, err = r.Read(tempBuf[:toRead])
			if err == nil || err == io.EOF {
				convtypes.ConvertAny(tensorData, tempBuf[:n])
			}
			int32Pool.Put(tempBuf)
		case *buffer.Ring[float32]:
			tempBuf := float32Pool.Get(toRead)
			n, err = r.Read(tempBuf[:toRead])
			if err == nil || err == io.EOF {
				convtypes.ConvertAny(tensorData, tempBuf[:n])
			}
			float32Pool.Put(tempBuf)
		case *buffer.Ring[uint8]:
			tempBuf := uint8Pool.Get(toRead)
			n, err = r.Read(tempBuf[:toRead])
			if err == nil || err == io.EOF {
				convtypes.ConvertAny(tensorData, tempBuf[:n])
			}
			uint8Pool.Put(tempBuf)
		}

		if err != nil && err != io.EOF {
			sr.mu.Unlock()
			return readOffset / sr.channels, err
		}

		readOffset += n
		if n > 0 {
			sr.signalNotFull()
		}
		sr.mu.Unlock()
	}

	return numFrames, nil
}

// WriteFrames writes frames from a tensor directly to the ring buffer.
// Converts from tensor type to sampleRing type automatically.
// Blocks until all data is written (waits if buffer is full).
// Returns the number of frames written.
func (sr *sampleRing) WriteFrames(t types.Tensor) (int, error) {
	if t == nil || t.Empty() {
		return 0, fmt.Errorf("tensor is nil or empty")
	}

	// Validate tensor shape
	shape := t.Shape()
	if len(shape) != 2 {
		return 0, fmt.Errorf("tensor must be 2D [frames, channels] for audio")
	}

	tensorChannels := shape[1]
	if tensorChannels != sr.channels {
		return 0, fmt.Errorf("channel count mismatch: tensor has %d channels, sampleRing expects %d", tensorChannels, sr.channels)
	}

	frames := shape[0]
	if frames == 0 {
		return 0, nil
	}

	samplesNeeded := frames * sr.channels
	tensorData := t.Data()
	if tensorData == nil {
		return 0, fmt.Errorf("tensor data is nil")
	}

	// Write all samples, blocking if buffer is full
	offset := 0
	for offset < samplesNeeded {
		select {
		case <-sr.ctx.Done():
			return offset / sr.channels, sr.ctx.Err()
		default:
		}

		// Check context before acquiring lock
		select {
		case <-sr.ctx.Done():
			return offset / sr.channels, sr.ctx.Err()
		default:
		}

		sr.mu.Lock()
		// Check if buffer has space
		available := sr.Available()

		if available == 0 {
			// Buffer is full, wait for space
			sr.mu.Unlock()
			select {
			case <-sr.notFull:
				// Buffer has space, continue loop
			case <-sr.ctx.Done():
				return offset / sr.channels, sr.ctx.Err()
			}
			continue
		}

		// Calculate how much we can write
		toWrite := samplesNeeded - offset
		if toWrite > available {
			toWrite = available
		}

		// Write data
		var n int
		var err error
		if t.DataType() == sr.dtype {
			// Fast path: types match
			switch r := sr.ring.(type) {
			case *buffer.Ring[int16]:
				data := tensorData.([]int16)
				n, err = r.Write(data[offset : offset+toWrite])
			case *buffer.Ring[int32]:
				data := tensorData.([]int32)
				n, err = r.Write(data[offset : offset+toWrite])
			case *buffer.Ring[float32]:
				data := tensorData.([]float32)
				n, err = r.Write(data[offset : offset+toWrite])
			case *buffer.Ring[uint8]:
				data := tensorData.([]uint8)
				n, err = r.Write(data[offset : offset+toWrite])
			}
		} else {
			// Slow path: convert types
			// This is more complex, so we'll write in chunks
			// For now, let's use the existing conversion logic
			// TODO: optimize this path
			sr.mu.Unlock()
			return sr.writeFramesWithConversion(t, offset, samplesNeeded)
		}

		if err != nil && err != io.ErrShortWrite {
			sr.mu.Unlock()
			return offset / sr.channels, err
		}

		offset += n
		// Signal that buffer is no longer empty
		if n > 0 {
			sr.signalNotEmpty()
		}
		sr.mu.Unlock()
	}

	return frames, nil
}

// writeFramesWithConversion handles writing when types don't match
func (sr *sampleRing) writeFramesWithConversion(t types.Tensor, offset, samplesNeeded int) (int, error) {
	tensorData := t.Data()
	writeOffset := 0
	for writeOffset < samplesNeeded {
		select {
		case <-sr.ctx.Done():
			return writeOffset / sr.channels, sr.ctx.Err()
		default:
		}

		sr.mu.Lock()
		available := sr.Available()

		if available == 0 {
			sr.mu.Unlock()
			select {
			case <-sr.notFull:
				// Buffer has space, continue loop
			case <-sr.ctx.Done():
				return writeOffset / sr.channels, sr.ctx.Err()
			}
			continue
		}

		toWrite := samplesNeeded - writeOffset
		if toWrite > available {
			toWrite = available
		}

		// Convert and write
		var n int
		var err error
		switch r := sr.ring.(type) {
		case *buffer.Ring[int16]:
			tempBuf := int16Pool.Get(toWrite)
			convtypes.ConvertAny(tempBuf[:toWrite], tensorData)
			n, err = r.Write(tempBuf[:toWrite])
			int16Pool.Put(tempBuf)
		case *buffer.Ring[int32]:
			tempBuf := int32Pool.Get(toWrite)
			convtypes.ConvertAny(tempBuf[:toWrite], tensorData)
			n, err = r.Write(tempBuf[:toWrite])
			int32Pool.Put(tempBuf)
		case *buffer.Ring[float32]:
			tempBuf := float32Pool.Get(toWrite)
			convtypes.ConvertAny(tempBuf[:toWrite], tensorData)
			n, err = r.Write(tempBuf[:toWrite])
			float32Pool.Put(tempBuf)
		case *buffer.Ring[uint8]:
			tempBuf := uint8Pool.Get(toWrite)
			convtypes.ConvertAny(tempBuf[:toWrite], tensorData)
			n, err = r.Write(tempBuf[:toWrite])
			uint8Pool.Put(tempBuf)
		}

		if err != nil && err != io.ErrShortWrite {
			sr.mu.Unlock()
			return writeOffset / sr.channels, err
		}

		writeOffset += n
		if n > 0 {
			sr.signalNotEmpty()
		}
		sr.mu.Unlock()
	}

	return (samplesNeeded) / sr.channels, nil
}
