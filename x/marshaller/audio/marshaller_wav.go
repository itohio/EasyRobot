// WAV file output: writing one file and the per-format PCM encoders.

package audio

import (
	"fmt"
	"os"
	"sync/atomic"

	"github.com/go-audio/audio"
	"github.com/go-audio/wav"
	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
	tensortypes "github.com/itohio/EasyRobot/x/math/tensor/types"
)

// writeSingleWAV writes a tensor to a single WAV file.
func (m *Marshaller) writeSingleWAV(path string, t tensor.Tensor, numFrames, numChannels, sampleRate int, cfg config) error {
	// Open/create WAV file
	file, err := os.Create(path)
	if err != nil {
		return types.NewError("marshal", "audio", fmt.Sprintf("failed to create WAV file: %s", path), err)
	}
	defer file.Close()

	// Determine bit depth from tensor dtype
	bitDepth := 16 // default
	dtype := t.DataType()
	switch dtype {
	case tensortypes.UINT8, tensortypes.INT8:
		bitDepth = 8
	case tensortypes.INT16:
		bitDepth = 16
	case tensortypes.INT32:
		bitDepth = 32
	case tensortypes.FP32:
		bitDepth = 32 // Use 32-bit PCM for float
	default:
		bitDepth = 16 // Default to 16-bit
	}

	// Override with config if specified
	if cfg.wav.bitDepth > 0 {
		bitDepth = cfg.wav.bitDepth
	}

	// Create WAV encoder
	encoder := wav.NewEncoder(file, sampleRate, bitDepth, numChannels, 1)
	defer encoder.Close()

	// Get tensor data
	tensorData := t.Data()
	if tensorData == nil {
		return types.NewError("marshal", "audio", "tensor data is nil", nil)
	}

	// Convert tensor data to PCM and write
	switch dtype {
	case tensortypes.INT16:
		data := tensorData.([]int16)
		return m.writeInt16PCM(encoder, data, numFrames, numChannels)
	case tensortypes.INT32:
		data := tensorData.([]int32)
		return m.writeInt32PCM(encoder, data, numFrames, numChannels, bitDepth)
	case tensortypes.FP32:
		data := tensorData.([]float32)
		return m.writeFloat32PCM(encoder, data, numFrames, numChannels, bitDepth)
	case tensortypes.UINT8:
		data := tensorData.([]uint8)
		return m.writeUint8PCM(encoder, data, numFrames, numChannels)
	default:
		return types.NewError("marshal", "audio", fmt.Sprintf("unsupported tensor dtype: %v", dtype), nil)
	}
}

// writeInt16PCM writes int16 tensor data to WAV.
func (m *Marshaller) writeInt16PCM(encoder *wav.Encoder, data []int16, numFrames, numChannels int) error {
	// Get pooled buffer for frame data
	frameData := m.intPool.Get(numChannels)
	defer m.intPool.Put(frameData)

	for frame := 0; frame < numFrames; frame++ {
		for ch := 0; ch < numChannels; ch++ {
			frameData[ch] = int(data[frame*numChannels+ch])
		}
		buf := &audio.IntBuffer{
			Format: &audio.Format{
				NumChannels: numChannels,
				SampleRate:  encoder.SampleRate,
			},
			Data: frameData,
		}
		if err := encoder.Write(buf); err != nil {
			return types.NewError("marshal", "audio", fmt.Sprintf("failed to write frame %d", frame), err)
		}
	}

	// Update statistics
	atomic.AddInt64(&m.stats.frames, int64(numFrames))
	atomic.AddInt64(&m.stats.bytes, int64(numFrames*numChannels*2)) // int16 = 2 bytes

	return nil
}

// writeInt32PCM writes int32 tensor data to WAV.
func (m *Marshaller) writeInt32PCM(encoder *wav.Encoder, data []int32, numFrames, numChannels, bitDepth int) error {
	// Get pooled buffer for frame data
	frameData := m.intPool.Get(numChannels)
	defer m.intPool.Put(frameData)

	for frame := 0; frame < numFrames; frame++ {
		for ch := 0; ch < numChannels; ch++ {
			val := int(data[frame*numChannels+ch])
			// Clamp to bit depth range
			if bitDepth == 16 {
				if val > 32767 {
					val = 32767
				} else if val < -32768 {
					val = -32768
				}
			}
			frameData[ch] = val
		}
		buf := &audio.IntBuffer{
			Format: &audio.Format{
				NumChannels: numChannels,
				SampleRate:  encoder.SampleRate,
			},
			Data: frameData,
		}
		if err := encoder.Write(buf); err != nil {
			return types.NewError("marshal", "audio", fmt.Sprintf("failed to write frame %d", frame), err)
		}
	}

	// Update statistics
	atomic.AddInt64(&m.stats.frames, int64(numFrames))
	bytesPerSample := 4
	if bitDepth == 16 {
		bytesPerSample = 2
	}
	atomic.AddInt64(&m.stats.bytes, int64(numFrames*numChannels*bytesPerSample))

	return nil
}

// writeFloat32PCM writes float32 tensor data to WAV.
func (m *Marshaller) writeFloat32PCM(encoder *wav.Encoder, data []float32, numFrames, numChannels, bitDepth int) error {
	// Get pooled buffer for frame data
	frameData := m.intPool.Get(numChannels)
	defer m.intPool.Put(frameData)

	for frame := 0; frame < numFrames; frame++ {
		for ch := 0; ch < numChannels; ch++ {
			val := data[frame*numChannels+ch]
			// Convert float to int based on bit depth
			if bitDepth == 16 {
				intVal := int(val * 32767.0)
				if intVal > 32767 {
					intVal = 32767
				} else if intVal < -32768 {
					intVal = -32768
				}
				frameData[ch] = intVal
			} else if bitDepth == 32 {
				intVal := int(val * 2147483647.0)
				if intVal > 2147483647 {
					intVal = 2147483647
				} else if intVal < -2147483648 {
					intVal = -2147483648
				}
				frameData[ch] = intVal
			} else {
				// Default to 16-bit
				intVal := int(val * 32767.0)
				if intVal > 32767 {
					intVal = 32767
				} else if intVal < -32768 {
					intVal = -32768
				}
				frameData[ch] = intVal
			}
		}
		buf := &audio.IntBuffer{
			Format: &audio.Format{
				NumChannels: numChannels,
				SampleRate:  encoder.SampleRate,
			},
			Data: frameData,
		}
		if err := encoder.Write(buf); err != nil {
			return types.NewError("marshal", "audio", fmt.Sprintf("failed to write frame %d", frame), err)
		}
	}

	// Update statistics
	atomic.AddInt64(&m.stats.frames, int64(numFrames))
	bytesPerSample := 4
	if bitDepth == 16 {
		bytesPerSample = 2
	}
	atomic.AddInt64(&m.stats.bytes, int64(numFrames*numChannels*bytesPerSample))

	return nil
}

// writeUint8PCM writes uint8 tensor data to WAV.
func (m *Marshaller) writeUint8PCM(encoder *wav.Encoder, data []uint8, numFrames, numChannels int) error {
	// Get pooled buffer for frame data
	frameData := m.intPool.Get(numChannels)
	defer m.intPool.Put(frameData)

	for frame := 0; frame < numFrames; frame++ {
		for ch := 0; ch < numChannels; ch++ {
			// Convert from [0, 255] to signed [-128, 127] for WAV
			frameData[ch] = int(data[frame*numChannels+ch]) - 128
		}
		buf := &audio.IntBuffer{
			Format: &audio.Format{
				NumChannels: numChannels,
				SampleRate:  encoder.SampleRate,
			},
			Data: frameData,
		}
		if err := encoder.Write(buf); err != nil {
			return types.NewError("marshal", "audio", fmt.Sprintf("failed to write frame %d", frame), err)
		}
	}

	// Update statistics
	atomic.AddInt64(&m.stats.frames, int64(numFrames))
	atomic.AddInt64(&m.stats.bytes, int64(numFrames*numChannels)) // uint8 = 1 byte

	return nil
}
