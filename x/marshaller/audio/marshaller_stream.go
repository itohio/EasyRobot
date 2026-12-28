// Mixed WAV and device output, and writing frame streams.

package audio

import (
	"context"
	"fmt"
	"io"
	"sync/atomic"
	"time"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
	tensortypes "github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/workers"
)

// writeMixedOutputs writes to both WAV file(s) and device(s).
func (m *Marshaller) writeMixedOutputs(t tensor.Tensor, cfg config) error {
	shape := t.Shape()
	if len(shape) != 2 {
		return types.NewError("marshal", "audio", "tensor must be 2D [frames, channels] for audio", nil)
	}

	// Write to WAV files
	if len(cfg.wav.paths) > 0 {
		if err := m.writeTensor(nil, t, cfg); err != nil {
			return err
		}
	}

	// Play to devices
	if len(cfg.device.deviceIDs) > 0 {
		if len(cfg.device.deviceIDs) == 1 {
			if err := m.playbackSingleDevice(cfg.device.deviceIDs[0], t, cfg); err != nil {
				return err
			}
		} else {
			if err := m.playbackMultipleDevices(cfg.device.deviceIDs, t, cfg); err != nil {
				return err
			}
		}
	}

	return nil
}

// writeFrameStream writes a frame stream to WAV file(s) and/or audio device(s).
func (m *Marshaller) writeFrameStream(w io.Writer, stream types.FrameStream, cfg config) error {
	// Check if we have devices configured
	if len(cfg.device.deviceIDs) > 0 {
		// Create devices for streaming
		devices := make([]deviceInterface, 0, len(cfg.device.deviceIDs))
		for _, id := range cfg.device.deviceIDs {
			dev, err := newAudioDevice(id, "playback", cfg.device, cfg.stream, cfg.ctx)
			if err != nil {
				for _, d := range devices {
					d.stop()
				}
				return types.NewError("marshal", "audio", fmt.Sprintf("failed to create device: %v", err), err)
			}
			devices = append(devices, dev)
		}

		// Register devices for flush
		m.devicesMu.Lock()
		m.activeDevices = append(m.activeDevices, devices...)
		m.devicesMu.Unlock()

		// Start all devices in parallel using worker pool for synchronized start
		if err := startCaptureDevices(devices, m.workerPool); err != nil {
			m.devicesMu.Lock()
			// Remove from active devices
			for _, dev := range devices {
				for i, active := range m.activeDevices {
					if active == dev {
						m.activeDevices = append(m.activeDevices[:i], m.activeDevices[i+1:]...)
						break
					}
				}
			}
			m.devicesMu.Unlock()
			for _, d := range devices {
				d.stop()
			}
			return types.NewError("marshal", "audio", fmt.Sprintf("failed to start devices: %v", err), err)
		}

		defer func() {
			for _, dev := range devices {
				dev.stop()
			}
			// Unregister devices
			m.devicesMu.Lock()
			for _, dev := range devices {
				for i, active := range m.activeDevices {
					if active == dev {
						m.activeDevices = append(m.activeDevices[:i], m.activeDevices[i+1:]...)
						break
					}
				}
			}
			m.devicesMu.Unlock()
		}()

		format := getDeviceFormat(devices[0])
		deviceChannels := make([]int, len(devices))
		totalDeviceChannels := 0
		for i, dev := range devices {
			channels := getDeviceChannels(dev)
			deviceChannels[i] = channels
			totalDeviceChannels += channels
		}

		// Stream frames to devices
		for frame := range stream.C {
			if len(frame.Tensors) == 0 {
				continue
			}

			t := frame.Tensors[0]
			if t.Empty() {
				continue
			}

			shape := t.Shape()
			if len(shape) != 2 {
				continue
			}

			tensorData := t.Data()
			if tensorData == nil {
				continue
			}

			chunkFrames := shape[0]
			tensorChannels := shape[1]

			// Distribute channels across devices in parallel using worker pool
			channelOffset := 0
			writeCallbacks := make([]workers.SimpleCallback, len(devices))
			for devIdx, dev := range devices {
				devIdx, dev, channelOffset := devIdx, dev, channelOffset // Capture for closure
				devChannels := deviceChannels[devIdx]

				writeCallbacks[devIdx] = func(ctx context.Context) error {
					// Extract channels for this device
					chunkData, err := extractDeviceChannels(tensorData, t.DataType(), 0, chunkFrames, channelOffset, devChannels, tensorChannels)
					if err != nil {
						return err
					}

					// Convert tensor to PCM
					pcmData, err := tensorToPCM(chunkData, format, devChannels, chunkFrames)
					if err != nil {
						return err
					}

					// Write to device
					return dev.writeFrame(pcmData)
				}

				channelOffset += devChannels
			}

			// Execute parallel writes
			writeCtx, writeCancel := context.WithTimeout(cfg.ctx, 100*time.Millisecond)
			if err := m.workerPool.Do(writeCtx, writeCallbacks...); err != nil {
				writeCancel()
				// Continue on error
			} else {
				writeCancel()
			}

			// Update statistics
			atomic.AddInt64(&m.stats.frames, int64(chunkFrames))
			atomic.AddInt64(&m.stats.bytes, int64(chunkFrames*totalDeviceChannels*sampleSizeFromFormat(format)))

			// Release frame if needed
			if cfg.ReleaseAfterProcessing {
				t.Release()
			}
		}

		return nil
	}

	// If only WAV files, accumulate frames and write to WAV
	if len(cfg.wav.paths) > 0 {
		// Accumulate all frames from stream
		var frameTensors []tensor.Tensor
		var totalFrames int
		var numChannels int
		var commonDtype tensortypes.DataType
		var sampleRate int

		// First pass: collect frames and determine format
		for frame := range stream.C {
			if len(frame.Tensors) == 0 {
				continue
			}

			t := frame.Tensors[0]
			if t.Empty() {
				continue
			}

			shape := t.Shape()
			if len(shape) != 2 {
				continue
			}

			frameTensors = append(frameTensors, t)
			totalFrames += shape[0]
			numChannels = shape[1]
			commonDtype = t.DataType()
			// Get sample rate from config
			sampleRate = cfg.wav.sampleRate
			if sampleRate == 0 {
				sampleRate = 48000 // default
			}
		}

		if len(frameTensors) == 0 {
			return types.NewError("marshal", "audio", "no frames in stream", nil)
		}

		// Combine all frames into single tensor
		combinedShape := tensor.NewShape(totalFrames, numChannels)
		combined := tensor.New(commonDtype, combinedShape)
		if combined.Empty() {
			return types.NewError("marshal", "audio", "failed to create combined tensor", nil)
		}

		combinedData := combined.Data()
		if combinedData == nil {
			return types.NewError("marshal", "audio", "combined tensor data is nil", nil)
		}

		// Copy frames into combined tensor
		frameOffset := 0
		for _, t := range frameTensors {
			tShape := t.Shape()
			frameCount := tShape[0]
			tData := t.Data()
			if tData == nil {
				continue
			}

			// Copy data based on dtype
			switch commonDtype {
			case tensortypes.INT16:
				dst := combinedData.([]int16)
				src := tData.([]int16)
				copy(dst[frameOffset*numChannels:(frameOffset+frameCount)*numChannels], src)
			case tensortypes.INT32:
				dst := combinedData.([]int32)
				src := tData.([]int32)
				copy(dst[frameOffset*numChannels:(frameOffset+frameCount)*numChannels], src)
			case tensortypes.FP32:
				dst := combinedData.([]float32)
				src := tData.([]float32)
				copy(dst[frameOffset*numChannels:(frameOffset+frameCount)*numChannels], src)
			case tensortypes.UINT8:
				dst := combinedData.([]uint8)
				src := tData.([]uint8)
				copy(dst[frameOffset*numChannels:(frameOffset+frameCount)*numChannels], src)
			default:
				return types.NewError("marshal", "audio", fmt.Sprintf("unsupported dtype: %v", commonDtype), nil)
			}

			frameOffset += frameCount

			// Release frame if needed
			if cfg.ReleaseAfterProcessing {
				t.Release()
			}
		}

		// Write combined tensor to WAV file
		return m.writeSingleWAV(cfg.wav.paths[0], combined, totalFrames, numChannels, sampleRate, cfg)
	}

	return types.NewError("marshal", "audio", "no outputs specified", nil)
}
