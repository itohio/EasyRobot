// Device playback of a whole tensor: one device or several in parallel.

package audio

import (
	"fmt"
	"sync/atomic"
	"time"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
)

// playbackSingleDevice plays tensor to a single audio device.
// Handles channel extraction, dtype conversion, and sample rate matching.
func (m *Marshaller) playbackSingleDevice(deviceID string, t tensor.Tensor, cfg config) error {
	if t.Empty() {
		return types.NewError("marshal", "audio", "empty tensor", nil)
	}

	shape := t.Shape()
	if len(shape) != 2 {
		return types.NewError("marshal", "audio", "tensor must be 2D [frames, channels] for audio", nil)
	}

	// Create device
	dev, err := newAudioDevice(deviceID, "playback", cfg.device, cfg.stream, cfg.ctx)
	if err != nil {
		return types.NewError("marshal", "audio", fmt.Sprintf("failed to create device: %v", err), err)
	}

	// Start device
	if err := dev.start(); err != nil {
		return types.NewError("marshal", "audio", fmt.Sprintf("failed to start device: %v", err), err)
	}
	defer dev.stop()

	// Get device properties
	deviceSampleRate := getDeviceSampleRate(dev)
	deviceChannels := getDeviceChannels(dev)
	if cfg.device.channels > 0 {
		deviceChannels = cfg.device.channels // Use configured channels if specified
	}
	deviceDtype := getDeviceDtype(dev)
	wavSampleRate := cfg.device.sampleRate
	if wavSampleRate == 0 {
		wavSampleRate = deviceSampleRate // Use device rate if not specified
	}

	// Process tensor: extract channels, convert dtype, match sample rate
	processedTensor := t
	var intermediateTensors []tensor.Tensor // Track tensors we created for cleanup

	// Step 1: Extract first N channels and zero-pad if needed
	if shape[1] != deviceChannels {
		var newTensor tensor.Tensor
		newTensor, err = extractChannelsAndPad(processedTensor, deviceChannels, nil)
		if err != nil {
			return types.NewError("marshal", "audio", fmt.Sprintf("failed to extract channels: %v", err), err)
		}
		if newTensor != nil && !newTensor.Empty() {
			intermediateTensors = append(intermediateTensors, newTensor)
			processedTensor = newTensor
		}
	}

	// Step 2: Convert dtype if needed
	if processedTensor.DataType() != deviceDtype {
		newTensor, err := convertTensorDtype(processedTensor, deviceDtype)
		if err != nil {
			// Cleanup intermediate tensors
			for _, it := range intermediateTensors {
				var tensorInterface tensor.Tensor = it
				if releaser, ok := tensorInterface.(types.Releaser); ok {
					releaser.Release()
				}
			}
			return types.NewError("marshal", "audio", fmt.Sprintf("failed to convert dtype: %v", err), err)
		}
		if newTensor != nil && !newTensor.Empty() {
			intermediateTensors = append(intermediateTensors, newTensor)
			processedTensor = newTensor
		}
	}

	// Step 3: Match sample rate if needed
	if wavSampleRate != deviceSampleRate {
		newTensor, err := matchSampleRate(processedTensor, wavSampleRate, deviceSampleRate)
		if err != nil {
			// Cleanup intermediate tensors
			for _, it := range intermediateTensors {
				var tensorInterface tensor.Tensor = it
				if releaser, ok := tensorInterface.(types.Releaser); ok {
					releaser.Release()
				}
			}
			return types.NewError("marshal", "audio", fmt.Sprintf("failed to match sample rate: %v", err), err)
		}
		if newTensor != nil && !newTensor.Empty() {
			intermediateTensors = append(intermediateTensors, newTensor)
			processedTensor = newTensor
		}
	}

	// Step 4: Write directly to device sampleRing using writeSamples
	// Write in chunks for efficiency
	frameSize := cfg.stream.frameSize
	if frameSize == 0 {
		frameSize = 1024
	}

	finalShape := processedTensor.Shape()
	numFrames := finalShape[0]

	// Reuse chunk tensor for efficiency
	chunkShape := tensor.NewShape(frameSize, deviceChannels)
	chunkTensor := tensor.New(deviceDtype, chunkShape)
	defer func() {
		if !chunkTensor.Empty() {
			var tensorInterface tensor.Tensor = chunkTensor
			if releaser, ok := tensorInterface.(types.Releaser); ok {
				releaser.Release()
			}
		}
	}()

	for frameOffset := 0; frameOffset < numFrames; frameOffset += frameSize {
		select {
		case <-cfg.ctx.Done():
			return cfg.ctx.Err()
		default:
		}

		// Calculate actual frame count for this chunk
		chunkFrames := frameSize
		if frameOffset+chunkFrames > numFrames {
			chunkFrames = numFrames - frameOffset
			// Resize chunk tensor if needed
			if chunkFrames < frameSize {
				chunkShape = tensor.NewShape(chunkFrames, deviceChannels)
				if !chunkTensor.Empty() {
					var tensorInterface tensor.Tensor = chunkTensor
					if releaser, ok := tensorInterface.(types.Releaser); ok {
						releaser.Release()
					}
				}
				chunkTensor = tensor.New(deviceDtype, chunkShape)
			}
		}

		// Extract chunk (create view/copy)
		chunkData, err := extractTensorChunk(processedTensor.Data(), deviceDtype, frameOffset, chunkFrames, deviceChannels)
		if err != nil {
			return types.NewError("marshal", "audio", fmt.Sprintf("failed to extract chunk: %v", err), err)
		}

		// Copy to chunk tensor
		if err := copyToTensor(chunkTensor, chunkData); err != nil {
			return types.NewError("marshal", "audio", fmt.Sprintf("failed to copy chunk: %v", err), err)
		}

		// Write directly to device sampleRing
		if err := dev.(*malgoDevice).writeSamples(chunkTensor); err != nil {
			return types.NewError("marshal", "audio", fmt.Sprintf("failed to write samples: %v", err), err)
		}

		// Update statistics
		atomic.AddInt64(&m.stats.frames, int64(chunkFrames))
		atomic.AddInt64(&m.stats.bytes, int64(chunkFrames*deviceChannels*sampleSizeFromFormat(getDeviceFormat(dev))))
	}

	// Cleanup intermediate tensors (but keep the final processedTensor until we're done)
	// We don't release processedTensor here because it might still be needed
	// The caller is responsible for releasing the original tensor t
	defer func() {
		for _, it := range intermediateTensors {
			// Only release if it's not the final processedTensor
			// We can't compare directly, so we check if it's empty or use pointer comparison
			if !it.Empty() {
				var tensorInterface tensor.Tensor = it
				if releaser, ok := tensorInterface.(types.Releaser); ok {
					releaser.Release()
				}
			}
		}
	}()

	return nil
}

// playbackMultipleDevices distributes tensor channels across multiple devices.
func (m *Marshaller) playbackMultipleDevices(deviceIDs []string, t tensor.Tensor, cfg config) error {
	if t.Empty() {
		return types.NewError("marshal", "audio", "empty tensor", nil)
	}

	shape := t.Shape()
	if len(shape) != 2 {
		return types.NewError("marshal", "audio", "tensor must be 2D [frames, channels] for audio", nil)
	}

	numFrames := shape[0]
	numChannels := shape[1]

	if len(deviceIDs) == 0 {
		return types.NewError("marshal", "audio", "no device IDs provided", nil)
	}

	// Create all devices
	devices := make([]deviceInterface, 0, len(deviceIDs))
	deviceChannels := make([]int, 0, len(deviceIDs))
	totalDeviceChannels := 0

	for _, id := range deviceIDs {
		dev, err := newAudioDevice(id, "playback", cfg.device, cfg.stream, cfg.ctx)
		if err != nil {
			// Cleanup
			for _, d := range devices {
				d.stop()
			}
			return types.NewError("marshal", "audio", fmt.Sprintf("failed to create device %s: %v", id, err), err)
		}
		devices = append(devices, dev)
		channels := getDeviceChannels(dev)
		deviceChannels = append(deviceChannels, channels)
		totalDeviceChannels += channels
	}

	// Verify channel count
	if numChannels != totalDeviceChannels {
		// Cleanup
		for _, dev := range devices {
			dev.stop()
		}
		return types.NewError("marshal", "audio",
			fmt.Sprintf("channel mismatch: tensor has %d channels, devices total %d", numChannels, totalDeviceChannels), nil)
	}

	// Start all devices
	for _, dev := range devices {
		if err := dev.start(); err != nil {
			// Cleanup
			for _, d := range devices {
				d.stop()
			}
			return types.NewError("marshal", "audio", fmt.Sprintf("failed to start device: %v", err), err)
		}
	}

	// Synchronize: Wait for all devices to be ready before starting playback
	// This ensures all devices are initialized and ready to play simultaneously
	time.Sleep(100 * time.Millisecond)

	defer func() {
		for _, dev := range devices {
			dev.stop()
		}
	}()

	// Verify all devices have same sample rate
	commonSampleRate := getDeviceSampleRate(devices[0])
	for i, dev := range devices {
		if getDeviceSampleRate(dev) != commonSampleRate {
			return types.NewError("marshal", "audio",
				fmt.Sprintf("sample rate mismatch: device %d has %d Hz, expected %d Hz", i, getDeviceSampleRate(dev), commonSampleRate), nil)
		}
	}

	// Get device format
	format := getDeviceFormat(devices[0])

	// Get tensor data
	tensorData := t.Data()
	if tensorData == nil {
		return types.NewError("marshal", "audio", "tensor data is nil", nil)
	}

	// Write frames to all devices in lockstep
	frameSize := cfg.stream.frameSize
	if frameSize == 0 {
		frameSize = 1024
	}

	for frameOffset := 0; frameOffset < numFrames; frameOffset += frameSize {
		select {
		case <-cfg.ctx.Done():
			return cfg.ctx.Err()
		default:
		}

		// Calculate actual frame count for this chunk
		chunkFrames := frameSize
		if frameOffset+chunkFrames > numFrames {
			chunkFrames = numFrames - frameOffset
		}

		// Distribute channels across devices
		channelOffset := 0
		for devIdx, dev := range devices {
			devChannels := deviceChannels[devIdx]

			// Extract channels for this device
			chunkData, err := extractDeviceChannels(tensorData, t.DataType(), frameOffset, chunkFrames, channelOffset, devChannels, numChannels)
			if err != nil {
				return types.NewError("marshal", "audio", fmt.Sprintf("failed to extract channels: %v", err), err)
			}

			// Convert tensor to PCM
			pcmData, err := tensorToPCM(chunkData, format, devChannels, chunkFrames)
			if err != nil {
				return types.NewError("marshal", "audio", fmt.Sprintf("failed to convert to PCM: %v", err), err)
			}

			// Write to device
			if err := dev.writeFrame(pcmData); err != nil {
				return types.NewError("marshal", "audio", fmt.Sprintf("failed to write to device %d: %v", devIdx, err), err)
			}

			channelOffset += devChannels
		}

		// Update statistics
		atomic.AddInt64(&m.stats.frames, int64(chunkFrames))
		atomic.AddInt64(&m.stats.bytes, int64(chunkFrames*totalDeviceChannels*sampleSizeFromFormat(format)))
	}

	return nil
}
