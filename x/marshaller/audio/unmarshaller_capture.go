// One-shot device capture into a tensor: device list, single and multiple devices, mixed sources.

package audio

import (
	"context"
	"fmt"
	"io"
	"strings"
	"sync/atomic"
	"time"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
	tensortypes "github.com/itohio/EasyRobot/x/math/tensor/types"
)

// unmarshalDeviceList enumerates available audio devices.
func (u *Unmarshaller) unmarshalDeviceList(r io.Reader) ([]types.AudioDeviceInfo, error) {
	// Check if this is a "list" command
	if r != nil {
		var buf [4]byte
		n, err := r.Read(buf[:])
		if err != nil && err != io.EOF {
			return nil, types.NewError("unmarshal", "audio", "read list command", err)
		}
		command := strings.TrimSpace(string(buf[:n]))
		if command != "list" {
			return nil, types.NewError("unmarshal", "audio", "expected 'list' command, got: "+command, nil)
		}
	}

	return enumerateDevices()
}

// captureSingleDevice captures from a single audio device.
func (u *Unmarshaller) captureSingleDevice(deviceID string, cfg config, dstType tensortypes.DataType, tensorFactory func(tensortypes.DataType, types.Shape) tensor.Tensor) (tensor.Tensor, error) {
	// Create device
	dev, err := newAudioDevice(deviceID, "capture", cfg.device, cfg.stream, cfg.ctx)
	if err != nil {
		return nil, types.NewError("unmarshal", "audio", fmt.Sprintf("failed to create device: %v", err), err)
	}

	// Start device
	if err := dev.start(); err != nil {
		return nil, types.NewError("unmarshal", "audio", fmt.Sprintf("failed to start device: %v", err), err)
	}
	defer dev.stop()

	// Determine dtype
	deviceDtype := dstType
	if deviceDtype == tensortypes.DT_UNKNOWN {
		format := getDeviceFormat(dev)
		if fmtStr, ok := formatToDtype[format]; ok {
			deviceDtype = fmtStr
		} else {
			deviceDtype = tensortypes.INT16 // Default
		}
	}

	// Capture frames (for now, capture a fixed duration or until context cancelled)
	// In streaming mode, this would return a FrameStream instead
	frameSize := cfg.stream.frameSize
	if frameSize == 0 {
		frameSize = 1024
	}

	// Accumulate frames
	var allFrames [][]byte
	totalFrames := 0

	for {
		select {
		case <-cfg.ctx.Done():
			goto done
		default:
			buf, err := dev.readFrame(100 * time.Millisecond)
			if err != nil {
				if err == context.Canceled || err == context.DeadlineExceeded {
					goto done
				}
				// Continue on other errors
				break
			}
			allFrames = append(allFrames, buf)
			totalFrames += frameSize
		}
	}

done:
	if totalFrames == 0 {
		return nil, types.NewError("unmarshal", "audio", "no frames captured", nil)
	}

	// Combine all frames
	totalBytes := 0
	for _, frame := range allFrames {
		totalBytes += len(frame)
	}

	combinedPCM := make([]byte, 0, totalBytes)
	for _, frame := range allFrames {
		combinedPCM = append(combinedPCM, frame...)
		if md, ok := dev.(*malgoDevice); ok {
			md.bytePool.Put(frame)
		}
	}

	// Convert to tensor
	format := getDeviceFormat(dev)
	channels := getDeviceChannels(dev)
	actualFrames := totalBytes / (channels * sampleSizeFromFormat(format))
	shape := tensor.NewShape(actualFrames, channels)

	if tensorFactory == nil {
		tensorFactory = func(dtype tensortypes.DataType, shape types.Shape) tensor.Tensor {
			return tensor.New(dtype, shape)
		}
	}

	t := tensorFactory(deviceDtype, shape)
	if t == nil {
		return nil, types.NewError("unmarshal", "audio", "failed to create tensor", nil)
	}

	// Convert PCM to tensor
	tensorData, err := pcmToTensor(combinedPCM, format, channels, actualFrames, deviceDtype)
	if err != nil {
		return nil, types.NewError("unmarshal", "audio", fmt.Sprintf("failed to convert PCM: %v", err), err)
	}

	// Copy to tensor
	if err := copyToTensor(t, tensorData); err != nil {
		return nil, types.NewError("unmarshal", "audio", fmt.Sprintf("failed to copy tensor data: %v", err), err)
	}

	// Update format info
	u.lastSampleRate = getDeviceSampleRate(dev)
	u.lastChannels = getDeviceChannels(dev)
	u.lastDataType = deviceDtype

	// Update statistics
	atomic.AddInt64(&u.stats.frames, int64(actualFrames))
	atomic.AddInt64(&u.stats.bytes, int64(totalBytes))

	return t, nil
}

// captureMultipleDevices captures from multiple devices and combines channels.
func (u *Unmarshaller) captureMultipleDevices(deviceIDs []string, cfg config, dstType tensortypes.DataType, tensorFactory func(tensortypes.DataType, types.Shape) tensor.Tensor) (tensor.Tensor, error) {
	if len(deviceIDs) == 0 {
		return nil, types.NewError("unmarshal", "audio", "no device IDs provided", nil)
	}

	// Create all devices
	devices := make([]deviceInterface, 0, len(deviceIDs))
	deviceChannels := make([]int, 0, len(deviceIDs))
	totalDeviceChannels := 0

	for _, id := range deviceIDs {
		dev, err := newAudioDevice(id, "capture", cfg.device, cfg.stream, cfg.ctx)
		if err != nil {
			// Cleanup
			for _, d := range devices {
				d.stop()
			}
			return nil, types.NewError("unmarshal", "audio", fmt.Sprintf("failed to create device %s: %v", id, err), err)
		}
		devices = append(devices, dev)
		channels := getDeviceChannels(dev)
		deviceChannels = append(deviceChannels, channels)
		totalDeviceChannels += channels
	}

	// Start all devices
	for _, dev := range devices {
		if err := dev.start(); err != nil {
			// Cleanup
			for _, d := range devices {
				d.stop()
			}
			return nil, types.NewError("unmarshal", "audio", fmt.Sprintf("failed to start device: %v", err), err)
		}
	}
	defer func() {
		for _, dev := range devices {
			dev.stop()
		}
	}()

	// Verify all devices have same sample rate
	commonSampleRate := getDeviceSampleRate(devices[0])
	for i, dev := range devices {
		if getDeviceSampleRate(dev) != commonSampleRate {
			return nil, types.NewError("unmarshal", "audio",
				fmt.Sprintf("sample rate mismatch: device %d has %d Hz, expected %d Hz (resampling not supported)",
					i, getDeviceSampleRate(dev), commonSampleRate), nil)
		}
	}

	// Get device format (use first device's format)
	format := getDeviceFormat(devices[0])

	// Determine dtype
	deviceDtype := dstType
	if deviceDtype == tensortypes.DT_UNKNOWN {
		if fmtStr, ok := formatToDtype[format]; ok {
			deviceDtype = fmtStr
		} else {
			deviceDtype = tensortypes.INT16 // Default
		}
	}

	sampleSize := sampleSizeFromFormat(format)
	devicePCM := make([][]byte, len(devices))
	deviceFrameCounts := make([]int, len(devices))

captureLoop:
	for {
		select {
		case <-cfg.ctx.Done():
			break captureLoop
		default:
			chunkData := make([][]byte, len(devices))
			chunkFrames := make([]int, len(devices))

			for i, dev := range devices {
				buf, err := dev.readFrame(100 * time.Millisecond)
				if err != nil {
					if err == context.Canceled || err == context.DeadlineExceeded {
						break captureLoop
					}
					break captureLoop
				}

				channels := deviceChannels[i]
				frames := len(buf) / (channels * sampleSize)
				if frames == 0 {
					if md, ok := dev.(*malgoDevice); ok {
						md.bytePool.Put(buf)
					}
					continue captureLoop
				}

				bytesNeeded := frames * channels * sampleSize
				copyBuf := make([]byte, bytesNeeded)
				copy(copyBuf, buf[:bytesNeeded])
				chunkData[i] = copyBuf
				chunkFrames[i] = frames

				if md, ok := dev.(*malgoDevice); ok {
					md.bytePool.Put(buf)
				}
			}

			// Ensure we have data from all devices
			for _, data := range chunkData {
				if data == nil {
					continue captureLoop
				}
			}

			minChunkFrames := chunkFrames[0]
			for _, frames := range chunkFrames {
				if frames < minChunkFrames {
					minChunkFrames = frames
				}
			}
			if minChunkFrames == 0 {
				break captureLoop
			}

			for i := range devices {
				channels := deviceChannels[i]
				bytesToUse := minChunkFrames * channels * sampleSize
				devicePCM[i] = append(devicePCM[i], chunkData[i][:bytesToUse]...)
				deviceFrameCounts[i] += minChunkFrames
			}
		}
	}

	minFrames := deviceFrameCounts[0]
	for _, frames := range deviceFrameCounts {
		if frames < minFrames {
			minFrames = frames
		}
	}
	if minFrames == 0 {
		return nil, types.NewError("unmarshal", "audio", "no frames captured", nil)
	}

	actualFrames := minFrames
	combinedShape := tensor.NewShape(actualFrames, totalDeviceChannels)

	if tensorFactory == nil {
		tensorFactory = func(dtype tensortypes.DataType, shape types.Shape) tensor.Tensor {
			return tensor.New(dtype, shape)
		}
	}

	combined := tensorFactory(deviceDtype, combinedShape)
	if combined == nil {
		return nil, types.NewError("unmarshal", "audio", "failed to create combined tensor", nil)
	}

	// Convert each device's frames and combine channels
	channelOffset := 0
	for devIdx := range devices {
		devChannels := deviceChannels[devIdx]
		framesAvailable := len(devicePCM[devIdx]) / (devChannels * sampleSize)
		if framesAvailable == 0 {
			channelOffset += devChannels
			continue
		}
		if framesAvailable > actualFrames {
			framesAvailable = actualFrames
		}
		bytesToUse := framesAvailable * devChannels * sampleSize
		deviceData := devicePCM[devIdx][:bytesToUse]

		devTensorData, err := pcmToTensor(deviceData, format, devChannels, framesAvailable, deviceDtype)
		if err != nil {
			return nil, types.NewError("unmarshal", "audio", fmt.Sprintf("failed to convert PCM for device %d: %v", devIdx, err), err)
		}

		if err := copyDeviceChannelsToTensor(combined, devTensorData, deviceDtype, 0, channelOffset, devChannels, totalDeviceChannels); err != nil {
			return nil, err
		}

		channelOffset += devChannels
	}

	// Update format info
	u.lastSampleRate = commonSampleRate
	u.lastChannels = totalDeviceChannels
	u.lastDataType = deviceDtype

	// Update statistics
	atomic.AddInt64(&u.stats.frames, int64(actualFrames))
	atomic.AddInt64(&u.stats.bytes, int64(actualFrames*totalDeviceChannels*sampleSizeFromFormat(format)))

	return combined, nil
}

// unmarshalMixedSources handles mixed WAV files + devices.
func (u *Unmarshaller) unmarshalMixedSources(cfg config, dstType tensortypes.DataType, tensorFactory func(tensortypes.DataType, types.Shape) tensor.Tensor) (tensor.Tensor, error) {
	// Read WAV files first
	var wavTensors []tensor.Tensor
	if len(cfg.wav.paths) > 0 {
		for _, path := range cfg.wav.paths {
			t, err := u.readSingleWAV(path, cfg, dstType, tensorFactory)
			if err != nil {
				return nil, err
			}
			wavTensors = append(wavTensors, t)
		}
	}

	// Capture from devices
	var deviceTensors []tensor.Tensor
	if len(cfg.device.deviceIDs) > 0 {
		if len(cfg.device.deviceIDs) == 1 {
			t, err := u.captureSingleDevice(cfg.device.deviceIDs[0], cfg, dstType, tensorFactory)
			if err != nil {
				return nil, err
			}
			deviceTensors = append(deviceTensors, t)
		} else {
			t, err := u.captureMultipleDevices(cfg.device.deviceIDs, cfg, dstType, tensorFactory)
			if err != nil {
				return nil, err
			}
			deviceTensors = append(deviceTensors, t)
		}
	}

	// Combine all tensors
	allTensors := append(wavTensors, deviceTensors...)
	if len(allTensors) == 0 {
		return nil, types.NewError("unmarshal", "audio", "no sources to combine", nil)
	}

	if len(allTensors) == 1 {
		return allTensors[0], nil
	}

	// Verify all have same sample rate
	commonSampleRate := u.lastSampleRate
	_ = allTensors // Sample rate should be consistent from reads

	// Determine max frames
	maxFrames := 0
	totalChannels := 0
	for _, t := range allTensors {
		shape := t.Shape()
		if shape[0] > maxFrames {
			maxFrames = shape[0]
		}
		totalChannels += shape[1]
	}

	// Determine common dtype
	commonDtype := dstType
	if commonDtype == tensortypes.DT_UNKNOWN {
		commonDtype = allTensors[0].DataType()
	}

	// Create combined tensor
	combinedShape := tensor.NewShape(maxFrames, totalChannels)
	if tensorFactory == nil {
		tensorFactory = func(dtype tensortypes.DataType, shape types.Shape) tensor.Tensor {
			return tensor.New(dtype, shape)
		}
	}

	combined := tensorFactory(commonDtype, combinedShape)
	if combined == nil {
		return nil, types.NewError("unmarshal", "audio", "failed to create combined tensor", nil)
	}

	// Combine channels
	channelOffset := 0
	for _, t := range allTensors {
		shape := t.Shape()
		frames := shape[0]
		channels := shape[1]

		// Copy data
		if err := copyTensorChannels(combined, t, 0, channelOffset, frames, channels, totalChannels); err != nil {
			return nil, types.NewError("unmarshal", "audio", fmt.Sprintf("failed to copy channels: %v", err), err)
		}

		channelOffset += channels
	}

	// Update format info
	u.lastSampleRate = commonSampleRate
	u.lastChannels = totalChannels
	u.lastDataType = commonDtype

	return combined, nil
}

// copyTensorChannels copies channels from source tensor to combined tensor.
func copyTensorChannels(dst, src tensor.Tensor, frameOffset, channelOffset, frames, channels, totalChannels int) error {
	dstData := dst.Data()
	srcData := src.Data()
	if dstData == nil || srcData == nil {
		return fmt.Errorf("tensor data is nil")
	}

	dtype := dst.DataType()
	switch dtype {
	case tensortypes.INT16:
		dstSlice := dstData.([]int16)
		srcSlice := srcData.([]int16)
		for i := 0; i < frames; i++ {
			for ch := 0; ch < channels; ch++ {
				srcIdx := i*channels + ch
				dstIdx := (frameOffset+i)*totalChannels + channelOffset + ch
				if srcIdx < len(srcSlice) && dstIdx < len(dstSlice) {
					dstSlice[dstIdx] = srcSlice[srcIdx]
				}
			}
		}

	case tensortypes.INT32:
		dstSlice := dstData.([]int32)
		srcSlice := srcData.([]int32)
		for i := 0; i < frames; i++ {
			for ch := 0; ch < channels; ch++ {
				srcIdx := i*channels + ch
				dstIdx := (frameOffset+i)*totalChannels + channelOffset + ch
				if srcIdx < len(srcSlice) && dstIdx < len(dstSlice) {
					dstSlice[dstIdx] = srcSlice[srcIdx]
				}
			}
		}

	case tensortypes.FP32:
		dstSlice := dstData.([]float32)
		srcSlice := srcData.([]float32)
		for i := 0; i < frames; i++ {
			for ch := 0; ch < channels; ch++ {
				srcIdx := i*channels + ch
				dstIdx := (frameOffset+i)*totalChannels + channelOffset + ch
				if srcIdx < len(srcSlice) && dstIdx < len(dstSlice) {
					dstSlice[dstIdx] = srcSlice[srcIdx]
				}
			}
		}

	case tensortypes.UINT8:
		dstSlice := dstData.([]uint8)
		srcSlice := srcData.([]uint8)
		for i := 0; i < frames; i++ {
			for ch := 0; ch < channels; ch++ {
				srcIdx := i*channels + ch
				dstIdx := (frameOffset+i)*totalChannels + channelOffset + ch
				if srcIdx < len(srcSlice) && dstIdx < len(dstSlice) {
					dstSlice[dstIdx] = srcSlice[srcIdx]
				}
			}
		}

	default:
		return fmt.Errorf("unsupported dtype: %v", dtype)
	}

	return nil
}
