// Live device input as a frame stream: single and multi-device stream creation.

package audio

import (
	"context"
	"fmt"
	"io"
	"sync"
	"time"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
	tensortypes "github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/workers"
)

// unmarshalStream creates a FrameStream from audio device(s).
func (u *Unmarshaller) unmarshalStream(r io.Reader, cfg config) (types.FrameStream, error) {
	if len(cfg.device.deviceIDs) == 0 {
		return types.FrameStream{}, types.NewError("unmarshal", "audio", "no devices specified for streaming", nil)
	}

	// For now, single device streaming
	// Multi-device streaming would require more complex synchronization
	if len(cfg.device.deviceIDs) == 1 {
		return u.createDeviceStream(cfg.device.deviceIDs[0], cfg)
	}

	// Multi-device streaming - combine into single stream
	return u.createMultiDeviceStream(cfg.device.deviceIDs, cfg)
}

func stopDevicesOnce(devices []deviceInterface) func() {
	var once sync.Once
	return func() {
		once.Do(func() {
			for _, dev := range devices {
				if dev != nil {
					dev.stop()
				}
			}
		})
	}
}

// createDeviceStream creates a FrameStream from a single device.
func (u *Unmarshaller) createDeviceStream(deviceID string, cfg config) (types.FrameStream, error) {
	dev, err := newAudioDevice(deviceID, "capture", cfg.device, cfg.stream, cfg.ctx)
	if err != nil {
		return types.FrameStream{}, types.NewError("unmarshal", "audio", fmt.Sprintf("failed to create device: %v", err), err)
	}

	// Register device for flush
	u.devicesMu.Lock()
	u.activeDevices = append(u.activeDevices, dev)
	u.devicesMu.Unlock()

	if err := dev.start(); err != nil {
		u.devicesMu.Lock()
		// Remove from active devices
		for i, active := range u.activeDevices {
			if active == dev {
				u.activeDevices = append(u.activeDevices[:i], u.activeDevices[i+1:]...)
				break
			}
		}
		u.devicesMu.Unlock()
		return types.FrameStream{}, types.NewError("unmarshal", "audio", fmt.Sprintf("failed to start device: %v", err), err)
	}

	// Create frame stream channel
	ch := make(chan types.Frame, 32)
	stopFunc := stopDevicesOnce([]deviceInterface{dev})
	stream := types.NewFrameStream(ch, stopFunc)

	// Start goroutine to capture frames
	go func() {
		defer close(ch)
		defer func() {
			stopFunc()
			// Unregister device
			u.devicesMu.Lock()
			for i, active := range u.activeDevices {
				if active == dev {
					u.activeDevices = append(u.activeDevices[:i], u.activeDevices[i+1:]...)
					break
				}
			}
			u.devicesMu.Unlock()
		}()

		frameSize := cfg.stream.frameSize
		if frameSize == 0 {
			frameSize = 1024
		}

		format := getDeviceFormat(dev)
		channels := getDeviceChannels(dev)
		dtype := tensortypes.INT16
		if fmtStr, ok := formatToDtype[format]; ok {
			dtype = fmtStr
		}

		for {
			select {
			case <-cfg.ctx.Done():
				return
			default:
				buf, err := dev.readFrame(100 * time.Millisecond)
				if err != nil {
					if err == context.Canceled || err == context.DeadlineExceeded {
						return
					}
					continue
				}

				// Convert PCM to tensor
				actualFrames := len(buf) / (channels * sampleSizeFromFormat(format))
				shape := tensor.NewShape(actualFrames, channels)
				t := tensor.New(dtype, shape)
				if t.Empty() {
					continue
				}

				tensorData, err := pcmToTensor(buf, format, channels, actualFrames, dtype)
				if err != nil {
					continue
				}

				if err := copyToTensor(t, tensorData); err != nil {
					continue
				}

				// Send frame
				select {
				case ch <- types.Frame{Tensors: []tensor.Tensor{t}}:
				case <-cfg.ctx.Done():
					return
				}

				// Release buffer
				if md, ok := dev.(*malgoDevice); ok {
					md.bytePool.Put(buf)
				}
			}
		}
	}()

	return stream, nil
}

// createMultiDeviceStream creates a FrameStream from multiple devices.
func (u *Unmarshaller) createMultiDeviceStream(deviceIDs []string, cfg config) (types.FrameStream, error) {
	// Create all devices
	devices := make([]deviceInterface, 0, len(deviceIDs))
	for _, id := range deviceIDs {
		dev, err := newAudioDevice(id, "capture", cfg.device, cfg.stream, cfg.ctx)
		if err != nil {
			for _, d := range devices {
				d.stop()
			}
			return types.FrameStream{}, types.NewError("unmarshal", "audio", fmt.Sprintf("failed to create device: %v", err), err)
		}
		devices = append(devices, dev)
	}

	// Register devices for flush
	u.devicesMu.Lock()
	u.activeDevices = append(u.activeDevices, devices...)
	u.devicesMu.Unlock()

	// Start all devices in parallel using worker pool for synchronized start
	if err := startCaptureDevices(devices, u.workerPool); err != nil {
		u.devicesMu.Lock()
		// Remove from active devices
		for _, dev := range devices {
			for i, active := range u.activeDevices {
				if active == dev {
					u.activeDevices = append(u.activeDevices[:i], u.activeDevices[i+1:]...)
					break
				}
			}
		}
		u.devicesMu.Unlock()
		for _, d := range devices {
			d.stop()
		}
		return types.FrameStream{}, types.NewError("unmarshal", "audio", fmt.Sprintf("failed to start devices: %v", err), err)
	}

	// Create frame stream channel
	ch := make(chan types.Frame, 32)
	stopFunc := stopDevicesOnce(devices)
	stream := types.NewFrameStream(ch, stopFunc)

	// Start goroutine to capture frames from all devices using worker pool for parallel reading
	go func() {
		defer close(ch)
		defer func() {
			stopFunc()
			// Unregister devices
			u.devicesMu.Lock()
			for _, dev := range devices {
				for i, active := range u.activeDevices {
					if active == dev {
						u.activeDevices = append(u.activeDevices[:i], u.activeDevices[i+1:]...)
						break
					}
				}
			}
			u.devicesMu.Unlock()
		}()

		frameSize := cfg.stream.frameSize
		if frameSize == 0 {
			frameSize = 1024
		}

		format := getDeviceFormat(devices[0])
		totalChannels := 0
		for _, dev := range devices {
			totalChannels += getDeviceChannels(dev)
		}

		dtype := tensortypes.INT16
		if fmtStr, ok := formatToDtype[format]; ok {
			dtype = fmtStr
		}

		for {
			select {
			case <-cfg.ctx.Done():
				return
			default:
				// Read from all devices in parallel using worker pool
				frames := make([][]byte, len(devices))
				readErrs := make([]error, len(devices))
				
				// Create callbacks for parallel reading
				callbacks := make([]workers.SimpleCallback, len(devices))
				for i, dev := range devices {
					i, dev := i, dev // Capture for closure
					callbacks[i] = func(ctx context.Context) error {
						buf, err := dev.readFrame(100 * time.Millisecond)
						if err != nil {
							readErrs[i] = err
							return err
						}
						frames[i] = buf
						return nil
					}
				}
				
				// Execute parallel reads
				readCtx, readCancel := context.WithTimeout(cfg.ctx, 200*time.Millisecond)
				readErr := u.workerPool.Do(readCtx, callbacks...)
				readCancel()
				
				if readErr != nil || len(frames) == 0 || frames[0] == nil {
					// Release any frames we did read
					for i, frame := range frames {
						if frame != nil {
							if md, ok := devices[i].(*malgoDevice); ok {
								md.bytePool.Put(frame)
							}
						}
					}
					if cfg.ctx.Err() != nil {
						return
					}
					continue
				}

				// Combine channels from all devices
				channels0 := getDeviceChannels(devices[0])
				actualFrames := len(frames[0]) / (channels0 * sampleSizeFromFormat(format))
				if actualFrames == 0 {
					// Release frames
					for i, frame := range frames {
						if frame != nil {
							if md, ok := devices[i].(*malgoDevice); ok {
								md.bytePool.Put(frame)
							}
						}
					}
					continue
				}

				// Allocate tensor (callee allocates)
				shape := tensor.NewShape(actualFrames, totalChannels)
				t := tensor.New(dtype, shape)
				if t.Empty() {
					// Release frames
					for i, frame := range frames {
						if frame != nil {
							if md, ok := devices[i].(*malgoDevice); ok {
								md.bytePool.Put(frame)
							}
						}
					}
					continue
				}

				// Copy data from all devices in parallel using worker pool
				channelOffset := 0
				copyCallbacks := make([]workers.SimpleCallback, len(devices))
				for devIdx, dev := range devices {
					devIdx, dev, channelOffset := devIdx, dev, channelOffset // Capture for closure
					channels := getDeviceChannels(dev)
					framePCM := frames[devIdx]
					
					copyCallbacks[devIdx] = func(ctx context.Context) error {
						tensorData, err := pcmToTensor(framePCM, format, channels, actualFrames, dtype)
						if err != nil {
							return err
						}

						// Copy to combined tensor
						if err := copyDeviceChannelsToTensor(t, tensorData, dtype, 0, channelOffset, channels, totalChannels); err != nil {
							return err
						}

						// Release frame
						if md, ok := dev.(*malgoDevice); ok {
							md.bytePool.Put(framePCM)
						}
						
						return nil
					}
					
					channelOffset += channels
				}
				
				// Execute parallel copies
				copyCtx, copyCancel := context.WithTimeout(cfg.ctx, 100*time.Millisecond)
				if err := u.workerPool.Do(copyCtx, copyCallbacks...); err != nil {
					copyCancel()
					// Release tensor on error
					var tensorInterface tensor.Tensor = t
					if releaser, ok := tensorInterface.(types.Releaser); ok {
						releaser.Release()
					}
					continue
				}
				copyCancel()

				// Send frame (caller is responsible for releasing tensor)
				select {
				case ch <- types.Frame{Tensors: []tensor.Tensor{t}}:
				case <-cfg.ctx.Done():
					// Release tensor on context cancel
					var tensorInterface tensor.Tensor = t
					if releaser, ok := tensorInterface.(types.Releaser); ok {
						releaser.Release()
					}
					return
				}
			}
		}
	}()

	return stream, nil
}
