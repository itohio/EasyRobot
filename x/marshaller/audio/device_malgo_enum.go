//go:build !wasm
// +build !wasm

// The malgo context and device lookup: initialisation, enumeration, device ids and search.

package audio

import (
	"crypto/sha1"
	"encoding/base64"
	"fmt"
	"log/slog"

	"github.com/gen2brain/malgo"
	"github.com/itohio/EasyRobot/x/marshaller/types"
)

// malgoContext wraps malgo context for device operations.
type malgoContext struct {
	ctx *malgo.AllocatedContext
}

var globalMalgoCtx *malgoContext

func initMalgoContext() (*malgoContext, error) {
	if globalMalgoCtx != nil {
		return globalMalgoCtx, nil
	}

	ctx, err := malgo.InitContext(nil, malgo.ContextConfig{}, func(message string) {
		slog.Debug("malgo", "message", message)
	})
	if err != nil {
		return nil, fmt.Errorf("failed to initialize malgo context: %w", err)
	}

	globalMalgoCtx = &malgoContext{ctx: ctx}
	return globalMalgoCtx, nil
}

// enumerateDevices lists all available audio devices.
func enumerateDevices() ([]types.AudioDeviceInfo, error) {
	mctx, err := initMalgoContext()
	if err != nil {
		return nil, err
	}

	var devices []types.AudioDeviceInfo

	// Enumerate capture devices
	captureInfos, err := mctx.ctx.Devices(malgo.Capture)
	if err == nil {
		for _, info := range captureInfos {
			full, err := mctx.ctx.DeviceInfo(malgo.Capture, info.ID, malgo.Shared)
			if err != nil {
				continue
			}

			id := deviceIDFromMalgoID(info.ID)
			formats := make([]string, 0, len(full.Formats))

			// Extract formats and compute min/max from Formats array
			var minChannels, maxChannels uint32
			var minSampleRate, maxSampleRate uint32

			for i, df := range full.Formats {
				if fmtStr, ok := malgoFormats[df.Format]; ok {
					formats = append(formats, fmtStr)
				}

				if i == 0 {
					minChannels = df.Channels
					maxChannels = df.Channels
					minSampleRate = df.SampleRate
					maxSampleRate = df.SampleRate
				} else {
					if df.Channels < minChannels {
						minChannels = df.Channels
					}
					if df.Channels > maxChannels {
						maxChannels = df.Channels
					}
					if df.SampleRate < minSampleRate {
						minSampleRate = df.SampleRate
					}
					if df.SampleRate > maxSampleRate {
						maxSampleRate = df.SampleRate
					}
				}
			}

			devices = append(devices, types.AudioDeviceInfo{
				ID:            id,
				Name:          info.Name(),
				IsDefault:     full.IsDefault != 0,
				MinChannels:   int(minChannels),
				MaxChannels:   int(maxChannels),
				MinSampleRate: int(minSampleRate),
				MaxSampleRate: int(maxSampleRate),
				Formats:       formats,
				DeviceType:    "capture",
			})
		}
	}

	// Enumerate playback devices
	playbackInfos, err := mctx.ctx.Devices(malgo.Playback)
	if err == nil {
		for _, info := range playbackInfos {
			full, err := mctx.ctx.DeviceInfo(malgo.Playback, info.ID, malgo.Shared)
			if err != nil {
				continue
			}

			id := deviceIDFromMalgoID(info.ID)
			formats := make([]string, 0, len(full.Formats))

			// Extract formats and compute min/max from Formats array
			var minChannels, maxChannels uint32
			var minSampleRate, maxSampleRate uint32

			for i, df := range full.Formats {
				if fmtStr, ok := malgoFormats[df.Format]; ok {
					formats = append(formats, fmtStr)
				}

				if i == 0 {
					minChannels = df.Channels
					maxChannels = df.Channels
					minSampleRate = df.SampleRate
					maxSampleRate = df.SampleRate
				} else {
					if df.Channels < minChannels {
						minChannels = df.Channels
					}
					if df.Channels > maxChannels {
						maxChannels = df.Channels
					}
					if df.SampleRate < minSampleRate {
						minSampleRate = df.SampleRate
					}
					if df.SampleRate > maxSampleRate {
						maxSampleRate = df.SampleRate
					}
				}
			}

			devices = append(devices, types.AudioDeviceInfo{
				ID:            id,
				Name:          info.Name(),
				IsDefault:     full.IsDefault != 0,
				MinChannels:   int(minChannels),
				MaxChannels:   int(maxChannels),
				MinSampleRate: int(minSampleRate),
				MaxSampleRate: int(maxSampleRate),
				Formats:       formats,
				DeviceType:    "playback",
			})
		}
	}

	return devices, nil
}

// deviceIDFromMalgoID converts malgo device ID to string ID.
func deviceIDFromMalgoID(id malgo.DeviceID) string {
	idStr := id.String()
	hash := sha1.Sum([]byte(idStr))
	return base64.RawURLEncoding.EncodeToString(hash[:])
}

// findDeviceByID finds a malgo device by string ID.
func findDeviceByID(deviceID string, devType malgo.DeviceType) (*malgo.DeviceInfo, error) {
	mctx, err := initMalgoContext()
	if err != nil {
		return nil, err
	}

	infos, err := mctx.ctx.Devices(devType)
	if err != nil {
		return nil, fmt.Errorf("failed to enumerate devices: %w", err)
	}

	for _, info := range infos {
		id := deviceIDFromMalgoID(info.ID)
		if id == deviceID {
			return &info, nil
		}
	}

	return nil, fmt.Errorf("device not found: %s", deviceID)
}
