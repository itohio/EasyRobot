package audio

import (
	"fmt"
	"io"
	"sync"
	"sync/atomic"

	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
	tensortypes "github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/workers"
)

// stats tracks statistics for the unmarshaller using atomic counters.
type stats struct {
	frames int64 // Total frames processed
	bytes  int64 // Total bytes read
}

// Unmarshaller decodes audio from WAV files or audio devices into tensors.
type Unmarshaller struct {
	opts types.Options
	cfg  config

	// Format information from last unmarshal operation
	lastSampleRate int
	lastChannels   int
	lastDataType   tensortypes.DataType

	// Statistics tracking
	stats stats

	// Buffer pools
	intPool *buffer.Pool[int] // Pool for PCM int buffers
	
	// Worker pool for parallel operations
	workerPool *workers.WorkerPool
	
	// Active devices for flush
	activeDevices []deviceInterface
	devicesMu     sync.RWMutex
}

// NewUnmarshaller constructs an audio unmarshaller instance.
func NewUnmarshaller(opts ...types.Option) *Unmarshaller {
	baseOpts, baseCfg := applyOptions(types.Options{}, defaultConfig(), opts)
	
	// Initialize worker pool
	wp := &workers.WorkerPool{}
	if err := wp.Init(); err != nil {
		// Fallback to default if init fails
		wp = &workers.WorkerPool{}
		_ = wp.Init()
	}
	
	return &Unmarshaller{
		opts:          baseOpts,
		cfg:           baseCfg,
		lastDataType:  tensortypes.DT_UNKNOWN,
		intPool:       &buffer.Pool[int]{},
		workerPool:    wp,
		activeDevices: make([]deviceInterface, 0),
	}
}

// Format identifies the unmarshaller.
func (u *Unmarshaller) Format() string {
	return "audio"
}

// Unmarshal decodes audio from WAV files or devices into the provided destination.
func (u *Unmarshaller) Unmarshal(r io.Reader, dst any, opts ...types.Option) error {
	if dst == nil {
		return types.NewError("unmarshal", "audio", "nil destination", nil)
	}

	localOpts, localCfg := applyOptions(u.opts, u.cfg, opts)

	switch out := dst.(type) {
	case *tensor.Tensor:
		tensor, err := u.unmarshalTensor(r, localCfg, tensortypes.DataType(localOpts.DestinationType), localOpts.TensorFactory)
		if err != nil {
			return err
		}
		*out = tensor
		return nil
	case *types.FrameStream:
		stream, err := u.unmarshalStream(r, localCfg)
		if err != nil {
			return err
		}
		*out = stream
		return nil
	case *[]types.AudioDeviceInfo:
		devices, err := u.unmarshalDeviceList(r)
		if err != nil {
			return err
		}
		*out = devices
		return nil
	default:
		return types.NewError("unmarshal", "audio", fmt.Sprintf("unsupported destination %T", dst), nil)
	}
}

// SampleRate returns the sample rate of the last unmarshalled source.
func (u *Unmarshaller) SampleRate() int {
	return u.lastSampleRate
}

// Channels returns the number of channels of the last unmarshalled source.
func (u *Unmarshaller) Channels() int {
	return u.lastChannels
}

// DataType returns the data type of the last unmarshalled tensor.
// Returns DT_UNKNOWN if no tensor has been unmarshalled yet.
func (u *Unmarshaller) DataType() tensor.DataType {
	return tensor.DataType(u.lastDataType)
}

// Health returns statistics about the unmarshaller state.
// For device streams: frames, queue lengths, dropped buffers, byte counts.
// For WAV files: frames, bytes read.
func (u *Unmarshaller) Health() map[string]int64 {
	return map[string]int64{
		"frames": atomic.LoadInt64(&u.stats.frames),
		"bytes":  atomic.LoadInt64(&u.stats.bytes),
	}
}

// Flush instructs all malgo handlers to skip buffer writes, clears all ring buffers,
// and enables parallel processing. This ensures all devices process buffers simultaneously.
func (u *Unmarshaller) Flush() error {
	u.devicesMu.RLock()
	devices := make([]deviceInterface, len(u.activeDevices))
	copy(devices, u.activeDevices)
	u.devicesMu.RUnlock()
	
	if len(devices) == 0 {
		return nil
	}
	
	// Flush all devices in parallel using worker pool
	return flushDevices(devices, u.workerPool)
}

// unmarshalTensor creates a tensor from WAV file(s) or device(s).
func (u *Unmarshaller) unmarshalTensor(r io.Reader, cfg config, dstType tensortypes.DataType, tensorFactory func(tensortypes.DataType, types.Shape) tensor.Tensor) (tensor.Tensor, error) {
	// Check if we have devices configured
	if len(cfg.device.deviceIDs) > 0 {
		if len(cfg.wav.paths) > 0 {
			// Mixed sources: WAV + devices
			return u.unmarshalMixedSources(cfg, dstType, tensorFactory)
		}
		// Device-only capture
		if len(cfg.device.deviceIDs) == 1 {
			return u.captureSingleDevice(cfg.device.deviceIDs[0], cfg, dstType, tensorFactory)
		}
		return u.captureMultipleDevices(cfg.device.deviceIDs, cfg, dstType, tensorFactory)
	}

	// Check if we have WAV paths configured
	if len(cfg.wav.paths) == 0 {
		return nil, types.NewError("unmarshal", "audio", "no WAV paths or devices specified", nil)
	}

	// Single WAV file reading (Phase 2.1)
	if len(cfg.wav.paths) == 1 {
		return u.readSingleWAV(cfg.wav.paths[0], cfg, dstType, tensorFactory)
	}

	// Multiple WAV files (Phase 2.2)
	return u.readMultipleWAV(cfg.wav.paths, cfg, dstType, tensorFactory)
}
