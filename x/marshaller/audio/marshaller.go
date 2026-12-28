package audio

import (
	"fmt"
	"io"
	"sync"
	"sync/atomic"

	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/workers"
)

// stats tracks statistics for the marshaller using atomic counters.
type marshallerStats struct {
	frames int64 // Total frames written
	bytes  int64 // Total bytes written
}

// Marshaller encodes audio tensors to WAV files or audio devices.
type Marshaller struct {
	opts types.Options
	cfg  config

	// Statistics tracking
	stats marshallerStats

	// Buffer pools
	intPool *buffer.Pool[int] // Pool for PCM int buffers

	// Worker pool for parallel operations
	workerPool *workers.WorkerPool

	// Active devices for flush
	activeDevices []deviceInterface
	devicesMu     sync.RWMutex
}

// NewMarshaller constructs an audio marshaller instance.
func NewMarshaller(opts ...types.Option) *Marshaller {
	baseOpts, baseCfg := applyOptions(types.Options{}, defaultConfig(), opts)

	// Initialize worker pool
	wp := &workers.WorkerPool{}
	if err := wp.Init(); err != nil {
		// Fallback to default if init fails
		wp = &workers.WorkerPool{}
		_ = wp.Init()
	}

	return &Marshaller{
		opts:          baseOpts,
		cfg:           baseCfg,
		intPool:       &buffer.Pool[int]{},
		workerPool:    wp,
		activeDevices: make([]deviceInterface, 0),
	}
}

// Format returns the format identifier.
func (m *Marshaller) Format() string {
	return "audio"
}

// Marshal serializes audio tensors to WAV files or writes to audio devices.
//
// Note: The marshaller may consume/release tensors after processing when ReleaseAfterProcessing option is enabled.
// If you need to reuse a tensor after passing it to Marshal, create a copy using tensor.Clone() before calling Marshal.
// For efficiency when sending the same tensor to multiple marshallers, use SharedTensor (from tensor package)
// with reference counting to avoid cloning overhead.
func (m *Marshaller) Marshal(w io.Writer, value any, opts ...types.Option) error {
	if value == nil {
		return types.NewError("marshal", "audio", "nil value", nil)
	}

	localOpts, localCfg := applyOptions(m.opts, m.cfg, opts)
	_ = localOpts // reserved for future use

	switch v := value.(type) {
	case tensor.Tensor:
		return m.writeTensor(w, v, localCfg)
	case types.FrameStream:
		return m.writeFrameStream(w, v, localCfg)
	case *types.FrameStream:
		if v == nil {
			return types.NewError("marshal", "audio", "nil *FrameStream", nil)
		}
		return m.writeFrameStream(w, *v, localCfg)
	default:
		return types.NewError("marshal", "audio", fmt.Sprintf("unsupported value %T", value), nil)
	}
}

// SetSampleRate sets the target sample rate for marshalling.
func (m *Marshaller) SetSampleRate(rate int) {
	if rate > 0 {
		m.cfg.wav.sampleRate = rate
		m.cfg.device.sampleRate = rate
	}
}

// SampleRate returns the configured sample rate.
func (m *Marshaller) SampleRate() int {
	if m.cfg.wav.sampleRate > 0 {
		return m.cfg.wav.sampleRate
	}
	if m.cfg.device.sampleRate > 0 {
		return m.cfg.device.sampleRate
	}
	return 48000 // default
}

// Health returns statistics about the marshaller state.
// For device streams: frames, queue lengths, dropped buffers, byte counts.
// For WAV files: frames, bytes written.
func (m *Marshaller) Health() map[string]int64 {
	return map[string]int64{
		"frames": atomic.LoadInt64(&m.stats.frames),
		"bytes":  atomic.LoadInt64(&m.stats.bytes),
	}
}

// writeTensor writes a tensor to WAV file(s) and/or audio device(s).
func (m *Marshaller) writeTensor(w io.Writer, t tensor.Tensor, cfg config) error {
	if t.Empty() {
		return types.NewError("marshal", "audio", "empty tensor", nil)
	}

	shape := t.Shape()
	if len(shape) != 2 {
		return types.NewError("marshal", "audio", "tensor must be 2D [frames, channels] for audio", nil)
	}

	numFrames := shape[0]
	numChannels := shape[1]

	// Get sample rate and channels from config or tensor metadata
	sampleRate := cfg.wav.sampleRate
	if sampleRate == 0 {
		sampleRate = 48000 // default
	}

	// Check if we have devices configured
	if len(cfg.device.deviceIDs) > 0 {
		if len(cfg.wav.paths) > 0 {
			// Mixed outputs: WAV + devices
			return m.writeMixedOutputs(t, cfg)
		}
		// Device-only playback
		if len(cfg.device.deviceIDs) == 1 {
			return m.playbackSingleDevice(cfg.device.deviceIDs[0], t, cfg)
		}
		return m.playbackMultipleDevices(cfg.device.deviceIDs, t, cfg)
	}

	// Check if we have WAV paths configured
	if len(cfg.wav.paths) == 0 {
		return types.NewError("marshal", "audio", "no WAV paths or devices specified", nil)
	}

	// Single WAV file writing (Phase 3.1)
	// Note: Multi-output for WAV files not needed per requirements
	if len(cfg.wav.paths) == 1 {
		return m.writeSingleWAV(cfg.wav.paths[0], t, numFrames, numChannels, sampleRate, cfg)
	}

	// Multiple WAV files - not supported per requirements (only multi-source needed)
	return types.NewError("marshal", "audio", "multiple WAV file output not supported (only multi-source for WAV files)", nil)
}
