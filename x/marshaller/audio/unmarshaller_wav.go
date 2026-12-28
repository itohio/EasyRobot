// WAV file input: reading one file, combining several into one tensor, and PCM to tensor conversion.

package audio

import (
	"fmt"
	"io"
	"os"
	"sync/atomic"

	"github.com/go-audio/audio"
	"github.com/go-audio/wav"
	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
	tensortypes "github.com/itohio/EasyRobot/x/math/tensor/types"
)

// readSingleWAV reads a single WAV file and creates a tensor.
func (u *Unmarshaller) readSingleWAV(path string, cfg config, dstType tensortypes.DataType, tensorFactory func(tensortypes.DataType, types.Shape) tensor.Tensor) (tensor.Tensor, error) {
	// Open WAV file
	file, err := os.Open(path)
	if err != nil {
		return nil, types.NewError("unmarshal", "audio", fmt.Sprintf("failed to open WAV file: %s", path), err)
	}
	defer file.Close()

	// Create WAV decoder
	decoder := wav.NewDecoder(file)
	if decoder == nil {
		return nil, types.NewError("unmarshal", "audio", "failed to create WAV decoder", nil)
	}

	format, err := readWAVFormat(decoder)
	if err != nil {
		return nil, err
	}

	sampleRate := int(format.SampleRate)
	numChannels := int(format.NumChannels)

	// Store format info
	u.lastSampleRate = sampleRate
	u.lastChannels = numChannels

	bitDepth := wavBitDepth(decoder)

	// Detect if float format (WAV format 3 = IEEE float)
	isFloat := decoder.WavAudioFormat == 3

	tensorDtype := u.wavTensorDtype(dstType, bitDepth, isFloat)

	if err := checkWAVConfig(cfg, sampleRate, numChannels); err != nil {
		return nil, err
	}

	pcm, err := u.readWAVPCM(decoder, format)
	if err != nil {
		return nil, err
	}

	numFrames := len(pcm) / numChannels
	if numFrames == 0 {
		return nil, types.NewError("unmarshal", "audio", "WAV file contains no audio data", nil)
	}

	t, err := u.newWAVTensor(pcm, numFrames, numChannels, tensorDtype, bitDepth, isFloat, tensorFactory)
	if err != nil {
		return nil, err
	}

	// Update statistics
	atomic.AddInt64(&u.stats.frames, int64(numFrames))
	atomic.AddInt64(&u.stats.bytes, int64(len(pcm)*4)) // Approximate: int is 4 bytes

	return t, nil
}

// newWAVTensor creates the [frames, channels] tensor through the factory (or
// the default one) and fills it from the PCM samples.
func (u *Unmarshaller) newWAVTensor(pcm []int, numFrames, numChannels int, tensorDtype tensortypes.DataType, bitDepth int, isFloat bool, tensorFactory func(tensortypes.DataType, types.Shape) tensor.Tensor) (tensor.Tensor, error) {
	// Create tensor with shape [frames, channels]
	shape := tensor.NewShape(numFrames, numChannels)

	// Use provided tensor factory or default
	if tensorFactory == nil {
		tensorFactory = func(dtype tensortypes.DataType, shape types.Shape) tensor.Tensor {
			return tensor.New(dtype, shape)
		}
	}

	// Create tensor
	t := tensorFactory(tensorDtype, shape)
	if t == nil {
		return nil, types.NewError("unmarshal", "audio", "failed to create tensor", nil)
	}

	// Convert PCM data to tensor data based on dtype
	if err := u.fillTensorFromPCM(t, pcm, numFrames, numChannels, tensorDtype, bitDepth, isFloat); err != nil {
		return nil, err
	}

	return t, nil
}

// wavTensorDtype is the destination type when one is given; otherwise the
// type of the file, which is remembered as the last data type.
func (u *Unmarshaller) wavTensorDtype(dstType tensortypes.DataType, bitDepth int, isFloat bool) tensortypes.DataType {
	// Map WAV format to tensor dtype
	if dstType != tensortypes.DT_UNKNOWN {
		return dstType
	}
	tensorDtype := wavFormatToDtype(bitDepth, isFloat)
	u.lastDataType = tensorDtype
	return tensorDtype
}

// readWAVFormat reads the WAV header and returns the stream format.
func readWAVFormat(decoder *wav.Decoder) (*audio.Format, error) {
	decoder.ReadInfo()
	if decoder.Err() != nil {
		return nil, types.NewError("unmarshal", "audio", "failed to read WAV format info", decoder.Err())
	}

	format := decoder.Format()
	if format == nil {
		return nil, types.NewError("unmarshal", "audio", "WAV file has no format info", nil)
	}
	return format, nil
}

// wavBitDepth is the decoder's bit depth, 16 when the file does not say.
func wavBitDepth(decoder *wav.Decoder) int {
	// Detect bit depth from WAV decoder
	bitDepth := int(decoder.BitDepth)
	if bitDepth == 0 {
		// Fallback: try SampleBitDepth() method
		bitDepth = int(decoder.SampleBitDepth())
	}
	if bitDepth == 0 {
		// Default to 16-bit PCM if not detected
		bitDepth = 16
	}
	return bitDepth
}

// checkWAVConfig rejects a file whose sample rate or channel count differs
// from the configured one.
func checkWAVConfig(cfg config, sampleRate, numChannels int) error {
	// Validate sample rate if specified
	if cfg.wav.sampleRate > 0 && cfg.wav.sampleRate != sampleRate {
		return types.NewError("unmarshal", "audio",
			fmt.Sprintf("sample rate mismatch: file has %d Hz, expected %d Hz (resampling not supported)",
				sampleRate, cfg.wav.sampleRate), nil)
	}

	// Validate channels if specified
	if cfg.wav.channels > 0 && cfg.wav.channels != numChannels {
		return types.NewError("unmarshal", "audio",
			fmt.Sprintf("channel count mismatch: file has %d channels, expected %d",
				numChannels, cfg.wav.channels), nil)
	}
	return nil
}

// readWAVPCM reads every frame of the file through pooled buffers.
func (u *Unmarshaller) readWAVPCM(decoder *wav.Decoder, format *audio.Format) ([]int, error) {
	// Read all PCM data
	// Use IntBuffer for PCM data (works for all integer formats)
	intBuf := &audio.IntBuffer{
		Format: format,
		Data:   make([]int, 0),
	}

	// Read all frames using pooled buffers
	chunkSize := 1024 * int(format.NumChannels)
	for {
		// Get pooled buffer
		bufData := u.intPool.Get(chunkSize)
		buf := &audio.IntBuffer{
			Format: format,
			Data:   bufData,
		}
		n, err := decoder.PCMBuffer(buf)
		if err != nil && err != io.EOF {
			u.intPool.Put(bufData)
			return nil, types.NewError("unmarshal", "audio", "failed to read PCM data", err)
		}
		if n == 0 {
			u.intPool.Put(bufData)
			break
		}
		// Append read data
		intBuf.Data = append(intBuf.Data, buf.Data[:n]...)
		// Return buffer to pool
		u.intPool.Put(bufData)
		if err == io.EOF {
			break
		}
	}
	return intBuf.Data, nil
}

// wavFormatToDtype maps WAV file format to tensor data type.
func wavFormatToDtype(bitDepth int, isFloat bool) tensortypes.DataType {
	if isFloat {
		return tensortypes.FP32
	}
	switch bitDepth {
	case 8:
		return tensortypes.UINT8
	case 16:
		return tensortypes.INT16
	case 24, 32:
		return tensortypes.INT32
	default:
		// Default to INT16 for unknown formats
		return tensortypes.INT16
	}
}

// fillTensorFromPCM fills a tensor with PCM data, converting based on target dtype.
func (u *Unmarshaller) fillTensorFromPCM(t tensor.Tensor, pcmData []int, numFrames, numChannels int, dtype tensortypes.DataType, bitDepth int, isFloat bool) error {
	data := t.Data()
	if data == nil {
		return types.NewError("unmarshal", "audio", "tensor data is nil", nil)
	}

	switch dtype {
	case tensortypes.INT16:
		dataSlice, ok := data.([]int16)
		if !ok {
			return types.NewError("unmarshal", "audio", "tensor data is not []int16", nil)
		}
		for i, val := range pcmData {
			// Convert int to int16 (clamp if needed)
			if val > 32767 {
				val = 32767
			} else if val < -32768 {
				val = -32768
			}
			dataSlice[i] = int16(val)
		}
	case tensortypes.INT32:
		dataSlice, ok := data.([]int32)
		if !ok {
			return types.NewError("unmarshal", "audio", "tensor data is not []int32", nil)
		}
		for i, val := range pcmData {
			dataSlice[i] = int32(val)
		}
	case tensortypes.FP32:
		dataSlice, ok := data.([]float32)
		if !ok {
			return types.NewError("unmarshal", "audio", "tensor data is not []float32", nil)
		}
		if isFloat {
			// Already float format, convert int buffer to float
			// This shouldn't happen with go-audio/wav, but handle it
			for i, val := range pcmData {
				dataSlice[i] = float32(val) / 2147483647.0 // Normalize to [-1.0, 1.0]
			}
		} else {
			// Convert integer PCM to float
			// For 16-bit: max value is 32768 (2^15)
			// For 24-bit: max value is 8388608 (2^23)
			// For 32-bit: max value is 2147483648 (2^31)
			var maxVal float32
			switch bitDepth {
			case 8:
				maxVal = 128.0
			case 16:
				maxVal = 32768.0
			case 24:
				maxVal = 8388608.0
			case 32:
				maxVal = 2147483648.0
			default:
				maxVal = 32768.0 // Default to 16-bit
			}
			for i, val := range pcmData {
				dataSlice[i] = float32(val) / maxVal
			}
		}
	case tensortypes.UINT8:
		dataSlice, ok := data.([]uint8)
		if !ok {
			return types.NewError("unmarshal", "audio", "tensor data is not []uint8", nil)
		}
		for i, val := range pcmData {
			// Convert to unsigned 8-bit (offset by 128)
			u8Val := val + 128
			if u8Val > 255 {
				u8Val = 255
			} else if u8Val < 0 {
				u8Val = 0
			}
			dataSlice[i] = uint8(u8Val)
		}
	default:
		return types.NewError("unmarshal", "audio", fmt.Sprintf("unsupported tensor dtype: %v", dtype), nil)
	}

	return nil
}

// approxBytesPerSample is the nominal sample size used for the approximate byte statistics.
const approxBytesPerSample = 4

// multiWAVFile holds one decoded WAV file taking part in a multi-file combine.
type multiWAVFile struct {
	tensor     tensor.Tensor
	frames     int
	channels   int
	sampleRate int
	dtype      tensortypes.DataType
}

// multiWAVSet is the collection of decoded files plus the layout of the combined tensor.
type multiWAVSet struct {
	files         []multiWAVFile
	sampleRate    int // sample rate of the first file
	dtype         tensortypes.DataType
	maxFrames     int
	totalChannels int
}

// readMultipleWAV reads multiple WAV files and combines them into a single tensor.
// All files must have the same sample rate (no resampling).
// Channels are concatenated: file 0 → ch 0..N, file 1 → ch N+1..M, etc.
func (u *Unmarshaller) readMultipleWAV(paths []string, cfg config, dstType tensortypes.DataType, tensorFactory func(tensortypes.DataType, types.Shape) tensor.Tensor) (tensor.Tensor, error) {
	if len(paths) == 0 {
		return nil, types.NewError("unmarshal", "audio", "no WAV paths provided", nil)
	}

	set, err := u.readWAVSet(paths, cfg, dstType, tensorFactory)
	if err != nil {
		return nil, err
	}

	// Determine common dtype (already set from first file or dstType)
	// Convert all tensors to common dtype if needed
	if err := convertWAVSetDtype(set.files, set.dtype, tensorFactory); err != nil {
		return nil, err
	}

	combined, err := combineWAVSet(set, tensorFactory)
	if err != nil {
		return nil, err
	}

	u.recordMultiWAVFormat(set)
	return combined, nil
}

// readWAVSet reads every file, checks sample rate consistency and accumulates the combined layout.
func (u *Unmarshaller) readWAVSet(paths []string, cfg config, dstType tensortypes.DataType, tensorFactory func(tensortypes.DataType, types.Shape) tensor.Tensor) (multiWAVSet, error) {
	set := multiWAVSet{files: make([]multiWAVFile, 0, len(paths))}

	// Read each file
	for i, path := range paths {
		t, err := u.readSingleWAV(path, cfg, dstType, tensorFactory)
		if err != nil {
			return multiWAVSet{}, types.NewError("unmarshal", "audio", fmt.Sprintf("failed to read file %d (%s): %v", i, path, err), err)
		}

		shape := t.Shape()
		frames := shape[0]
		channels := shape[1]

		// Verify sample rate consistency
		if i == 0 {
			set.sampleRate = u.lastSampleRate
			if dstType != tensortypes.DT_UNKNOWN {
				set.dtype = dstType
			} else {
				set.dtype = u.lastDataType
			}
		} else if u.lastSampleRate != set.sampleRate {
			return multiWAVSet{}, types.NewError("unmarshal", "audio",
				fmt.Sprintf("sample rate mismatch: file %d has %d Hz, expected %d Hz (resampling not supported)",
					i, u.lastSampleRate, set.sampleRate), nil)
		}

		// Track maximum frames (for padding)
		if frames > set.maxFrames {
			set.maxFrames = frames
		}
		set.totalChannels += channels

		set.files = append(set.files, multiWAVFile{
			tensor:     t,
			frames:     frames,
			channels:   channels,
			sampleRate: u.lastSampleRate,
			dtype:      u.lastDataType,
		})
	}
	return set, nil
}

// convertWAVSetDtype copies every file whose dtype differs from dtype into a new tensor of dtype.
func convertWAVSetDtype(files []multiWAVFile, dtype tensortypes.DataType, tensorFactory func(tensortypes.DataType, types.Shape) tensor.Tensor) error {
	for i := range files {
		if files[i].dtype != dtype {
			// Create new tensor with target dtype and same shape
			fileShape := files[i].tensor.Shape()
			converted := tensorFactory(dtype, fileShape)
			if converted == nil {
				return types.NewError("unmarshal", "audio", fmt.Sprintf("failed to create converted tensor from %v to %v", files[i].dtype, dtype), nil)
			}
			// Copy with type conversion
			converted.Copy(files[i].tensor)
			files[i].tensor = converted
			files[i].dtype = dtype
		}
	}
	return nil
}

// combineWAVSet allocates the [maxFrames, totalChannels] tensor and fills it with every file's channels.
func combineWAVSet(set multiWAVSet, tensorFactory func(tensortypes.DataType, types.Shape) tensor.Tensor) (tensor.Tensor, error) {
	// Create combined tensor with shape [maxFrames, totalChannels]
	combinedShape := tensor.NewShape(set.maxFrames, set.totalChannels)
	if tensorFactory == nil {
		tensorFactory = func(dtype tensortypes.DataType, shape types.Shape) tensor.Tensor {
			return tensor.New(dtype, shape)
		}
	}
	combined := tensorFactory(set.dtype, combinedShape)
	if combined == nil {
		return nil, types.NewError("unmarshal", "audio", "failed to create combined tensor", nil)
	}

	// Combine channels from all files
	combinedData := combined.Data()
	if combinedData == nil {
		return nil, types.NewError("unmarshal", "audio", "combined tensor data is nil", nil)
	}

	if err := copyWAVSetChannels(set, combinedData); err != nil {
		return nil, err
	}
	return combined, nil
}

// copyWAVSetChannels copies data from each file to its channel range of combinedData.
func copyWAVSetChannels(set multiWAVSet, combinedData any) error {
	channelOffset := 0
	for _, file := range set.files {
		srcData := file.tensor.Data()
		if srcData == nil {
			// Leave this file's channels zero; later files keep their documented channel range.
			channelOffset += file.channels
			continue
		}

		// Copy frames from source to combined tensor
		switch set.dtype {
		case tensortypes.INT16:
			copyFileChannels(combinedData.([]int16), srcData.([]int16), file, channelOffset, set)
		case tensortypes.INT32:
			copyFileChannels(combinedData.([]int32), srcData.([]int32), file, channelOffset, set)
		case tensortypes.FP32:
			copyFileChannels(combinedData.([]float32), srcData.([]float32), file, channelOffset, set)
		case tensortypes.UINT8:
			copyFileChannels(combinedData.([]uint8), srcData.([]uint8), file, channelOffset, set)
		default:
			return types.NewError("unmarshal", "audio", fmt.Sprintf("unsupported dtype for concatenation: %v", set.dtype), nil)
		}

		channelOffset += file.channels
	}
	return nil
}

// copyFileChannels copies file's frames into dst at channelOffset and zero-pads up to set.maxFrames.
func copyFileChannels[T any](dst, src []T, file multiWAVFile, channelOffset int, set multiWAVSet) {
	var zero T
	for frame := 0; frame < file.frames; frame++ {
		for ch := 0; ch < file.channels; ch++ {
			dst[frame*set.totalChannels+channelOffset+ch] = src[frame*file.channels+ch]
		}
	}
	// Pad remaining frames with zeros
	for frame := file.frames; frame < set.maxFrames; frame++ {
		for ch := 0; ch < file.channels; ch++ {
			dst[frame*set.totalChannels+channelOffset+ch] = zero
		}
	}
}

// recordMultiWAVFormat publishes the combined format and updates the statistics.
func (u *Unmarshaller) recordMultiWAVFormat(set multiWAVSet) {
	// Update format info
	u.lastSampleRate = set.sampleRate
	u.lastChannels = set.totalChannels
	u.lastDataType = set.dtype

	// Update statistics
	atomic.AddInt64(&u.stats.frames, int64(set.maxFrames))
	atomic.AddInt64(&u.stats.bytes, int64(set.maxFrames*set.totalChannels*approxBytesPerSample)) // Approximate
}
