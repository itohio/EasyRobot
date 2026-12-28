package audio

import (
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
	tensortypes "github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// writePCMWAV writes a PCM WAV file where sample (frame f, channel c) = base(c)+f.
// bits is 8 (unsigned), 16 or 32.
func writePCMWAV(t *testing.T, dir, name string, rate, channels, frames, bits int) string {
	t.Helper()
	bytesPer := bits / 8
	dataLen := frames * channels * bytesPer
	buf := make([]byte, 0, 44+dataLen)
	le := binary.LittleEndian
	buf = append(buf, "RIFF"...)
	buf = le.AppendUint32(buf, uint32(36+dataLen))
	buf = append(buf, "WAVEfmt "...)
	buf = le.AppendUint32(buf, 16)
	buf = le.AppendUint16(buf, 1)
	buf = le.AppendUint16(buf, uint16(channels))
	buf = le.AppendUint32(buf, uint32(rate))
	buf = le.AppendUint32(buf, uint32(rate*channels*bytesPer))
	buf = le.AppendUint16(buf, uint16(channels*bytesPer))
	buf = le.AppendUint16(buf, uint16(bits))
	buf = append(buf, "data"...)
	buf = le.AppendUint32(buf, uint32(dataLen))
	for f := 0; f < frames; f++ {
		for c := 0; c < channels; c++ {
			v := 10*(c+1) + f
			switch bits {
			case 8:
				buf = append(buf, byte(v))
			case 16:
				buf = le.AppendUint16(buf, uint16(v))
			case 32:
				buf = le.AppendUint32(buf, uint32(v))
			}
		}
	}
	path := filepath.Join(dir, name)
	require.NoError(t, os.WriteFile(path, buf, 0o644))
	return path
}

// expectedGrid returns the row-major [maxFrames x totalCh] grid expected from files given as (channels, frames).
func expectedGrid(files [][2]int) (grid []int, rows, cols int) {
	for _, f := range files {
		cols += f[0]
		if f[1] > rows {
			rows = f[1]
		}
	}
	grid = make([]int, rows*cols)
	off := 0
	for _, f := range files {
		for fr := 0; fr < f[1]; fr++ {
			for c := 0; c < f[0]; c++ {
				grid[fr*cols+off+c] = 10*(c+1) + fr
			}
		}
		off += f[0]
	}
	return
}

type factoryCall struct {
	dtype tensortypes.DataType
	shape [2]int
}

func recordingFactory(calls *[]factoryCall) func(tensortypes.DataType, types.Shape) tensor.Tensor {
	return func(d tensortypes.DataType, s types.Shape) tensor.Tensor {
		*calls = append(*calls, factoryCall{d, [2]int{s[0], s[1]}})
		return tensor.New(d, s)
	}
}

func defaultFactory(d tensortypes.DataType, s types.Shape) tensor.Tensor { return tensor.New(d, s) }

// uint8Bias is the offset the unmarshaller adds when producing UINT8 samples (observed: sample+128).
const uint8Bias = 128

func asInts(t *testing.T, data any) []int {
	t.Helper()
	switch x := data.(type) {
	case []int16:
		out := make([]int, len(x))
		for i, v := range x {
			out[i] = int(v)
		}
		return out
	case []int32:
		out := make([]int, len(x))
		for i, v := range x {
			out[i] = int(v)
		}
		return out
	case []uint8:
		out := make([]int, len(x))
		for i, v := range x {
			out[i] = int(v)
			if v != 0 { // 0 is padding; every real sample carries the bias
				out[i] -= uint8Bias
			}
		}
		return out
	case []float32:
		out := make([]int, len(x))
		for i, v := range x {
			out[i] = int(v*32768 + 0.5)
		}
		return out
	}
	t.Fatalf("unexpected data type %T", data)
	return nil
}

func requireErrText(t *testing.T, err error, want string) *types.Error {
	t.Helper()
	require.Error(t, err)
	var te *types.Error
	require.True(t, errors.As(err, &te))
	assert.Equal(t, "unmarshal", te.Op)
	assert.Equal(t, "audio", te.Format)
	assert.Equal(t, want, te.Message)
	return te
}

func TestReadMultipleWAV_NoPaths(t *testing.T) {
	u := NewUnmarshaller()
	for _, paths := range [][]string{nil, {}} {
		res, err := u.readMultipleWAV(paths, config{}, tensortypes.DT_UNKNOWN, defaultFactory)
		assert.Nil(t, res)
		te := requireErrText(t, err, "no WAV paths provided")
		assert.NoError(t, te.Err)
		assert.Equal(t, "marshaller: unmarshal(audio): no WAV paths provided: <nil>", err.Error())
	}
	assert.Equal(t, 0, u.lastSampleRate)
	assert.Equal(t, 0, u.lastChannels)
	assert.Equal(t, tensortypes.DT_UNKNOWN, u.lastDataType)
	assert.Zero(t, u.stats.frames)
}

func TestReadMultipleWAV_TestdataSameLength(t *testing.T) {
	td := func(n string) string { return filepath.Join("testdata", n) }
	u := NewUnmarshaller()
	var calls []factoryCall
	res, err := u.readMultipleWAV([]string{td("mono_int16.wav"), td("mono_int16_phase10.wav")}, config{}, tensortypes.DT_UNKNOWN, recordingFactory(&calls))
	require.NoError(t, err)
	assert.Equal(t, types.Shape{110000, 2}, res.Shape())
	assert.Equal(t, tensortypes.INT16, res.DataType())
	data := res.Data().([]int16)
	assert.Equal(t, []int16{0, 4551, 7385, 11640, 14172, 17786}, data[:6])
	assert.Equal(t, []int16{-14172, -10127, -7385, -2905}, data[len(data)-4:])
	assert.Equal(t, 22000, u.SampleRate())
	assert.Equal(t, 2, u.Channels())
	assert.Equal(t, tensortypes.INT16, u.lastDataType)
	assert.EqualValues(t, 3*110000, u.stats.frames)
	assert.EqualValues(t, 110000*2*4+2*110000*4, u.stats.bytes)
	assert.Equal(t, []factoryCall{
		{tensortypes.INT16, [2]int{110000, 1}},
		{tensortypes.INT16, [2]int{110000, 1}},
		{tensortypes.INT16, [2]int{110000, 2}},
	}, calls)
}

func TestReadMultipleWAV_TestdataMonoPlusStereo(t *testing.T) {
	td := func(n string) string { return filepath.Join("testdata", n) }
	for _, tc := range []struct {
		name  string
		a, b  string
		dtype tensortypes.DataType
		check func(t *testing.T, data any)
	}{
		{"int16", "mono_int16.wav", "stereo_int16.wav", tensortypes.INT16, func(t *testing.T, d any) {
			x := d.([]int16)
			assert.Equal(t, []int16{0, 0, 0, 7385, 7385, 7385}, x[:6])
			assert.Equal(t, []int16{-14172, -7385, -7385, -7385}, x[len(x)-4:])
		}},
		{"uint8", "mono_uint8.wav", "stereo_uint8.wav", tensortypes.UINT8, func(t *testing.T, d any) {
			x := d.([]uint8)
			assert.Equal(t, []uint8{255, 255, 255, 255, 255, 255}, x[:6])
			assert.Equal(t, []uint8{200, 226, 226, 226}, x[len(x)-4:])
		}},
		{"int32", "mono_int32.wav", "stereo_int32.wav", tensortypes.INT32, func(t *testing.T, d any) {
			x := d.([]int32)
			require.Len(t, x, 330000)
			assert.Equal(t, int32(0), x[0])
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			u := NewUnmarshaller()
			res, err := u.readMultipleWAV([]string{td(tc.a), td(tc.b)}, config{}, tensortypes.DT_UNKNOWN, defaultFactory)
			require.NoError(t, err)
			assert.Equal(t, types.Shape{110000, 3}, res.Shape())
			assert.Equal(t, tc.dtype, res.DataType())
			assert.Equal(t, 3, u.Channels())
			assert.Equal(t, tc.dtype, u.lastDataType)
			assert.EqualValues(t, 3*110000, u.stats.frames)
			assert.EqualValues(t, 110000*3*4+(110000+2*110000)*4, u.stats.bytes)
			tc.check(t, res.Data())
		})
	}
}

func TestReadMultipleWAV_PaddingAndChannelOffsets(t *testing.T) {
	dir := t.TempDir()
	for _, bits := range []int{8, 16, 32} {
		t.Run(fmt.Sprintf("bits%d", bits), func(t *testing.T) {
			a := writePCMWAV(t, dir, fmt.Sprintf("a%d.wav", bits), 8000, 2, 3, bits)
			b := writePCMWAV(t, dir, fmt.Sprintf("b%d.wav", bits), 8000, 1, 5, bits)
			c := writePCMWAV(t, dir, fmt.Sprintf("c%d.wav", bits), 8000, 3, 4, bits)
			u := NewUnmarshaller()
			res, err := u.readMultipleWAV([]string{a, b, c}, config{}, tensortypes.DT_UNKNOWN, defaultFactory)
			require.NoError(t, err)
			grid, rows, cols := expectedGrid([][2]int{{2, 3}, {1, 5}, {3, 4}})
			assert.Equal(t, types.Shape{rows, cols}, res.Shape())
			assert.Equal(t, grid, asInts(t, res.Data()))
			assert.Equal(t, 8000, u.SampleRate())
			assert.Equal(t, 6, u.Channels())
			assert.EqualValues(t, 3+5+4+5, u.stats.frames)
			assert.EqualValues(t, int64(5*6*4)+int64((3*2+5*1+4*3)*4), u.stats.bytes)
		})
	}
}

func TestReadMultipleWAV_ShorterFirstAndLongerLast(t *testing.T) {
	dir := t.TempDir()
	a := writePCMWAV(t, dir, "a.wav", 8000, 1, 6, 16)
	b := writePCMWAV(t, dir, "b.wav", 8000, 1, 2, 16)
	u := NewUnmarshaller()
	res, err := u.readMultipleWAV([]string{a, b}, config{}, tensortypes.DT_UNKNOWN, defaultFactory)
	require.NoError(t, err)
	grid, rows, cols := expectedGrid([][2]int{{1, 6}, {1, 2}})
	assert.Equal(t, types.Shape{rows, cols}, res.Shape())
	assert.Equal(t, grid, asInts(t, res.Data()))
}

func TestReadMultipleWAV_DtypeConversionToFirstFile(t *testing.T) {
	td := func(n string) string { return filepath.Join("testdata", n) }
	u := NewUnmarshaller()
	var calls []factoryCall
	res, err := u.readMultipleWAV([]string{td("mono_int16.wav"), td("mono_int32.wav")}, config{}, tensortypes.DT_UNKNOWN, recordingFactory(&calls))
	require.NoError(t, err)
	assert.Equal(t, tensortypes.INT16, res.DataType())
	assert.Equal(t, types.Shape{110000, 2}, res.Shape())
	assert.Equal(t, []factoryCall{
		{tensortypes.INT16, [2]int{110000, 1}}, // file 0
		{tensortypes.INT32, [2]int{110000, 1}}, // file 1
		{tensortypes.INT16, [2]int{110000, 1}}, // converted file 1
		{tensortypes.INT16, [2]int{110000, 2}}, // combined
	}, calls)
	data := res.Data().([]int16)
	assert.Equal(t, []int16{0, 0, 7385, 32767, 14172, 32767}, data[:6])
	assert.Equal(t, []int16{-14172, -32768, -7385, -32768}, data[len(data)-4:])
	assert.Equal(t, tensortypes.INT16, u.lastDataType)
	assert.Equal(t, types.INT16, u.DataType())

	// reversed: first file INT32 wins
	u = NewUnmarshaller()
	calls = nil
	res, err = u.readMultipleWAV([]string{td("mono_int32.wav"), td("mono_int16.wav")}, config{}, tensortypes.DT_UNKNOWN, recordingFactory(&calls))
	require.NoError(t, err)
	assert.Equal(t, tensortypes.INT32, res.DataType())
	assert.Equal(t, tensortypes.INT32, u.lastDataType)
	require.Len(t, calls, 4)
	assert.Equal(t, factoryCall{tensortypes.INT32, [2]int{110000, 1}}, calls[2])
	assert.Equal(t, factoryCall{tensortypes.INT32, [2]int{110000, 2}}, calls[3])
	d32 := res.Data().([]int32)
	assert.Equal(t, int32(0), d32[0])
	assert.Equal(t, int32(0), d32[1])
}

func TestReadMultipleWAV_DtypeConversionFloatAndMix(t *testing.T) {
	td := func(n string) string { return filepath.Join("testdata", n) }
	u := NewUnmarshaller()
	var calls []factoryCall
	res, err := u.readMultipleWAV([]string{td("mono_fp32.wav"), td("stereo_int16.wav")}, config{}, tensortypes.DT_UNKNOWN, recordingFactory(&calls))
	require.NoError(t, err)
	assert.Equal(t, tensortypes.INT32, res.DataType())
	assert.Equal(t, types.Shape{110000, 3}, res.Shape())
	assert.Equal(t, []factoryCall{
		{tensortypes.INT32, [2]int{110000, 1}},
		{tensortypes.INT16, [2]int{110000, 2}},
		{tensortypes.INT32, [2]int{110000, 2}},
		{tensortypes.INT32, [2]int{110000, 3}},
	}, calls)
	data := res.Data().([]int32)
	assert.Equal(t, []int32{0, 0, 0, 484012846, 7385, 7385}, data[:6])
	assert.Equal(t, []int32{-14172, -484012846, -7385, -7385}, data[len(data)-4:])
}

func TestReadMultipleWAV_DstTypeForcesConversionOfEveryFile(t *testing.T) {
	td := func(n string) string { return filepath.Join("testdata", n) }
	// readSingleWAV does not update lastDataType when dstType is given, so every file
	// (whose recorded dtype is stale) is converted into dstType.
	u := NewUnmarshaller()
	var calls []factoryCall
	res, err := u.readMultipleWAV([]string{td("mono_int16.wav"), td("mono_int16.wav")}, config{}, tensortypes.INT16, recordingFactory(&calls))
	require.NoError(t, err)
	assert.Equal(t, []factoryCall{
		{tensortypes.INT16, [2]int{110000, 1}},
		{tensortypes.INT16, [2]int{110000, 1}},
		{tensortypes.INT16, [2]int{110000, 1}},
		{tensortypes.INT16, [2]int{110000, 1}},
		{tensortypes.INT16, [2]int{110000, 2}},
	}, calls)
	data := res.Data().([]int16)
	assert.Equal(t, []int16{0, 0, 7385, 7385, 14172, 14172}, data[:6])
	assert.Equal(t, tensortypes.INT16, u.lastDataType)

	u = NewUnmarshaller()
	calls = nil
	res, err = u.readMultipleWAV([]string{td("mono_int16.wav"), td("mono_int32.wav")}, config{}, tensortypes.FP32, recordingFactory(&calls))
	require.NoError(t, err)
	assert.Equal(t, tensortypes.FP32, res.DataType())
	assert.Equal(t, tensortypes.FP32, u.lastDataType)
	require.Len(t, calls, 5)
	for _, c := range calls[:4] {
		assert.Equal(t, tensortypes.FP32, c.dtype)
	}
	assert.Equal(t, [2]int{110000, 2}, calls[4].shape)
	f := res.Data().([]float32)
	assert.InDelta(t, 0.22537231, f[2], 1e-6)
	assert.InDelta(t, 0.22538604, f[3], 1e-6)
	assert.InDelta(t, -0.43251264, f[len(f)-3], 1e-6)

	// FP32 padding / offsets
	dir := t.TempDir()
	a := writePCMWAV(t, dir, "a.wav", 8000, 2, 2, 16)
	b := writePCMWAV(t, dir, "b.wav", 8000, 1, 4, 16)
	u = NewUnmarshaller()
	res, err = u.readMultipleWAV([]string{a, b}, config{}, tensortypes.FP32, defaultFactory)
	require.NoError(t, err)
	grid, rows, cols := expectedGrid([][2]int{{2, 2}, {1, 4}})
	assert.Equal(t, types.Shape{rows, cols}, res.Shape())
	assert.Equal(t, grid, asInts(t, res.Data()))
	assert.Equal(t, tensortypes.FP32, u.lastDataType)
}

func TestReadMultipleWAV_DstTypeUINT8AndINT32Padding(t *testing.T) {
	dir := t.TempDir()
	a := writePCMWAV(t, dir, "a.wav", 8000, 2, 2, 16)
	b := writePCMWAV(t, dir, "b.wav", 8000, 1, 4, 16)
	grid, rows, cols := expectedGrid([][2]int{{2, 2}, {1, 4}})
	for _, dt := range []tensortypes.DataType{tensortypes.INT16, tensortypes.INT32, tensortypes.UINT8} {
		u := NewUnmarshaller()
		res, err := u.readMultipleWAV([]string{a, b}, config{}, dt, defaultFactory)
		require.NoError(t, err, "%v", dt)
		assert.Equal(t, dt, res.DataType())
		assert.Equal(t, types.Shape{rows, cols}, res.Shape())
		assert.Equal(t, grid, asInts(t, res.Data()), "%v", dt)
	}
}

func TestReadMultipleWAV_SampleRateMismatch(t *testing.T) {
	dir := t.TempDir()
	a := writePCMWAV(t, dir, "a.wav", 8000, 2, 3, 16)
	b := writePCMWAV(t, dir, "b.wav", 8000, 1, 3, 16)
	c := writePCMWAV(t, dir, "c.wav", 16000, 3, 3, 16)
	var calls []factoryCall
	u := NewUnmarshaller()
	res, err := u.readMultipleWAV([]string{a, b, c, filepath.Join(dir, "missing.wav")}, config{}, tensortypes.DT_UNKNOWN, recordingFactory(&calls))
	assert.Nil(t, res)
	te := requireErrText(t, err, "sample rate mismatch: file 2 has 16000 Hz, expected 8000 Hz (resampling not supported)")
	assert.NoError(t, te.Err)
	assert.Len(t, calls, 3, "stops before reading later files; no combine step")
	// state left by the files read so far (the failing file included)
	assert.Equal(t, 16000, u.lastSampleRate)
	assert.Equal(t, 3, u.lastChannels)
	assert.EqualValues(t, 9, u.stats.frames)

	// mismatch on file 1
	_, err = u.readMultipleWAV([]string{a, c}, config{}, tensortypes.DT_UNKNOWN, defaultFactory)
	requireErrText(t, err, "sample rate mismatch: file 1 has 16000 Hz, expected 8000 Hz (resampling not supported)")

	// the first file's rate is the reference, even when later files agree with each other
	_, err = u.readMultipleWAV([]string{c, a, b}, config{}, tensortypes.DT_UNKNOWN, defaultFactory)
	requireErrText(t, err, "sample rate mismatch: file 1 has 8000 Hz, expected 16000 Hz (resampling not supported)")
}

func TestReadMultipleWAV_ReadErrorsAreWrappedWithIndexAndPath(t *testing.T) {
	dir := t.TempDir()
	a := writePCMWAV(t, dir, "a.wav", 8000, 1, 3, 16)
	missing := filepath.Join(dir, "missing.wav")
	var calls []factoryCall
	u := NewUnmarshaller()
	res, err := u.readMultipleWAV([]string{a, missing}, config{}, tensortypes.DT_UNKNOWN, recordingFactory(&calls))
	assert.Nil(t, res)
	te := requireErrText(t, err, fmt.Sprintf("failed to read file 1 (%s): %v", missing, te0(t, missing)))
	require.NotNil(t, te.Err)
	var inner *types.Error
	require.True(t, errors.As(te.Err, &inner))
	assert.Equal(t, "failed to open WAV file: "+missing, inner.Message)
	assert.True(t, errors.Is(err, os.ErrNotExist))
	assert.Len(t, calls, 1)

	// first file
	_, err = u.readMultipleWAV([]string{missing, a}, config{}, tensortypes.DT_UNKNOWN, defaultFactory)
	requireErrText(t, err, fmt.Sprintf("failed to read file 0 (%s): %v", missing, te0(t, missing)))

	// invalid WAV
	bad := filepath.Join(dir, "bad.wav")
	require.NoError(t, os.WriteFile(bad, []byte("not a wav file at all"), 0o644))
	_, err = u.readMultipleWAV([]string{a, bad}, config{}, tensortypes.DT_UNKNOWN, defaultFactory)
	require.Error(t, err)
	var te2 *types.Error
	require.True(t, errors.As(err, &te2))
	assert.Contains(t, te2.Message, fmt.Sprintf("failed to read file 1 (%s): ", bad))
	assert.NotNil(t, te2.Err)

	// WAV with header but no audio data
	empty := writePCMWAV(t, dir, "empty.wav", 8000, 1, 0, 16)
	_, err = u.readMultipleWAV([]string{a, empty}, config{}, tensortypes.DT_UNKNOWN, defaultFactory)
	te3 := requireErrText(t, err, fmt.Sprintf("failed to read file 1 (%s): %v", empty, "marshaller: unmarshal(audio): WAV file contains no audio data: <nil>"))
	assert.Equal(t, "WAV file contains no audio data", te3.Err.(*types.Error).Message)
}

// te0 returns the text of the error readSingleWAV yields for a missing file.
func te0(t *testing.T, path string) string {
	t.Helper()
	_, err := NewUnmarshaller().readSingleWAV(path, config{}, tensortypes.DT_UNKNOWN, defaultFactory)
	require.Error(t, err)
	return err.Error()
}

func TestReadMultipleWAV_ConfigValidationAppliesPerFile(t *testing.T) {
	dir := t.TempDir()
	a := writePCMWAV(t, dir, "a.wav", 8000, 2, 3, 16)
	b := writePCMWAV(t, dir, "b.wav", 8000, 1, 3, 16)

	cfg := config{}
	cfg.wav.sampleRate = 44100
	_, err := NewUnmarshaller().readMultipleWAV([]string{a, b}, cfg, tensortypes.DT_UNKNOWN, defaultFactory)
	te := requireErrText(t, err, fmt.Sprintf("failed to read file 0 (%s): %v", a,
		"marshaller: unmarshal(audio): sample rate mismatch: file has 8000 Hz, expected 44100 Hz (resampling not supported): <nil>"))
	assert.Contains(t, te.Err.Error(), "expected 44100 Hz")

	cfg = config{}
	cfg.wav.channels = 2
	_, err = NewUnmarshaller().readMultipleWAV([]string{a, b}, cfg, tensortypes.DT_UNKNOWN, defaultFactory)
	requireErrText(t, err, fmt.Sprintf("failed to read file 1 (%s): %v", b,
		"marshaller: unmarshal(audio): channel count mismatch: file has 1 channels, expected 2: <nil>"))

	// matching config passes
	cfg = config{}
	cfg.wav.sampleRate = 8000
	res, err := NewUnmarshaller().readMultipleWAV([]string{a, a}, cfg, tensortypes.DT_UNKNOWN, defaultFactory)
	require.NoError(t, err)
	assert.Equal(t, types.Shape{3, 4}, res.Shape())
}

func TestReadMultipleWAV_UnsupportedDstType(t *testing.T) {
	td := filepath.Join("testdata", "mono_int16.wav")
	res, err := NewUnmarshaller().readMultipleWAV([]string{td, td}, config{}, tensortypes.INT64, defaultFactory)
	assert.Nil(t, res)
	requireErrText(t, err, fmt.Sprintf("failed to read file 0 (%s): %v", td,
		"marshaller: unmarshal(audio): unsupported tensor dtype: 1: <nil>"))
}

func TestReadMultipleWAV_NilFactory(t *testing.T) {
	dir := t.TempDir()
	a := writePCMWAV(t, dir, "a.wav", 8000, 1, 3, 16)
	b := writePCMWAV(t, dir, "b.wav", 8000, 1, 2, 16)
	// same dtype: nil factory falls back to tensor.New for reads and for the combined tensor
	res, err := NewUnmarshaller().readMultipleWAV([]string{a, b}, config{}, tensortypes.DT_UNKNOWN, nil)
	require.NoError(t, err)
	grid, rows, cols := expectedGrid([][2]int{{1, 3}, {1, 2}})
	assert.Equal(t, types.Shape{rows, cols}, res.Shape())
	assert.Equal(t, grid, asInts(t, res.Data()))

	// a dtype conversion step needs the factory before the default is installed: nil dereference
	c := writePCMWAV(t, dir, "c.wav", 8000, 1, 2, 32)
	assert.Panics(t, func() {
		_, _ = NewUnmarshaller().readMultipleWAV([]string{a, c}, config{}, tensortypes.DT_UNKNOWN, nil)
	})
}

// scriptedFactory wraps tensors and lets the test replace the result of the nth call.
type scriptedFactory struct {
	n       int
	replace map[int]func(tensor.Tensor) tensor.Tensor
}

func (s *scriptedFactory) make(d tensortypes.DataType, sh types.Shape) tensor.Tensor {
	i := s.n
	s.n++
	t := tensor.New(d, sh)
	if f, ok := s.replace[i]; ok {
		return f(t)
	}
	return t
}

type nilDataTensor struct{ tensor.Tensor }

func (nilDataTensor) Data() any { return nil }

func TestReadMultipleWAV_FactoryFailures(t *testing.T) {
	dir := t.TempDir()
	a := writePCMWAV(t, dir, "a.wav", 8000, 1, 3, 16)
	b := writePCMWAV(t, dir, "b.wav", 8000, 1, 3, 32)
	nilTensor := func(tensor.Tensor) tensor.Tensor { return nil }

	t.Run("read tensor", func(t *testing.T) {
		sf := &scriptedFactory{replace: map[int]func(tensor.Tensor) tensor.Tensor{1: nilTensor}}
		res, err := NewUnmarshaller().readMultipleWAV([]string{a, b}, config{}, tensortypes.DT_UNKNOWN, sf.make)
		assert.Nil(t, res)
		requireErrText(t, err, fmt.Sprintf("failed to read file 1 (%s): %v", b, "marshaller: unmarshal(audio): failed to create tensor: <nil>"))
		assert.Equal(t, 2, sf.n)
	})
	t.Run("converted tensor", func(t *testing.T) {
		sf := &scriptedFactory{replace: map[int]func(tensor.Tensor) tensor.Tensor{2: nilTensor}}
		res, err := NewUnmarshaller().readMultipleWAV([]string{a, b}, config{}, tensortypes.DT_UNKNOWN, sf.make)
		assert.Nil(t, res)
		te := requireErrText(t, err, fmt.Sprintf("failed to create converted tensor from %v to %v", tensortypes.INT32, tensortypes.INT16))
		assert.NoError(t, te.Err)
		assert.Equal(t, 3, sf.n)
	})
	t.Run("combined tensor", func(t *testing.T) {
		sf := &scriptedFactory{replace: map[int]func(tensor.Tensor) tensor.Tensor{3: nilTensor}}
		res, err := NewUnmarshaller().readMultipleWAV([]string{a, b}, config{}, tensortypes.DT_UNKNOWN, sf.make)
		assert.Nil(t, res)
		requireErrText(t, err, "failed to create combined tensor")
		assert.Equal(t, 4, sf.n)
	})
	t.Run("combined data nil", func(t *testing.T) {
		sf := &scriptedFactory{replace: map[int]func(tensor.Tensor) tensor.Tensor{
			3: func(x tensor.Tensor) tensor.Tensor { return nilDataTensor{x} },
		}}
		u := NewUnmarshaller()
		res, err := u.readMultipleWAV([]string{a, b}, config{}, tensortypes.DT_UNKNOWN, sf.make)
		assert.Nil(t, res)
		requireErrText(t, err, "combined tensor data is nil")
		// format info is not published on failure
		assert.Equal(t, 1, u.lastChannels)
	})
	t.Run("combined tensor with no conversion", func(t *testing.T) {
		sf := &scriptedFactory{replace: map[int]func(tensor.Tensor) tensor.Tensor{2: nilTensor}}
		res, err := NewUnmarshaller().readMultipleWAV([]string{a, a}, config{}, tensortypes.DT_UNKNOWN, sf.make)
		assert.Nil(t, res)
		requireErrText(t, err, "failed to create combined tensor")
		assert.Equal(t, 3, sf.n)
	})
}

func TestReadMultipleWAV_SourceWithNilDataLeavesItsChannelsZero(t *testing.T) {
	dir := t.TempDir()
	a := writePCMWAV(t, dir, "a.wav", 8000, 1, 2, 16)
	b := writePCMWAV(t, dir, "b.wav", 8000, 1, 2, 16)
	// dstType forces conversion of both files: calls 2 and 3 are the converted tensors.
	sf := &scriptedFactory{replace: map[int]func(tensor.Tensor) tensor.Tensor{
		2: func(x tensor.Tensor) tensor.Tensor { return nilDataTensor{x} },
	}}
	u := NewUnmarshaller()
	res, err := u.readMultipleWAV([]string{a, b}, config{}, tensortypes.INT16, sf.make)
	require.NoError(t, err)
	assert.Equal(t, types.Shape{2, 2}, res.Shape())
	// file 0 has no data: its channel stays zero, file 1 keeps its own channel (file 1 -> ch 1)
	assert.Equal(t, []int16{0, 10, 0, 11}, res.Data().([]int16))
	assert.Equal(t, 2, u.Channels())
	assert.EqualValues(t, 2*2+2, u.stats.frames)
}

func TestReadMultipleWAV_StatsAccumulateAcrossCalls(t *testing.T) {
	dir := t.TempDir()
	a := writePCMWAV(t, dir, "a.wav", 8000, 2, 3, 16)
	u := NewUnmarshaller()
	for i := 0; i < 2; i++ {
		_, err := u.readMultipleWAV([]string{a, a}, config{}, tensortypes.DT_UNKNOWN, defaultFactory)
		require.NoError(t, err)
	}
	assert.EqualValues(t, 2*(3+3+3), u.stats.frames)
	assert.EqualValues(t, 2*((3*2+3*2)*4+3*4*4), u.stats.bytes)
	assert.Equal(t, 4, u.Channels())
	assert.Equal(t, 8000, u.SampleRate())
}

type dirtyTensor struct{ tensor.Tensor }

func newDirty(x tensor.Tensor) tensor.Tensor {
	switch d := x.Data().(type) {
	case []int16:
		for i := range d {
			d[i] = 99
		}
	case []int32:
		for i := range d {
			d[i] = 99
		}
	case []float32:
		for i := range d {
			d[i] = 99
		}
	case []uint8:
		for i := range d {
			d[i] = 99
		}
	}
	return dirtyTensor{x}
}

func TestReadMultipleWAV_PaddingIsWrittenExplicitly(t *testing.T) {
	dir := t.TempDir()
	a := writePCMWAV(t, dir, "a.wav", 8000, 2, 2, 16)
	b := writePCMWAV(t, dir, "b.wav", 8000, 1, 4, 16)
	grid, rows, cols := expectedGrid([][2]int{{2, 2}, {1, 4}})
	for _, dt := range []tensortypes.DataType{tensortypes.INT16, tensortypes.INT32, tensortypes.FP32, tensortypes.UINT8} {
		// dstType forces conversion: calls 0,1 reads, 2,3 conversions, 4 combined
		sf := &scriptedFactory{replace: map[int]func(tensor.Tensor) tensor.Tensor{4: newDirty}}
		res, err := NewUnmarshaller().readMultipleWAV([]string{a, b}, config{}, dt, sf.make)
		require.NoError(t, err)
		assert.Equal(t, types.Shape{rows, cols}, res.Shape())
		assert.Equal(t, grid, asInts(t, res.Data()), "%v", dt)
	}
}

func TestReadMultipleWAV_SkippedStereoSourceKeepsBothChannels(t *testing.T) {
	dir := t.TempDir()
	a := writePCMWAV(t, dir, "a.wav", 8000, 2, 2, 16)
	b := writePCMWAV(t, dir, "b.wav", 8000, 1, 2, 16)
	sf := &scriptedFactory{replace: map[int]func(tensor.Tensor) tensor.Tensor{
		2: func(x tensor.Tensor) tensor.Tensor { return nilDataTensor{x} },
	}}
	res, err := NewUnmarshaller().readMultipleWAV([]string{a, b}, config{}, tensortypes.INT16, sf.make)
	require.NoError(t, err)
	assert.Equal(t, types.Shape{2, 3}, res.Shape())
	// the skipped stereo file owns channels 0-1; the mono file is channel 2
	assert.Equal(t, []int16{0, 0, 10, 0, 0, 11}, res.Data().([]int16))
}
