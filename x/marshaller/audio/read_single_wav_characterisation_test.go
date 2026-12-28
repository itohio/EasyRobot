package audio

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
	tensortypes "github.com/itohio/EasyRobot/x/math/tensor/types"
)

// TestReadSingleWAVCharacterisation pins readSingleWAV: the tensor, the
// "last" format fields and the statistics it leaves, per bit depth and
// destination type.
func TestReadSingleWAVCharacterisation(t *testing.T) {
	dir := t.TempDir()
	cases := []struct {
		name         string
		rate, ch, fr int
		bits         int
		dst          tensortypes.DataType
		wantDtype    tensortypes.DataType
		wantLast     tensortypes.DataType // lastDataType after the call
		want         []int
	}{
		{"16-bit stereo", 8000, 2, 3, 16, tensortypes.DT_UNKNOWN, tensortypes.INT16, tensortypes.INT16, []int{10, 20, 11, 21, 12, 22}},
		{"8-bit mono is biased unsigned", 8000, 1, 3, 8, tensortypes.DT_UNKNOWN, tensortypes.UINT8, tensortypes.UINT8, []int{10, 11, 12}},
		{"32-bit mono", 44100, 1, 2, 32, tensortypes.DT_UNKNOWN, tensortypes.INT32, tensortypes.INT32, []int{10, 11}},
		{"destination type leaves lastDataType unset", 8000, 1, 3, 16, tensortypes.INT32, tensortypes.INT32, tensortypes.DT_UNKNOWN, []int{10, 11, 12}},
		{"more than one read chunk", 8000, 2, 2500, 16, tensortypes.DT_UNKNOWN, tensortypes.INT16, tensortypes.INT16, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			path := writePCMWAV(t, dir, "x.wav", tc.rate, tc.ch, tc.fr, tc.bits)
			u := NewUnmarshaller()
			got, err := u.readSingleWAV(path, config{}, tc.dst, nil)
			if err != nil {
				t.Fatal(err)
			}
			if got.DataType() != tc.wantDtype {
				t.Errorf("dtype = %v, want %v", got.DataType(), tc.wantDtype)
			}
			if !reflect.DeepEqual(got.Shape(), types.Shape{tc.fr, tc.ch}) {
				t.Errorf("shape = %v, want [%d %d]", got.Shape(), tc.fr, tc.ch)
			}
			ints := asInts(t, got.Data())
			if tc.want != nil && !reflect.DeepEqual(ints, tc.want) {
				t.Errorf("data = %v, want %v", ints, tc.want)
			}
			if tc.want == nil { // sample (frame f, channel c) = 10*(c+1)+f
				for f := 0; f < tc.fr; f++ {
					for c := 0; c < tc.ch; c++ {
						if ints[f*tc.ch+c] != 10*(c+1)+f {
							t.Fatalf("sample[%d][%d] = %d, want %d", f, c, ints[f*tc.ch+c], 10*(c+1)+f)
						}
					}
				}
			}
			if u.lastSampleRate != tc.rate || u.lastChannels != tc.ch || u.lastDataType != tc.wantLast {
				t.Errorf("last = %d Hz, %d ch, %v; want %d, %d, %v", u.lastSampleRate, u.lastChannels, u.lastDataType, tc.rate, tc.ch, tc.wantLast)
			}
			if s := u.Health(); s["frames"] != int64(tc.fr) || s["bytes"] != int64(tc.fr*tc.ch*4) {
				t.Errorf("stats = %v, want frames %d bytes %d", s, tc.fr, tc.fr*tc.ch*4)
			}
		})
	}
}

// A 32-bit file whose format tag is 3 (IEEE float) maps to FP32. (The
// testdata file named mono_fp32.wav is format 1, PCM, and reads as INT32.)
func TestReadSingleWAVFloatCharacterisation(t *testing.T) {
	path := writePCMWAV(t, t.TempDir(), "f.wav", 8000, 1, 4, 32)
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	b[20] = 3
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
	u := NewUnmarshaller()
	got, err := u.readSingleWAV(path, config{}, tensortypes.DT_UNKNOWN, defaultFactory)
	if err != nil {
		t.Fatal(err)
	}
	if got.DataType() != tensortypes.FP32 || u.lastDataType != tensortypes.FP32 || !reflect.DeepEqual(got.Shape(), types.Shape{4, 1}) {
		t.Errorf("dtype %v last %v shape %v, want FP32 [4 1]", got.DataType(), u.lastDataType, got.Shape())
	}
}

func TestReadSingleWAVStatsAccumulateCharacterisation(t *testing.T) {
	dir := t.TempDir()
	a := writePCMWAV(t, dir, "a.wav", 8000, 2, 3, 16)
	b := writePCMWAV(t, dir, "b.wav", 8000, 1, 4, 16)
	u := NewUnmarshaller()
	for _, p := range []string{a, b} {
		if _, err := u.readSingleWAV(p, config{}, tensortypes.DT_UNKNOWN, nil); err != nil {
			t.Fatal(err)
		}
	}
	if s := u.Health(); s["frames"] != 7 || s["bytes"] != 3*2*4+4*4 || u.lastChannels != 1 {
		t.Errorf("stats = %v last channels %d, want frames 7 bytes 40, 1 channel", s, u.lastChannels)
	}
}

// The format fields and the data type are stored before the config is validated, so a rejected
// file still updates them (pinned).
func TestReadSingleWAVErrorsCharacterisation(t *testing.T) {
	dir := t.TempDir()
	stereo := writePCMWAV(t, dir, "s.wav", 8000, 2, 3, 16)
	empty := writePCMWAV(t, dir, "e.wav", 8000, 2, 0, 16)
	junk := filepath.Join(dir, "junk.wav")
	if err := os.WriteFile(junk, []byte("this is not a wav file at all, not even close"), 0o644); err != nil {
		t.Fatal(err)
	}
	missing := filepath.Join(dir, "missing.wav")

	cfgRate := config{}
	cfgRate.wav.sampleRate = 16000
	cfgCh := config{}
	cfgCh.wav.channels = 1
	nilFactory := func(tensortypes.DataType, types.Shape) tensor.Tensor { return nil }

	cases := []struct {
		name    string
		path    string
		cfg     config
		factory func(tensortypes.DataType, types.Shape) tensor.Tensor
		want    string
	}{
		{"missing file", missing, config{}, nil, "failed to open WAV file: " + missing},
		{"not a wav", junk, config{}, nil, "failed to read WAV format info"},
		{"sample rate mismatch", stereo, cfgRate, nil, "sample rate mismatch: file has 8000 Hz, expected 16000 Hz (resampling not supported)"},
		{"channel mismatch", stereo, cfgCh, nil, "channel count mismatch: file has 2 channels, expected 1"},
		{"no audio data", empty, config{}, nil, "WAV file contains no audio data"},
		{"factory returns nil", stereo, config{}, nilFactory, "failed to create tensor"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			u := NewUnmarshaller()
			got, err := u.readSingleWAV(tc.path, tc.cfg, tensortypes.DT_UNKNOWN, tc.factory)
			requireErrText(t, err, tc.want)
			if got != nil {
				t.Errorf("tensor returned with an error: %v", got)
			}
			if s := u.Health(); s["frames"] != int64(0) {
				t.Errorf("stats counted a failed read: %v", s)
			}
		})
	}

	u := NewUnmarshaller()
	_, _ = u.readSingleWAV(stereo, cfgRate, tensortypes.DT_UNKNOWN, nil)
	if u.lastSampleRate != 8000 || u.lastChannels != 2 || u.lastDataType != tensortypes.INT16 {
		t.Errorf("after a rate mismatch: last = %d Hz, %d ch, %v; want 8000, 2, INT16", u.lastSampleRate, u.lastChannels, u.lastDataType)
	}
}
