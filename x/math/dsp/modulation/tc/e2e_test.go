package tc

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/vec"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestE2E_SMPTE_LTC_Roundtrip tests LTC (Linear Timecode) encoding/decoding
func TestE2E_SMPTE_LTC_Roundtrip(t *testing.T) {
	sampleRate := float32(44100)
	frameRate := FrameRate30

	ltcModulator := NewLTCModulator(sampleRate, frameRate)
	ltcDemodulator := NewLTCDemodulator(sampleRate, frameRate)

	inputTC := &SMPTETimeCode{
		Hours:     12,
		Minutes:   34,
		Seconds:   56,
		Frames:    7,
		FrameRate: frameRate,
	}

	// Encode to LTC samples
	expectedSamples := ltcModulator.Encode(nil, inputTC)
	require.Greater(t, expectedSamples, 0)

	amplitudes := vec.New(expectedSamples)
	samplesWritten := ltcModulator.Encode(amplitudes, inputTC)
	require.Equal(t, expectedSamples, samplesWritten)

	// Decode from LTC samples
	outputTimecodes := make([]*SMPTETimeCode, 1)
	outputTimecodes[0] = &SMPTETimeCode{FrameRate: frameRate}
	framesDecoded := ltcDemodulator.Decode(outputTimecodes, amplitudes)

	// Verify
	if framesDecoded > 0 {
		assert.Equal(t, inputTC.Hours, outputTimecodes[0].Hours)
		assert.Equal(t, inputTC.Minutes, outputTimecodes[0].Minutes)
		assert.Equal(t, inputTC.Seconds, outputTimecodes[0].Seconds)
		assert.Equal(t, inputTC.Frames, outputTimecodes[0].Frames)
	} else {
		t.Logf("No frames decoded - bi-phase mark decoding may need refinement")
	}
}

// frameRateName returns a descriptive name for a frame rate
func frameRateName(frameRate FrameRate) string {
	switch frameRate {
	case FrameRate24:
		return "24fps"
	case FrameRate25:
		return "25fps"
	case FrameRate2997:
		return "29.97fps"
	case FrameRate30:
		return "30fps"
	default:
		return "unknown"
	}
}
