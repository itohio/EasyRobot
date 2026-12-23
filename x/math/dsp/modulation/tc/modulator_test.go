package tc

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/vec"
	"github.com/stretchr/testify/assert"
)

func TestLTCModulator_Encode(t *testing.T) {
	sampleRate := float32(44100)
	frameRate := FrameRate30
	ltcModulator := NewLTCModulator(sampleRate, frameRate)

	tc := &SMPTETimeCode{
		Hours:     12,
		Minutes:   34,
		Seconds:   56,
		Frames:    7,
		FrameRate: frameRate,
	}

	// Calculate expected samples
	expectedSamples := ltcModulator.Encode(nil, tc)
	assert.Greater(t, expectedSamples, 0)

	// Encode to samples
	amplitudes := vec.New(expectedSamples)
	samplesWritten := ltcModulator.Encode(amplitudes, tc)
	assert.Equal(t, expectedSamples, samplesWritten)
	assert.Greater(t, samplesWritten, 0)
}
