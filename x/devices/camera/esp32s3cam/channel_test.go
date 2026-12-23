package esp32s3cam

import (
	"errors"
	"testing"
)

// TinyGo's I2S owns GDMA channel 0 (machine_esp32xx_i2s.go:15, machine_esp32s3_i2s.go:31-34: OUT_*_CH0), so the camera must not take it:
// a board running both would corrupt the audio and the frames. The ESP32-S3 has receive channels 0 to 4.
func TestCameraRefusesTheChannelTinyGosI2SOwnsAndOnesThatDoNotExist(t *testing.T) {
	for _, tc := range []struct {
		n  uint8
		ok bool
	}{
		{0, false}, // TinyGo's I2S
		{1, true}, {2, true}, {3, true}, {4, true},
		{5, false}, {255, false}, // there are five
	} {
		err := checkChannel(tc.n)
		if tc.ok && err != nil {
			t.Errorf("channel %d: %v, want accepted", tc.n, err)
		}
		if !tc.ok && !errors.Is(err, ErrPins) {
			t.Errorf("channel %d: %v, want ErrPins", tc.n, err)
		}
	}
}
