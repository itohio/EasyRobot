package esp32s3cam

import "errors"

// rxChannels is the number of GDMA receive channels of the ESP32-S3: IN_CONF0_CH0 to IN_CONF0_CH4 in TinyGo's device/esp (esp32s3.go).
const rxChannels = 5

// ErrPins is returned by Open for a pin set it cannot use: a GDMA channel above 4.
var ErrPins = errors.New("camera: pin set invalid (GDMA channel must be 0-4)")

// checkChannel accepts a GDMA receive channel the camera may use.
func checkChannel(n uint8) error {
	if n >= rxChannels {
		return ErrPins
	}
	return nil
}
