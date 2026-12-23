package esp32s3cam

import "errors"

// rxChannels is the number of GDMA receive channels of the ESP32-S3: IN_CONF0_CH0 to IN_CONF0_CH4 in TinyGo's device/esp (esp32s3.go).
const rxChannels = 5

// I2SChannel is the GDMA channel TinyGo's I2S takes for itself, for both directions: "GDMA channel 0 plays or fills" its ring
// (machine_esp32xx_i2s.go:15) and its registers are the channel-0 ones (machine_esp32s3_i2s.go:31-34, OUT_*_CH0). It is hard-coded there, so
// the camera, which is handed its channel in Pins.DMA, must never be given this one while audio may run: two users of one channel corrupt
// both. A board file picks a channel from 1 to 4 (xiaosense uses 1).
const I2SChannel = 0

// ErrPins is returned by Open for a pin set it cannot use: a GDMA channel that does not exist (above 4) or that TinyGo's I2S owns (I2SChannel).
var ErrPins = errors.New("camera: pin set invalid (GDMA channel must be 1-4: 0 is TinyGo's I2S)")

// checkChannel accepts a GDMA receive channel the camera may use: one of the five, but not I2SChannel.
func checkChannel(n uint8) error {
	if n >= rxChannels || n == I2SChannel {
		return ErrPins
	}
	return nil
}
