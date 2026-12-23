package esp32s3cam

import "github.com/itohio/EasyRobot/x/devices"

// checkOpen refuses a use of the camera after Close. The sentinel is returned as it is: wrapping it with fmt.Errorf would link fmt (about 28 KB
// of flash on the ESP32-S3 builds).
func checkOpen(closed bool) error {
	if closed {
		return devices.ErrInvalidState
	}
	return nil
}

// checkIdentify refuses Identify while a Camera is open: it would restart XCLK and reconfigure the I2C bus the Camera is using.
func checkIdentify(cameraOpen bool) error {
	if cameraOpen {
		return devices.ErrInvalidState
	}
	return nil
}
