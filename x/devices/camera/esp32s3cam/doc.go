// Package esp32s3cam is the camera backend of the ESP32-S3: an 8-bit DVP
// sensor through the LCD_CAM peripheral in camera mode into one GDMA receive
// channel, polled, with frames in internal RAM or in PSRAM (CacheSync). It
// implements x/devices/camera.Backend as the K210's k210dvp does; the sensor
// device is x/devices/camera/sensor/ov3660 and the PSRAM driver
// x/devices/esp32s3/psram.
//
// The backend itself (Open, Identify, Camera, Pins) builds for the esp32s3
// target only. The descriptor, end-of-frame and JPEG decisions (capture_logic.go,
// jpeg.go) are plain Go and are tested on the host.
//
// The receive channel is the board's choice (Pins.DMA, 1 to 4). Channel 0 is TinyGo's I2S's, hard-coded in its code, so Open refuses it
// (I2SChannel, ErrPins): the camera and the audio port can run together.
//
// It sets LCD_CAM, GDMA and GPIO-matrix registers directly, because TinyGo
// 0.43 has no API for them; the sensor's SCCB bus is machine.I2C and its
// clock an LEDC PWM.
package esp32s3cam
