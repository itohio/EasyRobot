// Package esp32s3cam is the camera backend of the ESP32-S3: an 8-bit DVP
// sensor through the LCD_CAM peripheral in camera mode into one GDMA receive
// channel, polled, with frames in internal RAM or in PSRAM (CacheSync). It
// implements x/devices/camera.Backend as the K210's k210dvp does; the sensor
// device is x/devices/camera/sensor/ov3660 and the PSRAM driver
// x/devices/esp32s3/psram.
//
// Sensors: only the OV3660 (x/devices/camera/sensor/ov3660). The OV2640 driver exists in x/devices/camera/sensor/ov2640 but Open does not use it:
// there is no OV2640 board here to bring it up on, so an OV2640 Sense gets camera.ErrNoDevice from Open; Identify still reads its id. Adding one
// is a new case in Open's switch on the sensor model.
//
// Quality is not a camera.Config field: after Open, set the JPEG quality through the sensor device,
// camera.Device().(*ov3660.Sensor).SetQuality; frames before that use the sensor's default (12).
//
// The backend itself (Open, Identify, Camera, Pins) builds for the esp32s3
// target only. The descriptor, end-of-frame and JPEG decisions (capture_logic.go,
// jpeg.go) are plain Go and are tested on the host.
//
// The receive channel is the board's choice (Pins.DMA, 1 to 4). Channel 0 is TinyGo's I2S's, hard-coded in its code, so Open refuses it
// (I2SChannel, ErrPins): the camera and the audio port can run together.
//
// # Deviations from TinyGo's API
//
// The sensor's SCCB bus is machine.I2C and its clock a machine LEDC PWM. Everything else is a direct register write, because TinyGo 0.43.0 has
// no API for it (checked against /src/machine of 0.43.0). Each is outside TinyGo's interfaces; a TinyGo change can break one silently, and the
// host tests pin the decisions the code makes (descriptor chains, end-of-frame, channel choice), not the register values.
//   - LCD_CAM, camera mode: esp.LCD_CAM CAM_CTRL, CAM_CTRL1, CAM_RGB_YUV and LC_DMA_INT_CLR, and the peripheral's clock enable and reset in
//     esp.SYSTEM PERIP_CLK_EN1 / PERIP_RST_EN1. TinyGo has no LCD_CAM support. Touches: the whole LCD_CAM block.
//   - One GDMA receive channel, Pins.DMA (1 to 4): esp.DMA IN_CONF0, IN_CONF1, IN_INT_*, IN_LINK and IN_PERI_SEL of that channel (channels are
//     gdmaChannelStride apart), plus the GDMA clock enable and reset (SYSTEM PERIP_CLK_EN1 DMA bit, DMA MISC_CONF). TinyGo exports no GDMA API;
//     its I2S uses channel 0 internally (machine_esp32xx_i2s.go:15), which is why Open refuses it (I2SChannel). Touches: that channel and the
//     controller's clock. Not checked: another user of the controller that TinyGo does not know of.
//   - GPIO matrix inputs: GPIO.FUNCn_IN_SEL_CFG for the signals sigCamData0..sigCamVSync, to route the camera pins into LCD_CAM. TinyGo's routing
//     (Pin.configure(config, signal), machine_esp32s3.go:164) is unexported. Touches: one input-select register per camera signal.
//   - The cache maintenance around PSRAM buffers is the psram package's (CacheSync), under its own list.
package esp32s3cam
