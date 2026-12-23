// Package esp32s3cam is the camera backend of the ESP32-S3: an 8-bit DVP
// sensor through the LCD_CAM peripheral in camera mode into one GDMA receive
// channel, polled, with frames in internal RAM or in PSRAM (CacheSync). It
// implements x/devices/camera.Backend as the K210's k210dvp does; the sensor
// device is x/devices/camera/sensor/ov3660 and the PSRAM driver
// x/devices/esp32s3/psram.
//
// Three devices meet here, and this package owns one of them. The program claims a GDMA receive channel from x/devices/esp32s3/gdma (gdma.Chip,
// which keeps channel 0 for TinyGo's I2S), may bring up the PSRAM (x/devices/esp32s3/psram, a Device that is also the CacheSync), and hands both
// to New in Deps; the camera configures neither. It sees the channel only through RXChannel and the memory only through CacheSync, so both are
// replaceable in a test (camera_test.go runs the whole of Open and Capture over fakes).
//
//	ch, _ := gdma.Chip.Claim()
//	rx, _ := gdma.Chip.RX(ch)
//	cam := esp32s3cam.New(pins, esp32s3cam.Deps{RX: rx, Mem: psramDevice})
//	err := cam.Open(cfg) // Identify(cfg) reads the sensor id first, if wanted; both need the camera idle
//
// Sensors: the table in Deps.Sensors, by default the OV3660 alone (x/devices/camera/sensor/ov3660). The OV2640 driver exists in
// x/devices/camera/sensor/ov2640 but has no row: there is no OV2640 board here to bring it up on, so an OV2640 Sense gets camera.ErrNoDevice from
// Open; Identify still reads its id. A sensor is added by a SensorDriver row, not by editing Open.
//
// Quality is not a camera.Config field: after Open, set the JPEG quality through the sensor device,
// camera.Device().(*ov3660.Sensor).SetQuality; frames before that use the sensor's default (12).
//
// The state is idle or open: Identify and Open need idle, Capture, SetControls and ReadControls need open, Close returns to idle (a camera can be
// opened again). A call in the wrong state returns devices.ErrInvalidState and touches nothing.
//
// The pins and the hardware side (New, lcdcam) build for the esp32s3 target only; the camera itself (Open, Capture, Close, the descriptor, end-of-frame
// and JPEG decisions) is plain Go and is tested on the host.
//
// # Deviations from TinyGo's API
//
// The sensor's SCCB bus is machine.I2C and its clock a machine LEDC PWM. Everything else is a direct register write, because TinyGo 0.43.0 has
// no API for it (checked against /src/machine of 0.43.0). Each is outside TinyGo's interfaces; a TinyGo change can break one silently, and the
// host tests pin the decisions the code makes (end-of-frame, JPEG framing, the order of a capture), not the register values.
//   - LCD_CAM, camera mode: esp.LCD_CAM CAM_CTRL, CAM_CTRL1, CAM_RGB_YUV and LC_DMA_INT_CLR, and the peripheral's clock enable and reset in
//     esp.SYSTEM PERIP_CLK_EN1 / PERIP_RST_EN1. TinyGo has no LCD_CAM support. Touches: the whole LCD_CAM block.
//   - No GDMA register: the receive channel is x/devices/esp32s3/gdma's (RXChannel); scripts/check-dma-owner.sh and this package's test fail on one.
//   - GPIO matrix inputs: GPIO.FUNCn_IN_SEL_CFG for the signals sigCamData0..sigCamVSync, to route the camera pins into LCD_CAM. TinyGo's routing
//     (Pin.configure(config, signal), machine_esp32s3.go:164) is unexported. Touches: one input-select register per camera signal.
//   - The cache maintenance around PSRAM buffers is the psram package's (CacheSync), under its own list.
package esp32s3cam
