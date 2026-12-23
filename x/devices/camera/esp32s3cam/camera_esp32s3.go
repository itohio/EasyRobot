//go:build esp32s3

package esp32s3cam

import (
	"machine"
	"time"

	"github.com/itohio/EasyRobot/x/devices/camera"
)

// Pins are the ESP32-S3 GPIOs of an 8-bit DVP camera. Any GPIO works: the
// data and sync lines go through the GPIO matrix into LCD_CAM. The GDMA
// channel is not a pin: the program claims one and hands it in (Deps.RX).
type Pins struct {
	D                 [8]machine.Pin // D0…D7 (sensor Y2…Y9)
	PCLK, VSYNC, HREF machine.Pin    // from the sensor
	XCLK              machine.Pin    // sensor clock, driven by an LEDC PWM
	SDA, SCL          machine.Pin    // SCCB
	// I2C is the SCCB master (nil = machine.I2C0).
	I2C *machine.I2C
	// XCLKTimer is the LEDC timer for XCLK (nil = machine.PWM0).
	XCLKTimer *machine.LEDCPWM
}

const (
	// xclkSettle is how long powerUp waits after XCLK and SCCB are up before the first SCCB access.
	xclkSettle = 20 * time.Millisecond
	// vsyncProbe is how long Open watches VSYNC to find its pulse level and to see that the sensor is streaming; no pulse in that time is ErrTimeout.
	vsyncProbe = 400 * time.Millisecond

	// The OmniVision SYSTEM_CTROL0 register (0x3008) and the value that puts an OV3660 or OV5640 into software power-down (bit 6; bit 1 keeps the
	// reset value), written by powerDown.
	sensorSystemCtrl0       = 0x3008
	sensorSoftwarePowerDown = 0x42
	sccbHz                  = 100_000
)

func (p Pins) i2c() *machine.I2C {
	if p.I2C == nil {
		return machine.I2C0
	}
	return p.I2C
}

// New makes a camera on pins with the devices it is handed (Deps). It touches nothing: Identify and Open do. The sensor has no power or reset pin
// on the supported boards, so it is already running.
func New(pins Pins, d Deps) *Camera {
	return newCamera(&lcdcam{pins: pins}, d)
}

var _ camera.Backend = (*Camera)(nil)
