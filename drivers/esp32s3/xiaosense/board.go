//go:build xiao_esp32s3

// Package xiaosense holds the pin map of the Seeed Studio XIAO ESP32-S3
// Sense: the XIAO ESP32-S3 with its camera/microSD expansion board (OV3660
// on the units here; OV2640 on earlier ones).
//
// Only the OV3660 is supported. esp32s3cam.Open has a driver for it alone; the OV2640 driver exists (x/devices/camera/sensor/ov2640) but is not
// wired into Open, and there is no board with that sensor here to bring it up on. A Sense with an OV2640 gets camera.ErrNoDevice from Open (and
// the sensor's id from esp32s3cam.Identify, which does not need a driver).
package xiaosense

import (
	"machine"

	"github.com/itohio/EasyRobot/x/devices/camera/esp32s3cam"
)

// CameraPins are the expansion board's DVP camera pins (Seeed wiki; verified
// by the E2 sensor-id read and the E3 frame, ER-ESP32CAM evidence, outside
// the repo). SCCB is on I2C0, XCLK on LEDC timer 0, capture on GDMA channel 1
// (channel 0 is left to other drivers).
var CameraPins = esp32s3cam.Pins{
	D:     [8]machine.Pin{machine.GPIO15, machine.GPIO17, machine.GPIO18, machine.GPIO16, machine.GPIO14, machine.GPIO12, machine.GPIO11, machine.GPIO48},
	PCLK:  machine.GPIO13,
	VSYNC: machine.GPIO38,
	HREF:  machine.GPIO47,
	XCLK:  machine.GPIO10,
	SDA:   machine.GPIO40,
	SCL:   machine.GPIO39,
	DMA:   1,
}

// microSD slot (SPI; CS is shared with the user LED's GPIO21).
const (
	SDSCK  = machine.GPIO7
	SDMISO = machine.GPIO8
	SDMOSI = machine.GPIO9
	SDCS   = machine.GPIO21
)
