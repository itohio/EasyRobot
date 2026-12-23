//go:build !esp32s3

package esp32s3cam

import (
	"time"

	"github.com/itohio/EasyRobot/x/devices/camera"
	"github.com/itohio/EasyRobot/x/devices/camera/sensor"
	"github.com/itohio/EasyRobot/x/devices/esp32s3/gdma"
)

// The red commit's host-only stand-in for the camera of ER-S3SPLIT-D3: the types and signatures the tests use, every method a stub. The green commit
// deletes this file and adds the real, build-tag-free camera.

type RXChannel interface {
	Attach(p gdma.Peripheral)
	Start(d []gdma.Desc, m gdma.Mem) error
	Status() gdma.Status
	EOFDesc() uint32
	Stop()
	Detach()
}

type SensorDriver struct {
	Model     sensor.Model
	Supported func(sensor.Mode) bool
	New       func(bus sensor.Bus, xclkHz uint32) sensor.Sensor
}

type Deps struct {
	RX      RXChannel
	Mem     CacheSync
	Sensors []SensorDriver
}

type hardware interface {
	powerUp(cfg camera.Config) error
	sccb() sensor.Bus
	powerDown(id sensor.ID)
	setup() error
	probe() bool
	waitFrameStart(deadline time.Time) bool
	prepare()
	start()
	stop()
	dmaCapable(b []byte) bool
}

type Camera struct{ sensors []SensorDriver }

func newCamera(hw hardware, d Deps) *Camera                     { return &Camera{sensors: d.Sensors} }
func (c *Camera) Identify(cfg camera.Config) (sensor.ID, error) { return sensor.ID{}, nil }
func (c *Camera) Open(cfg camera.Config) error                  { return nil }
func (c *Camera) Capture(buf []byte) (camera.Frame, error)      { return camera.Frame{}, nil }
func (c *Camera) Close() error                                  { return nil }
func (c *Camera) Sensor() sensor.ID                             { return sensor.ID{} }
func (c *Camera) Device() sensor.Sensor                         { return nil }
