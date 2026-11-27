package sensor

import newsensor "github.com/itohio/EasyRobot/x/devices/camera/sensor"

// This package now lives in x/devices/camera/sensor. These are the names
// it has always had, kept so that the code that imports the old path builds
// unchanged; the types and the error sentinel are the same types and values; the Resolution variables (QQVGA, QVGA, VGA) are copies, so
// assigning to one through either path does not change the other.

type (
	Format     = newsensor.Format
	Resolution = newsensor.Resolution
	Mode       = newsensor.Mode
	Bus        = newsensor.Bus
	Sensor     = newsensor.Sensor
	Controls   = newsensor.Controls
	Controller = newsensor.Controller
	Model      = newsensor.Model
	ID         = newsensor.ID
)

const (
	Y8           = newsensor.Y8
	RGB565       = newsensor.RGB565
	YUV422       = newsensor.YUV422
	JPEG         = newsensor.JPEG
	RGB888Planar = newsensor.RGB888Planar
	Unknown      = newsensor.Unknown
	OV7740       = newsensor.OV7740
	OV2640       = newsensor.OV2640
	OV3660       = newsensor.OV3660
	OV5640       = newsensor.OV5640
)

var (
	ErrNotFound = newsensor.ErrNotFound
	QQVGA       = newsensor.QQVGA
	QVGA        = newsensor.QVGA
	VGA         = newsensor.VGA
)

// Identify is sensor.Identify.
func Identify(bus Bus) (ID, error) { return newsensor.Identify(bus) }
