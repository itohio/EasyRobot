package sensor

import newsensor "github.com/itohio/EasyRobot/x/devices/camera/sensor"

// This package now lives in x/devices/camera/sensor. These are the names
// it has always had, kept so that the code that imports the old path builds
// unchanged; the types and the error sentinel are the same types and values; the Resolution variables (QQVGA, QVGA, VGA) are copies, so
// assigning to one through either path does not change the other.

type (
	// Format is x/devices/camera/sensor.Format, the pixel format a sensor is asked to produce, a uint8.
	Format = newsensor.Format
	// Resolution is x/devices/camera/sensor.Resolution, an image size in pixels, W by H.
	Resolution = newsensor.Resolution
	// Mode is x/devices/camera/sensor.Mode, what a sensor is configured to output: a Resolution, a Format, Crop (a centred
	// window at 1:1 instead of scaling) and TestPattern (colour bars).
	Mode = newsensor.Mode
	// Bus is x/devices/camera/sensor.Bus, an SCCB master with 8-bit register calls (OV7740, OV2640) and 16-bit register
	// calls (OV3660, OV5640); dev is the 7-bit device address.
	Bus = newsensor.Bus
	// Sensor is x/devices/camera/sensor.Sensor, a configured sensor device bound to a Bus: Name, and Init, which
	// soft-resets and configures it for a Mode.
	Sensor = newsensor.Sensor
	// Controls is x/devices/camera/sensor.Controls, a sensor's exposure, gain and white-balance settings: manual values
	// apply on write where the matching Auto flag is false; read-back returns the values in use, including those the auto
	// loops chose.
	Controls = newsensor.Controls
	// Controller is x/devices/camera/sensor.Controller, implemented by sensor devices that expose Controls: SetControls
	// and ReadControls.
	Controller = newsensor.Controller
	// Model is x/devices/camera/sensor.Model, a sensor model, a uint8 whose values equal the sensor ids of the camera
	// frame format.
	Model = newsensor.Model
	// ID is x/devices/camera/sensor.ID, what Identify read from a sensor: its Model, the 7-bit SCCB address that answered,
	// and the product id bytes PID and VER.
	ID = newsensor.ID
)

const (
	// Y8 is x/devices/camera/sensor.Y8, the Format of 8-bit luma only.
	Y8 = newsensor.Y8
	// RGB565 is x/devices/camera/sensor.RGB565, the Format of 16 bits per pixel, 5-6-5 RGB.
	RGB565 = newsensor.RGB565
	// YUV422 is x/devices/camera/sensor.YUV422, the Format of 16 bits per pixel in YUYV byte order.
	YUV422 = newsensor.YUV422
	// JPEG is x/devices/camera/sensor.JPEG, the Format of a JPEG stream compressed by the sensor (OV2640, OV3660, OV5640);
	// the frame length varies.
	JPEG = newsensor.JPEG
	// RGB888Planar is x/devices/camera/sensor.RGB888Planar, the capture-side Format that writes three 8-bit planes, R then
	// G then B, from the sensor's RGB565.
	RGB888Planar = newsensor.RGB888Planar
	// Unknown is x/devices/camera/sensor.Unknown, the zero Model: no sensor identified.
	Unknown = newsensor.Unknown
	// OV7740 is x/devices/camera/sensor.OV7740, the Model of the OmniVision OV7740.
	OV7740 = newsensor.OV7740
	// OV2640 is x/devices/camera/sensor.OV2640, the Model of the OmniVision OV2640.
	OV2640 = newsensor.OV2640
	// OV3660 is x/devices/camera/sensor.OV3660, the Model of the OmniVision OV3660.
	OV3660 = newsensor.OV3660
	// OV5640 is x/devices/camera/sensor.OV5640, the Model of the OmniVision OV5640.
	OV5640 = newsensor.OV5640
)

var (
	// ErrNotFound is x/devices/camera/sensor.ErrNotFound, returned by Identify when no known sensor answered at any probed
	// address.
	ErrNotFound = newsensor.ErrNotFound
	// QQVGA is x/devices/camera/sensor.QQVGA, a variable holding the 160×120 Resolution. It is a copy of the value, so
	// assigning to it does not change QQVGA in x/devices/camera/sensor.
	QQVGA = newsensor.QQVGA
	// QVGA is x/devices/camera/sensor.QVGA, a variable holding the 320×240 Resolution. It is a copy of the value, so
	// assigning to it does not change QVGA in x/devices/camera/sensor.
	QVGA = newsensor.QVGA
	// VGA is x/devices/camera/sensor.VGA, a variable holding the 640×480 Resolution. It is a copy of the value, so
	// assigning to it does not change VGA in x/devices/camera/sensor.
	VGA = newsensor.VGA
)

// Identify is sensor.Identify.
func Identify(bus Bus) (ID, error) { return newsensor.Identify(bus) }
