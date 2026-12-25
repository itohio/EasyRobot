// Package adns3080 provides the ADNS3080 optical mouse sensor device.
//
// Datasheet: https://www.analog.com/media/en/technical-documentation/data-sheets/ADNS3080.pdf
//
// The register addresses and the Motion_Burst byte order are those of the Avago ADNS-3080 data sheet AV02-0366EN
// (3 Dec 2009, https://s3.amazonaws.com/snapeda/datasheet/ADNS-3080_Avago.pdf): the register table on p. 23, the burst
// on p. 18 and p. 38.
package adns3080

import (
	"time"

	"github.com/itohio/EasyRobot/x/devices"
)

const (
	// Image dimensions
	PixelsX = 30
	// PixelsY is the height of the sensor image in pixels, 30; Device.FrameCapture needs PixelsX*PixelsY bytes.
	PixelsY = 30

	// Register addresses
	ProductID = 0x00
	// RevisionID is the address (0x01) of the revision ID register. Nothing in this package uses it.
	RevisionID = 0x01
	// Motion is the address (0x02) of the motion register; ReadMotion reads its value as the first byte of a motion burst,
	// not by this address.
	Motion = 0x02
	// DeltaX is the address (0x03) of the X movement register; ReadMotion reads it as the second byte of a motion burst,
	// not by this address.
	DeltaX = 0x03
	// DeltaY is the address (0x04) of the Y movement register; ReadMotion reads it as the third byte of a motion burst,
	// not by this address.
	DeltaY = 0x04
	// SQUAL is the address (0x05) of the surface quality register; ReadMotion reads it as the fourth byte of a motion
	// burst, not by this address.
	SQUAL = 0x05
	// PixelSum is the address (0x06) of the pixel sum register. Nothing in this package uses it.
	PixelSum = 0x06
	// MaximumPixel is the address (0x07) of the maximum pixel register. Nothing in this package uses it.
	MaximumPixel = 0x07
	// ConfigurationBits is the address (0x0A) of the configuration register; Reset and Configure write 0x19 to it.
	ConfigurationBits = 0x0A
	// ExtendedConfig is the address (0x0B) of the extended configuration register. Nothing in this package uses it.
	ExtendedConfig = 0x0B
	// DataOutLower is the address (0x0C) of the data-out low byte register. Nothing in this package uses it.
	DataOutLower = 0x0C
	// DataOutUpper is the address (0x0D) of the data-out high byte register. Nothing in this package uses it.
	DataOutUpper = 0x0D
	// ShutterLower is the address (0x0E) of the shutter low byte register. Nothing in this package uses it.
	ShutterLower = 0x0E
	// ShutterUpper is the address (0x0F) of the shutter high byte register. Nothing in this package uses it.
	ShutterUpper = 0x0F
	// FramePeriodLower is the address (0x10) of the frame period low byte register. Nothing in this package uses it.
	FramePeriodLower = 0x10
	// FramePeriodUpper is the address (0x11) of the frame period high byte register. Nothing in this package uses it.
	FramePeriodUpper = 0x11
	// MotionClear is the address (0x12) of the motion clear register. Nothing in this package uses it.
	MotionClear = 0x12
	// FrameCapture is the address (0x13) of the frame capture register; Device.FrameCapture writes 0x83 to it to start a
	// capture. The constant and the method share the name, in different scopes.
	FrameCapture = 0x13
	// SROMEnable is the address (0x14) of the SROM enable register. Nothing in this package uses it.
	SROMEnable = 0x14
	// FramePeriodMaxBoundLower is the address (0x19) of the frame period maximum bound low byte register. Nothing in this
	// package uses it.
	FramePeriodMaxBoundLower = 0x19
	// FramePeriodMaxBoundUpper is the address (0x1A) of the frame period maximum bound high byte register. Nothing in this
	// package uses it.
	FramePeriodMaxBoundUpper = 0x1A
	// FramePeriodMinBoundLower is the address (0x1B) of the frame period minimum bound low byte register. Nothing in this
	// package uses it.
	FramePeriodMinBoundLower = 0x1B
	// FramePeriodMinBoundUpper is the address (0x1C) of the frame period minimum bound high byte register. Nothing in this
	// package uses it.
	FramePeriodMinBoundUpper = 0x1C
	// ShutterMaxBoundLower is the address (0x1D) of the shutter maximum bound low byte register. Nothing in this package
	// uses it.
	ShutterMaxBoundLower = 0x1D
	// ShutterMaxBoundUpper is the address (0x1E) of the shutter maximum bound high byte register. Nothing in this package
	// uses it.
	ShutterMaxBoundUpper = 0x1E
	// SROMID is the address (0x1F) of the SROM ID register. Nothing in this package uses it.
	SROMID = 0x1F
	// Observation is the address (0x3D) of the observation register. Nothing in this package uses it.
	Observation = 0x3D
	// InverseProductID is the address (0x3F) of the inverse product ID register. Nothing in this package uses it.
	InverseProductID = 0x3F
	// PixelBurst is the address (0x40) of the pixel burst register; Device.FrameCapture sends it as the first byte of a
	// transfer and then clocks out the pixels.
	PixelBurst = 0x40
	// MotionBurst is the address (0x50) of the motion burst register; Device.ReadMotion sends it as the first byte of a
	// transfer and then clocks out seven bytes.
	MotionBurst = 0x50
	// SROMLoad is the address (0x60) of the SROM load register. Nothing in this package uses it.
	SROMLoad = 0x60

	// Expected product ID
	ProductIDValue = 0x17
)

// MotionData contains motion information from the sensor.
type MotionData struct {
	Motion   uint8
	DeltaX   int8
	DeltaY   int8
	SQUAL    uint8
	Shutter  uint16
	MaxPixel uint8
}

// Device wraps an SPI connection to an ADNS3080 device.
type Device struct {
	// Delay waits for the given time at least. New sets it to time.Sleep; a test or a firmware without a scheduler
	// replaces it (the convention of the other devices, e.g. uc8179.Device.Delay).
	Delay func(time.Duration)

	bus         devices.SPI
	csPin       devices.Pin
	resetPin    devices.Pin
	initialized bool
}

// New creates a new ADNS3080 connection.
// The bus can be either a TinyGo machine.SPI (wrapped with devices.NewSPI)
// or a Linux SPI bus (created with devices.NewSPI).
// The pins can be either TinyGo machine.Pin (wrapped with devices.NewPin)
// or Linux GPIO pins (created with devices.NewPin).
func New(bus devices.SPI, csPin, resetPin devices.Pin) *Device {
	return &Device{
		Delay:    time.Sleep,
		bus:      bus,
		csPin:    csPin,
		resetPin: resetPin,
	}
}

// Configure initializes the device. The SPI bus must already be configured.
// Note: Pin configuration must be done separately before calling this function.
func (d *Device) Configure(init bool) error {
	// Set CS pin high
	d.csPin.High()

	// Configure reset pin if provided
	if d.resetPin != nil {
		d.resetPin.High()
	}

	if !init {
		return nil
	}

	// Reset device
	if err := d.Reset(); err != nil {
		return err
	}

	// Verify product ID
	pid, err := d.Read8(ProductID)
	if err != nil {
		return err
	}
	if pid != ProductIDValue {
		d.initialized = false
		return devices.ErrInvalidResponse
	}

	// Enable sensitive mode
	if err := d.Write8(ConfigurationBits|0x80, 0x19); err != nil {
		return err
	}

	d.initialized = true
	return nil
}

// Reset resets the device.
func (d *Device) Reset() error {
	if d.resetPin != nil {
		d.resetPin.Low()
		d.Delay(100 * time.Microsecond)
		d.resetPin.High()
		d.Delay(10 * time.Millisecond)
	}

	// Write configuration
	if err := d.Write8(ConfigurationBits, 0x19); err != nil {
		return err
	}

	return nil
}

// ReadMotion sends the motion burst command and reads seven bytes: motion, delta X, delta Y, SQUAL, the shutter high
// byte, the shutter low byte and the maximum pixel, in that order (the order of the Motion_Burst register, data sheet
// p. 18). It returns devices.ErrInvalidState before Configure(true) succeeded.
func (d *Device) ReadMotion() (*MotionData, error) {
	if !d.initialized {
		return nil, devices.ErrInvalidState
	}

	var data MotionData
	buf := make([]byte, 7) // motion, dx, dy, squal, shutter_h, shutter_l, max pixel

	d.csPin.Low()
	// Send motion burst command
	if _, err := d.bus.Transfer(MotionBurst); err != nil {
		d.csPin.High()
		return nil, err
	}

	// Read 7 bytes
	for i := range buf {
		b, err := d.bus.Transfer(0xFF)
		if err != nil {
			d.csPin.High()
			return nil, err
		}
		buf[i] = b
	}
	d.csPin.High()

	data.Motion = buf[0]
	data.DeltaX = int8(buf[1])
	data.DeltaY = int8(buf[2])
	data.SQUAL = buf[3]
	data.Shutter = uint16(buf[4])<<8 | uint16(buf[5])
	data.MaxPixel = buf[6]

	return &data, nil
}

// FrameCapture captures a full frame (30x30 pixels).
// The data array must be at least PixelsX * PixelsY bytes.
func (d *Device) FrameCapture(data []byte) (int, error) {
	if !d.initialized {
		return 0, devices.ErrInvalidState
	}

	if len(data) < PixelsX*PixelsY {
		return 0, devices.ErrInvalidSize
	}

	// Start frame capture
	if err := d.Write8(FrameCapture|0x80, 0x83); err != nil {
		return 0, err
	}

	d.csPin.Low()
	d.Delay(50 * time.Microsecond)

	// Send pixel burst command
	if _, err := d.bus.Transfer(PixelBurst); err != nil {
		d.csPin.High()
		return 0, err
	}

	d.Delay(50 * time.Microsecond)

	started := false
	timeout := 0
	count := 0

	for count < PixelsX*PixelsY {
		pix, err := d.bus.Transfer(0xFF)
		if err != nil {
			d.csPin.High()
			return 0, err
		}
		d.Delay(10 * time.Microsecond)

		if !started {
			if (pix & 0x40) != 0 {
				started = true
			} else {
				timeout++
				if timeout >= 100 {
					d.csPin.High()
					return 0, devices.ErrTimeout
				}
				continue
			}
		}

		if started {
			data[count] = (pix & 0x3F) << 2 // Scale to 8-bit grayscale
			count++
		}
	}

	d.csPin.High()
	d.Delay(14 * time.Microsecond)

	return PixelsX * PixelsY, nil
}

// Read8 reads an 8-bit register: it sends the address, waits 20 µs, and returns the byte the sensor answers to a dummy
// byte. A bus error is returned with 0.
func (d *Device) Read8(reg uint8) (uint8, error) {
	d.csPin.Low()
	defer d.csPin.High()

	// Read: send register address with read bit, then read value
	if _, err := d.bus.Transfer(reg & 0x7F); err != nil {
		return 0, err
	}
	d.Delay(20 * time.Microsecond)
	return d.bus.Transfer(0xFF)
}

// Write8 writes an 8-bit register.
func (d *Device) Write8(reg uint8, value uint8) error {
	d.csPin.Low()
	defer d.csPin.High()

	// Write: send register address with write bit, then send value
	if _, err := d.bus.Transfer(reg | 0x80); err != nil {
		return err
	}
	d.Delay(20 * time.Microsecond)
	if _, err := d.bus.Transfer(value); err != nil {
		return err
	}
	return nil
}
