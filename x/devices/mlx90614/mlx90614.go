package mlx90614

import (
	"time"

	"github.com/itohio/EasyRobot/x/devices"
)

// DefaultAddress is the factory 7-bit slave address (SA 0xB4 when written, 0xB5 when read; datasheet p. 20).
const DefaultAddress = 0x5A

// RAM addresses (datasheet table 14, p. 16). A RAM read is command 0x00 | address.
const (
	// RegTAmbient is the sensor die temperature, Ta.
	RegTAmbient = 0x06
	// RegTObject1 is the object temperature of the first IR zone, To1.
	RegTObject1 = 0x07
	// RegTObject2 is the object temperature of the second IR zone, To2 (dual-zone parts only).
	RegTObject2 = 0x08
)

// EEPROM addresses (datasheet table 8, p. 12). An EEPROM access is command 0x20 | address.
const (
	// EEPROMEmissivity is the object emissivity, 0xFFFF being 1.0 (factory default).
	EEPROMEmissivity = 0x04
	// EEPROMID is the first of the four ID words, at 0x1C to 0x1F.
	EEPROMID = 0x1C
)

const (
	cmdRAM    = 0x00 // command, RAM access: 000x xxxx (datasheet table 15, p. 19)
	cmdEEPROM = 0x20 // command, EEPROM access: 001x xxxx

	errorFlag = 0x8000 // the MSb of a linearised temperature: the reading is not valid (p. 19, p. 30)

	// kelvinPerLSB is the resolution of Ta, To1 and To2 (p. 29). kelvin0 is 0 degrees Celsius in kelvin.
	kelvinPerLSB = 0.02
	kelvin0      = 273.15

	// eraseWait is how long an EEPROM cell takes to erase or to write; the datasheet asks for at least 5 ms and
	// gives 10 ms "to be on the safe side" (p. 15, EEPROM write sequence).
	eraseWait = 10 * time.Millisecond

	// Emissivity limits (datasheet p. 13: physical emissivity 0.1 to 1.0). The stored value is round(65535 * e).
	MinEmissivity = 0.1
	MaxEmissivity = 1.0
	emissivityOne = 0xFFFF
)

// devError is the sentinel type of this package: its message names the device and it matches the devices error
// it stands for under errors.Is.
type devError string

func (e devError) Error() string { return string(e) }

// ErrPEC is returned for a read whose packet error code does not match the bytes received. It matches
// devices.ErrInvalidResponse under errors.Is.
var ErrPEC error = devError("mlx90614: PEC mismatch")

// ErrFlag is returned for a temperature read whose error flag (bit 15) is set. It matches devices.ErrInvalidResponse
// under errors.Is.
var ErrFlag error = devError("mlx90614: error flag set in the reading")

// ErrNotStored is returned by Configure when the emissivity read back from the EEPROM is not the one written. It
// matches devices.ErrInvalidResponse under errors.Is.
var ErrNotStored error = devError("mlx90614: emissivity not stored")

// errBadValue is the invalid-argument error, matching devices.ErrInvalidValue.
type errBadValue string

func (e errBadValue) Error() string { return string(e) }

func (e errBadValue) Is(target error) bool { return target == devices.ErrInvalidValue }

// Device is one MLX90614 on a bus. New records the arguments and touches nothing.
type Device struct {
	bus  devices.I2C
	addr uint8

	w [4]byte // command, data LSB, data MSB, PEC
	r [3]byte // data LSB, data MSB, PEC
}

// New returns a Device at the 7-bit address addr (DefaultAddress is the factory one) on bus, which must already be
// configured at 10 to 100 kHz.
func New(bus devices.I2C, addr uint8) *Device { return &Device{bus: bus, addr: addr} }

// Configure sets the object emissivity, 0.1 to 1.0; anything else is an error that matches devices.ErrInvalidValue,
// before the bus is touched. It follows the datasheet's EEPROM write sequence: erase the cell, wait, read back,
// write the value, wait, read back, and returns ErrNotStored if a read back is not what was written.
func (d *Device) Configure(emissivity float64) error {
	return errNotImplemented
}

// ID returns the four ID words (EEPROM 0x1C to 0x1F).
func (d *Device) ID() ([4]uint16, error) { return [4]uint16{}, errNotImplemented }

// Temperature returns the temperature in degrees Celsius of RAM register reg, one of RegTAmbient, RegTObject1 and
// RegTObject2; any other register is devices.ErrInvalidValue.
func (d *Device) Temperature(reg uint8) (float64, error) { return 0, errNotImplemented }

// Ambient returns the sensor die temperature in degrees Celsius.
func (d *Device) Ambient() (float64, error) { return 0, errNotImplemented }

// Object1 returns the object temperature of the first IR zone in degrees Celsius.
func (d *Device) Object1() (float64, error) { return 0, errNotImplemented }

// Object2 returns the object temperature of the second IR zone in degrees Celsius (dual-zone parts only).
func (d *Device) Object2() (float64, error) { return 0, errNotImplemented }

// Emissivity returns the object emissivity stored in the EEPROM, 0 to 1.
func (d *Device) Emissivity() (float64, error) { return 0, errNotImplemented }

type notImplemented struct{}

func (notImplemented) Error() string { return "mlx90614: not implemented" }

var errNotImplemented error = notImplemented{}

// crc8 is the PEC: CRC-8, polynomial x^8+x^2+x+1, most significant bit first, initial value 0 (datasheet p. 18).
func crc8(b []byte) byte { return 0 }

// read returns the 16-bit word at command cmd, after checking its PEC.
func (d *Device) read(cmd byte) (uint16, error) { return 0, errNotImplemented }

// write sends the 16-bit word v to command cmd with its PEC.
func (d *Device) write(cmd byte, v uint16) error { return errNotImplemented }
