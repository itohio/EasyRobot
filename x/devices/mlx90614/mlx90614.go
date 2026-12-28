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
	// gives 10 ms "to be on the safe side" (p. 16, EEPROM write sequence).
	eraseWait = 10 * time.Millisecond

	// Emissivity limits (datasheet p. 13: physical emissivity 0.1 to 1.0). The stored value is round(65535 * e).
	MinEmissivity = 0.1
	// MaxEmissivity is the largest emissivity Configure accepts, 1.0 (stored as 0xFFFF); a larger value or a NaN is
	// refused.
	MaxEmissivity = 1.0
	emissivityOne = 0xFFFF
)

// devError is the type of this package's response errors: its message names the device and it matches
// devices.ErrInvalidResponse under errors.Is.
type devError string

func (e devError) Error() string { return string(e) }

func (e devError) Is(target error) bool { return target == devices.ErrInvalidResponse }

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
	bus  devices.I2CTx
	addr uint8

	w [4]byte // command, data LSB, data MSB, PEC
	r [3]byte // data LSB, data MSB, PEC
}

// New returns a Device at the 7-bit address addr (DefaultAddress is the factory one) on bus, which must already be
// configured at 10 to 100 kHz.
func New(bus devices.I2CTx, addr uint8) *Device { return &Device{bus: bus, addr: addr} }

// Configure sets the object emissivity, 0.1 to 1.0; anything else is an error that matches devices.ErrInvalidValue,
// before the bus is touched. It follows the datasheet's EEPROM write sequence (p. 16): write 0 to erase the cell,
// wait, read back, write the value, wait, read back; a read back that is not what was written is ErrNotStored.
// The sensor keeps the new emissivity across a power cycle; power it off and on for the change to take effect on
// every output (datasheet p. 16, step 8).
func (d *Device) Configure(emissivity float64) error {
	if !(emissivity >= MinEmissivity && emissivity <= MaxEmissivity) { // also refuses NaN
		return errBadValue("mlx90614: emissivity must be 0.1 to 1.0")
	}
	v := uint16(emissivity*emissivityOne + 0.5) // round(65535 e), datasheet p. 13; at most 65535
	if err := d.store(0); err != nil {
		return err
	}
	return d.store(v)
}

// store writes the word to the emissivity cell, waits for the EEPROM and reads it back.
func (d *Device) store(v uint16) error {
	if err := d.write(cmdEEPROM|EEPROMEmissivity, v); err != nil {
		return err
	}
	time.Sleep(eraseWait)
	got, err := d.read(cmdEEPROM | EEPROMEmissivity)
	if err != nil {
		return err
	}
	if got != v {
		return ErrNotStored
	}
	return nil
}

// ID returns the four ID words (EEPROM 0x1C to 0x1F).
func (d *Device) ID() ([4]uint16, error) {
	var id [4]uint16
	for i := range id {
		w, err := d.read(cmdEEPROM | (EEPROMID + byte(i)))
		if err != nil {
			return [4]uint16{}, err
		}
		id[i] = w
	}
	return id, nil
}

// Temperature returns the temperature in degrees Celsius of RAM register reg, one of RegTAmbient, RegTObject1 and
// RegTObject2; any other register is devices.ErrInvalidValue. A reading whose error flag (bit 15) is set is ErrFlag.
func (d *Device) Temperature(reg uint8) (float64, error) {
	if reg != RegTAmbient && reg != RegTObject1 && reg != RegTObject2 {
		return 0, errBadValue("mlx90614: not a temperature register")
	}
	w, err := d.read(cmdRAM | reg)
	if err != nil {
		return 0, err
	}
	if w&errorFlag != 0 {
		return 0, ErrFlag
	}
	return float64(w)/50 - kelvin0, nil // 0.02 K a step, datasheet p. 29 and p. 30
}

// Ambient returns the sensor die temperature in degrees Celsius.
func (d *Device) Ambient() (float64, error) { return d.Temperature(RegTAmbient) }

// Object1 returns the object temperature of the first IR zone in degrees Celsius.
func (d *Device) Object1() (float64, error) { return d.Temperature(RegTObject1) }

// Object2 returns the object temperature of the second IR zone in degrees Celsius (dual-zone parts only).
func (d *Device) Object2() (float64, error) { return d.Temperature(RegTObject2) }

// Emissivity returns the object emissivity stored in the EEPROM, 0 to 1.
func (d *Device) Emissivity() (float64, error) {
	w, err := d.read(cmdEEPROM | EEPROMEmissivity)
	if err != nil {
		return 0, err
	}
	return float64(w) / emissivityOne, nil
}

// crc8 is the PEC: CRC-8, polynomial x^8+x^2+x+1, most significant bit first, initial value 0 (datasheet p. 18).
func crc8(b []byte) byte {
	var crc byte
	for _, in := range b {
		crc ^= in
		for range 8 {
			if crc&0x80 != 0 {
				crc = crc<<1 ^ 0x07
			} else {
				crc <<= 1
			}
		}
	}
	return crc
}

// read returns the 16-bit word at command cmd: one SMBus read word, SA+W, command, SA+R, LSB, MSB, PEC (datasheet
// p. 20, figure 6). The PEC covers every byte of the transaction, both address bytes included.
func (d *Device) read(cmd byte) (uint16, error) {
	d.w[0] = cmd
	if err := d.bus.Tx(uint16(d.addr), d.w[:1], d.r[:]); err != nil {
		return 0, err
	}
	sa := d.addr << 1
	pkt := [5]byte{sa, cmd, sa | 1, d.r[0], d.r[1]}
	if crc8(pkt[:]) != d.r[2] {
		return 0, ErrPEC
	}
	return uint16(d.r[1])<<8 | uint16(d.r[0]), nil
}

// write sends the 16-bit word v to command cmd: SA+W, command, LSB, MSB, PEC (datasheet p. 20, figure 7).
func (d *Device) write(cmd byte, v uint16) error {
	d.w[0], d.w[1], d.w[2] = cmd, byte(v), byte(v>>8)
	pkt := [4]byte{d.addr << 1, cmd, d.w[1], d.w[2]}
	d.w[3] = crc8(pkt[:])
	return d.bus.Tx(uint16(d.addr), d.w[:], nil)
}
