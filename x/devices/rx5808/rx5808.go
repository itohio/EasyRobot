// Package rx5808 tunes an RX5808 5.8 GHz analog video receiver module through its RTC6715 synthesizer.
//
// The chip is written over a write-only 3-wire bus: DATA, CLK and a latch (LE, the chip select). One write
// sets the synthesizer's frequency register. The bus has no read-back, so a successful write means the frame
// was clocked out, never that the receiver locked.
//
// The device takes a Bus and knows nothing else: no pin numbers, no ids, no machine package. Three buses come
// with the package: NewBitBang drives three GPIO lines (DATA and CLK shared by several receivers, one latch
// each), NewSPI drives a hardware SPI bus, and any other type with a ShiftOut method works.
//
// Board requirement (straps): a stock module selects its channel with the CH1 to CH3 pins (parallel mode). The
// 3-wire bus works only on a module whose SPI-enable pin is no longer strapped to parallel mode (the "SPI mod").
//
// Not verified on hardware: that the chip keeps only the last 25 bits clocked in, which the SPI bus relies on
// when it pads the frame to 32 bits.
package rx5808

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/devices"
)

const (
	// MinFrequencyMHz and MaxFrequencyMHz bound a frequency given without a band.
	MinFrequencyMHz = 5300
	// MaxFrequencyMHz is the highest frequency, in MHz, that SetFrequency accepts; above it SetFrequency returns an error
	// wrapping devices.ErrInvalidValue.
	MaxFrequencyMHz = 6000

	// synthRegister is the address of the RTC6715 synthesizer register B.
	synthRegister = 0x01
	// writeBitShift is the position of the write bit, after the 4 address bits.
	writeBitShift = 4
	// dataShift is the position of the 20 data bits, after the address and the write bit.
	dataShift = 5
	// dataMask selects the 20 data bits.
	dataMask = 1<<20 - 1
	// frameBits is the length of a write: 4 address bits, 1 write bit, 20 data bits.
	frameBits = 25

	// loOffsetMHz and loStepMHz are the synthesizer's arithmetic: t = (f - 479) / 2.
	loOffsetMHz = 479
	loStepMHz   = 2
	// counterA is the size of the A counter: N = t / 32, A = t % 32.
	counterA = 32
	// registerNShift is the position of N in the register: reg = N<<7 | A.
	registerNShift = 7
)

// Register returns the synthesizer register value for freqMHz: t = (f-479)/2, N = t/32, A = t%32,
// reg = N<<7 | A. It is exact for the frequencies of MinFrequencyMHz to MaxFrequencyMHz.
func Register(freqMHz int) uint32 {
	t := uint32(freqMHz-loOffsetMHz) / loStepMHz
	return (t/counterA)<<registerNShift | t%counterA
}

// Frame returns the write frame for the synthesizer register, to be shifted out LSB first: the address in
// bits 0 to 3, the write bit (1) in bit 4, reg in bits 5 to 24. The latch rises after the last bit.
func Frame(reg uint32) (word uint32, bits int) {
	return synthRegister | 1<<writeBitShift | (reg&dataMask)<<dataShift, frameBits
}

// ChannelsPerBand is the number of channels in every band.
const ChannelsPerBand = 8

// Band is one 5.8 GHz analog video band.
type Band struct {
	ID             string
	Name           string
	FrequenciesMHz [ChannelsPerBand]int
}

var bands = [...]Band{
	{"A", "Boscam A", [ChannelsPerBand]int{5865, 5845, 5825, 5805, 5785, 5765, 5745, 5725}},
	{"B", "Boscam B", [ChannelsPerBand]int{5733, 5752, 5771, 5790, 5809, 5828, 5847, 5866}},
	{"E", "Boscam E", [ChannelsPerBand]int{5705, 5685, 5665, 5645, 5885, 5905, 5925, 5945}},
	{"F", "Fatshark", [ChannelsPerBand]int{5740, 5760, 5780, 5800, 5820, 5840, 5860, 5880}},
	{"R", "Raceband", [ChannelsPerBand]int{5658, 5695, 5732, 5769, 5806, 5843, 5880, 5917}},
	{"L", "Lowband", [ChannelsPerBand]int{5362, 5399, 5436, 5473, 5510, 5547, 5584, 5621}},
}

// Bands returns the band table in the order A, B, E, F, R, L. The slice shares the package table: callers must
// not modify it.
func Bands() []Band { return bands[:] }

// Frequency returns the frequency of channel (1 to 8) in band, or false when either is unknown.
func Frequency(band string, channel int) (int, bool) {
	if channel < 1 || channel > ChannelsPerBand {
		return 0, false
	}
	for i := range bands {
		if bands[i].ID == band {
			return bands[i].FrequenciesMHz[channel-1], true
		}
	}
	return 0, false
}

// Bus is a write-only 3-wire bus to one RTC6715: ShiftOut sends the low bits of word, LSB first, with the latch
// low during the frame and rising after the last bit.
type Bus interface {
	ShiftOut(word uint32, bits int) error
}

// Line is one GPIO output line.
type Line interface {
	Set(high bool) error
}

// PinLine returns a Line that drives p. The pin must be configured as an output already. On TinyGo wrap a
// machine.Pin with devices.NewTinyGoPin first.
func PinLine(p devices.Pin) Line { return pinLine{p} }

type pinLine struct{ p devices.Pin }

func (l pinLine) Set(high bool) error { l.p.Set(high); return nil }

// RSSIReader reads the receiver's signal strength output, digitised by whatever the board has for it (the
// module's RSSI pin is analog). The unit is the reader's own: raw counts.
type RSSIReader interface {
	Read() (uint16, error)
}

// Device is one RX5808. It is not safe for concurrent use; several Devices on one shared bit-bang bus may be
// used from different goroutines (see BitBus).
type Device struct {
	bus  Bus
	rssi RSSIReader
	freq int
}

// New returns a Device writing through bus. rssi may be nil: the board has no RSSI reader, and RSSI reports
// devices.ErrNotSupported. New touches no hardware.
func New(bus Bus, rssi RSSIReader) *Device {
	return &Device{bus: bus, rssi: rssi}
}

// SetChannel tunes to channel (1 to 8) of band ("A", "B", "E", "F", "R" or "L"). An unknown band or channel is
// refused with an error wrapping devices.ErrInvalidValue, and nothing is written.
func (d *Device) SetChannel(band string, channel int) error {
	mhz, ok := Frequency(band, channel)
	if !ok {
		return fmt.Errorf("rx5808: band %q channel %d: %w", band, channel, devices.ErrInvalidValue)
	}
	return d.SetFrequency(mhz)
}

// SetFrequency tunes to mhz, which must be MinFrequencyMHz to MaxFrequencyMHz; any other value is refused with
// an error wrapping devices.ErrInvalidValue, and nothing is written. A bus error is returned as is, and
// Frequency keeps the last frequency that was written.
func (d *Device) SetFrequency(mhz int) error {
	if mhz < MinFrequencyMHz || mhz > MaxFrequencyMHz {
		return fmt.Errorf("rx5808: frequency %d MHz outside %d-%d MHz: %w", mhz, MinFrequencyMHz, MaxFrequencyMHz, devices.ErrInvalidValue)
	}
	if err := d.bus.ShiftOut(Frame(Register(mhz))); err != nil {
		return err
	}
	d.freq = mhz
	return nil
}

// Frequency returns the last frequency written to the chip in MHz, or 0 before the first write.
func (d *Device) Frequency() int { return d.freq }

// RSSI reads the signal strength through the RSSIReader given to New. Without one it returns an error wrapping
// devices.ErrNotSupported.
func (d *Device) RSSI() (uint16, error) {
	if d.rssi == nil {
		return 0, fmt.Errorf("rx5808: RSSI: no reader: %w", devices.ErrNotSupported)
	}
	return d.rssi.Read()
}
