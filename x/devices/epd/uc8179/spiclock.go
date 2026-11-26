package uc8179

import "errors"

// The SPI clock of the controller's bus. The datasheet's write cycle time is
// 100 ns (TSCYCW, UC8179 `ds.txt:2608`), so 10 MHz is the fastest clock a write
// may use, whatever the feature page says; 4 MHz is what every update used so
// far and stays the default.
const (
	SPIHzDefault = 4_000_000
	SPIHzMax     = 10_000_000
)

// ErrSPIClock means the clock asked for is above SPIHzMax.
var ErrSPIClock = errors.New("panel: SPI clock above the controller's 10 MHz write limit")

// ErrSPIClockFixed means the bus cannot change its clock (it has no
// SetBaudRate) and the clock asked for is not the one it runs at.
var ErrSPIClockFixed = errors.New("panel: the SPI bus cannot change its clock")

// baudSetter is what a bus needs to take a new clock (*machine.SPI has it).
type baudSetter interface{ SetBaudRate(br uint32) error }

// SPIHz is the clock the bus runs at, SPIHzDefault until SetSPIHz changes it.
func (d *SSD1683) SPIHz() uint32 {
	if d.hz == 0 {
		return SPIHzDefault
	}
	return d.hz
}

// SetSPIHz sets the bus clock: 0 is the default (4 MHz), anything above
// SPIHzMax is ErrSPIClock and changes nothing. A bus without SetBaudRate keeps
// the clock it was configured with, so only the default is accepted there
// (ErrSPIClockFixed otherwise). The clock applies from the next byte.
func (d *SSD1683) SetSPIHz(hz uint32) error {
	if hz == 0 {
		hz = SPIHzDefault
	}
	if hz > SPIHzMax {
		return ErrSPIClock
	}
	if s, ok := d.SPI.(baudSetter); ok {
		if err := s.SetBaudRate(hz); err != nil {
			return err
		}
	} else if hz != d.SPIHz() {
		return ErrSPIClockFixed
	}
	d.hz = hz
	return nil
}
