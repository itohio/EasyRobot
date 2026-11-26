package uc8179

import "time"

// Timing of the clean power-up.
const (
	bootOff    = 1000 * time.Millisecond // panel power off
	bootSettle = 20 * time.Millisecond   // power on before the RES pulse
	bootReset  = 20 * time.Millisecond   // RES held low
	bootWindow = 2000 * time.Millisecond // BUSY sampled from RES high to this
)

// Boot powers the panel up from off with RES held low, pulses RES and
// samples BUSY, without SPI.
type Boot struct {
	Lines   func() // CS high, D/C, SCK, MOSI and RES low
	Power   OutPin // GPIO7, panel 3.3 V enable
	Reset   OutPin // RES
	Rail    InPin  // GPIO32, which follows the panel rail
	Busy    InPin  // GPIO48
	Restore func() // panel lines back to their driven modes (CS and RES high)
	Delay   func(time.Duration)
}

// FullFrame powers the panel up from off as the boot probe does, restores the panel
// lines (SPI routing back) and draws the frame through d, whose first command
// waits for BUSY high after the reset. It returns the refresh's BUSY low time
// in ms. It ends with power on, RES and CS high.
func (b Boot) FullFrame(d *SSD1683, row func(y int, dst []byte)) (refreshLowMs int, err error) {
	b.powerUp(false)
	b.Restore()
	return d.FullFrame(row)
}

// powerUp drives the lines, holds panel power off, powers on and pulses RES,
// ending the moment RES goes high. With sampleRail it reads GPIO32 at the end
// of the off and the settle time.
func (b Boot) powerUp(sampleRail bool) (railOff, railOn bool) {
	b.Lines()
	b.Power.Low()
	b.Delay(bootOff)
	if sampleRail {
		railOff = b.Rail.Get()
	}
	b.Power.High()
	b.Delay(bootSettle)
	if sampleRail {
		railOn = b.Rail.Get()
	}
	b.Reset.Low()
	b.Delay(bootReset)
	b.Reset.High()
	return railOff, railOn
}

// appendUint appends v in decimal.
func appendUint(dst []byte, v uint) []byte {
	var digits [20]byte
	i := len(digits)
	for {
		i--
		digits[i] = byte('0' + v%10)
		v /= 10
		if v == 0 {
			break
		}
	}
	return append(dst, digits[i:]...)
}

// appendLevel appends '1' for high and '0' for low.
func appendLevel(dst []byte, high bool) []byte {
	if high {
		return append(dst, '1')
	}
	return append(dst, '0')
}
