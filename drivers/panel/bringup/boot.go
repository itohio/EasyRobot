package bringup

import (
	"time"

	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
)

// bootStep is the BUSY sample period of Measure (bootOff and bootWindow are
// soft.go's, copies of the driver's).
const bootStep = 10 * time.Millisecond

// BootResult is one Measure. Levels are true when high.
type BootResult struct {
	RailOff, RailOn bool
	LowAt           time.Duration // first sample (since RES high) with BUSY low; -1 if none
	Last            bool          // BUSY at the last sample
}

// Measure runs the power-up and samples BUSY at 0, 10, …, 2000 ms after RES
// goes high. It ends with power on, RES and CS high.
func Measure(b uc8179.Boot) BootResult {
	r := BootResult{LowAt: -1}
	r.RailOff, r.RailOn = b.PowerUp(true)
	for at := time.Duration(0); ; at += bootStep {
		r.Last = b.Busy.Get()
		if !r.Last && r.LowAt < 0 {
			r.LowAt = at
		}
		if at >= bootWindow {
			break
		}
		b.Delay(bootStep)
	}
	b.Restore()
	return r
}

// AppendBoot appends the boot answer line, newline included:
// boot g32_off=<0|1> g32_on=<0|1> low_at=<ms|-1> last=<0|1> off_ms=1000 step_ms=10 window_ms=2000
func AppendBoot(dst []byte, r BootResult) []byte {
	dst = append(dst, "boot g32_off="...)
	dst = appendLevel(dst, r.RailOff)
	dst = append(dst, " g32_on="...)
	dst = appendLevel(dst, r.RailOn)
	dst = append(dst, " low_at="...)
	dst = uc8179.AppendMs(dst, r.LowAt)
	dst = append(dst, " last="...)
	dst = appendLevel(dst, r.Last)
	dst = append(dst, " off_ms="...)
	dst = appendUint(dst, uint(bootOff/time.Millisecond))
	dst = append(dst, " step_ms="...)
	dst = appendUint(dst, uint(bootStep/time.Millisecond))
	dst = append(dst, " window_ms="...)
	dst = appendUint(dst, uint(bootWindow/time.Millisecond))
	return append(dst, '\n')
}
