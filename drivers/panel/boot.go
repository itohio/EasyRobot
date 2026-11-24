package panel

import "time"

// Timing of the clean power-up.
const (
	bootOff    = 1000 * time.Millisecond // panel power off
	bootSettle = 20 * time.Millisecond   // power on before the RES pulse
	bootReset  = 20 * time.Millisecond   // RES held low
	bootStep   = 10 * time.Millisecond   // BUSY sample period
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

// BootResult is one Measure. Levels are true when high.
type BootResult struct {
	RailOff, RailOn bool
	LowAt           time.Duration // first sample (since RES high) with BUSY low; -1 if none
	Last            bool          // BUSY at the last sample
}

// Measure runs the power-up and samples BUSY at 0, 10, …, 2000 ms after RES
// goes high. It ends with power on, RES and CS high.
func (b Boot) Measure() BootResult {
	r := BootResult{LowAt: -1}
	b.Lines()
	b.Power.Low()
	b.Delay(bootOff)
	r.RailOff = b.Rail.Get()
	b.Power.High()
	b.Delay(bootSettle)
	r.RailOn = b.Rail.Get()
	b.Reset.Low()
	b.Delay(bootReset)
	b.Reset.High()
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
	if r.LowAt < 0 {
		dst = append(dst, "-1"...)
	} else {
		dst = appendUint(dst, uint(r.LowAt/time.Millisecond))
	}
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
