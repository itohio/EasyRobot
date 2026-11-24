package panel

import "time"

// cmdPowerOn is the byte Pon sends. It is power-on (PON) on UC81xx-class
// controllers; it is not an SSD1683 command without parameters.
const cmdPowerOn = 0x04

// PonResult is one Pon run: two low intervals of BUSY. Times are sample
// times after RES goes high; a missing edge is -1.
type PonResult struct {
	Low1, High1 time.Duration // first low sample, next high sample
	Low2, High2 time.Duration // next low sample, the high after it
	Last        bool          // BUSY at the last sample
}

// Pon runs the same power-up and sampling as Soft, sending the single byte
// 0x04 at 1 ms instead of 0x12.
func (b Boot) Pon(d *SSD1683) PonResult {
	r := PonResult{Low1: -1, High1: -1, Low2: -1, High2: -1}
	b.commandRun(d, cmdPowerOn, true, &r)
	return r
}

// sample folds one BUSY sample into the result.
func (r *PonResult) sample(at time.Duration, level bool) {
	r.Last = level
	switch {
	case r.Low1 < 0:
		if !level {
			r.Low1 = at
		}
	case r.High1 < 0:
		if level {
			r.High1 = at
		}
	case r.Low2 < 0:
		if !level {
			r.Low2 = at
		}
	case r.High2 < 0:
		if level {
			r.High2 = at
		}
	}
}

// AppendPon appends the pon answer line, newline included:
// pon low1=<ms|-1> high1=<ms|-1> low2=<ms|-1> high2=<ms|-1> last=<0|1> cmd_ms=1 off_ms=1000 step_ms=1 window_ms=2000
func AppendPon(dst []byte, r PonResult) []byte {
	dst = append(dst, "pon low1="...)
	dst = appendMs(dst, r.Low1)
	dst = append(dst, " high1="...)
	dst = appendMs(dst, r.High1)
	dst = append(dst, " low2="...)
	dst = appendMs(dst, r.Low2)
	dst = append(dst, " high2="...)
	dst = appendMs(dst, r.High2)
	dst = append(dst, " last="...)
	dst = appendLevel(dst, r.Last)
	dst = append(dst, " cmd_ms="...)
	dst = appendMs(dst, softCmdAt)
	dst = append(dst, " off_ms="...)
	dst = appendUint(dst, uint(bootOff/time.Millisecond))
	dst = append(dst, " step_ms="...)
	dst = appendUint(dst, uint(edgeStep/time.Millisecond))
	dst = append(dst, " window_ms="...)
	dst = appendUint(dst, uint(bootWindow/time.Millisecond))
	return append(dst, '\n')
}
