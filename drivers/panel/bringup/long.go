package bringup

import (
	"time"

	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
)

// Sampling of Long: every 10 ms from 10 ms to 30 s after RES goes high.
const (
	longStep   = 10 * time.Millisecond
	longWindow = 30000 * time.Millisecond
)

// LongResult is one Long run. Times are sample times after RES goes high.
type LongResult struct {
	IdleAt time.Duration // first low sample; -1 if none
	Edges  int           // samples that differ from the one before
	Last   bool          // BUSY at the last sample
}

// Long runs the same power-up as Edges, then samples BUSY at 10, 20, …,
// 30000 ms after RES goes high. It ends with power on, RES and CS high.
func Long(b uc8179.Boot) LongResult {
	r := LongResult{IdleAt: -1}
	b.PowerUp(false)
	for at := longStep; at <= longWindow; at += longStep {
		b.Delay(longStep)
		level := b.Busy.Get()
		if at > longStep && level != r.Last {
			r.Edges++
		}
		r.Last = level
		if !level && r.IdleAt < 0 {
			r.IdleAt = at
		}
	}
	b.Restore()
	return r
}

// AppendLong appends the long answer line, newline included:
// long idle_at=<ms|-1> edges=<n> last=<0|1> off_ms=1000 step_ms=10 window_ms=30000
func AppendLong(dst []byte, r LongResult) []byte {
	dst = append(dst, "long idle_at="...)
	dst = uc8179.AppendMs(dst, r.IdleAt)
	dst = append(dst, " edges="...)
	dst = appendUint(dst, uint(r.Edges))
	dst = append(dst, " last="...)
	dst = appendLevel(dst, r.Last)
	dst = append(dst, " off_ms="...)
	dst = appendUint(dst, uint(bootOff/time.Millisecond))
	dst = append(dst, " step_ms="...)
	dst = appendUint(dst, uint(longStep/time.Millisecond))
	dst = append(dst, " window_ms="...)
	dst = appendUint(dst, uint(longWindow/time.Millisecond))
	return append(dst, '\n')
}
