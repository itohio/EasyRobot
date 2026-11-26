package bringup

import (
	"time"

	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
)

// The sampling of the boot probes, as the driver package has it (edge.go and
// boot.go keep the originals until they move): the power-off and window times
// of a run and the BUSY sample period of Edges. A change here without a change
// there shows in the answer lines the tests pin.
const (
	bootOff    = time.Second
	bootWindow = 2 * time.Second
	edgeStep   = time.Millisecond
)

// softCmdAt is when Soft and Pon send their byte, after RES goes high.
const softCmdAt = time.Millisecond

// SoftResult is one Soft run. Times are sample times after RES goes high.
type SoftResult struct {
	LowAt  time.Duration // first low sample; -1 if none
	HighAt time.Duration // first high sample after LowAt; -1 if none
	Edges  int           // samples that differ from the one before
	Last   bool          // BUSY at the last sample
}

// Soft runs the same power-up as Long, samples BUSY at t=0 (RES high),
// restores the SPI routing, sends the single command byte 0x12 through d at
// 1 ms without waiting for BUSY, and samples BUSY at 1, 2, …, 2000 ms.
// It ends with power on, RES and CS high.
func Soft(b uc8179.Boot, d *uc8179.Device) SoftResult {
	return soft(b, d, true)
}

// Soft0 is Soft without the byte: the same power-up, the same SPI routing
// restore at t=0 and the same sampling. d is the driver Soft would use;
// Soft0 sends nothing through it.
func Soft0(b uc8179.Boot, d *uc8179.Device) SoftResult {
	return soft(b, d, false)
}

func soft(b uc8179.Boot, d *uc8179.Device, send bool) SoftResult {
	r := SoftResult{LowAt: -1, HighAt: -1}
	commandRun(b, d, uc8179.CmdRefresh, send, &r)
	return r
}

// sample folds one BUSY sample into the result.
func (r *SoftResult) sample(at time.Duration, level bool) {
	if at > 0 && level != r.Last {
		r.Edges++
	}
	r.Last = level
	switch {
	case !level && r.LowAt < 0:
		r.LowAt = at
	case level && r.LowAt >= 0 && r.HighAt < 0:
		r.HighAt = at
	}
}

// busySampler takes BUSY samples in time order.
type busySampler interface {
	sample(at time.Duration, high bool)
}

// commandRun runs the boot power-up, samples BUSY at t=0 (RES high),
// restores the SPI routing, sends the single command byte cmd through d at
// 1 ms when send is set, without waiting for BUSY, and samples BUSY at 1, 2,
// …, 2000 ms. It ends with power on, RES and CS high.
func commandRun(b uc8179.Boot, d *uc8179.Device, cmd byte, send bool, s busySampler) {
	b.PowerUp(false)
	for at := time.Duration(0); ; at += edgeStep {
		s.sample(at, b.Busy.Get())
		if at >= bootWindow {
			break
		}
		if at == 0 {
			b.Restore()
		}
		b.Delay(edgeStep)
		if send && at+edgeStep == softCmdAt {
			d.SendCommand(cmd)
		}
	}
}

// AppendSoft appends the soft answer line, newline included:
// soft low_at=<ms|-1> high_at=<ms|-1> edges=<n> last=<0|1> cmd_ms=1 off_ms=1000 step_ms=1 window_ms=2000
func AppendSoft(dst []byte, r SoftResult) []byte {
	return appendSoftLine(dst, "soft", r, softCmdAt)
}

// AppendSoft0 appends the soft0 answer line, newline included:
// soft0 low_at=<ms|-1> high_at=<ms|-1> edges=<n> last=<0|1> cmd_ms=-1 off_ms=1000 step_ms=1 window_ms=2000
func AppendSoft0(dst []byte, r SoftResult) []byte {
	return appendSoftLine(dst, "soft0", r, -1)
}

func appendSoftLine(dst []byte, name string, r SoftResult, cmdAt time.Duration) []byte {
	dst = append(dst, name...)
	dst = append(dst, " low_at="...)
	dst = uc8179.AppendMs(dst, r.LowAt)
	dst = append(dst, " high_at="...)
	dst = uc8179.AppendMs(dst, r.HighAt)
	dst = append(dst, " edges="...)
	dst = appendUint(dst, uint(r.Edges))
	dst = append(dst, " last="...)
	dst = appendLevel(dst, r.Last)
	dst = append(dst, " cmd_ms="...)
	dst = uc8179.AppendMs(dst, cmdAt)
	dst = append(dst, " off_ms="...)
	dst = appendUint(dst, uint(bootOff/time.Millisecond))
	dst = append(dst, " step_ms="...)
	dst = appendUint(dst, uint(edgeStep/time.Millisecond))
	dst = append(dst, " window_ms="...)
	dst = appendUint(dst, uint(bootWindow/time.Millisecond))
	return append(dst, '\n')
}
