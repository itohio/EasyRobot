package panel

import "time"

// edgeStep is the BUSY sample period of Edges.
const edgeStep = time.Millisecond

// EdgeResult is one Edges run. Times are sample times after RES goes high.
type EdgeResult struct {
	LowAt  time.Duration // first low sample; -1 if none
	HighAt time.Duration // first high sample after LowAt; -1 if none
	Edges  int           // samples that differ from the one before
	Last   bool          // BUSY at the last sample
}

// Edges runs the same power-up as Measure, then samples BUSY at 0, 1, …,
// 2000 ms after RES goes high. It ends with power on, RES and CS high.
func (b Boot) Edges() EdgeResult {
	r := EdgeResult{LowAt: -1, HighAt: -1}
	b.powerUp(false)
	for at := time.Duration(0); ; at += edgeStep {
		level := b.Busy.Get()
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
		if at >= bootWindow {
			break
		}
		b.Delay(edgeStep)
	}
	b.Restore()
	return r
}

// AppendEdge appends the edge answer line, newline included:
// edge low_at=<ms|-1> high_at=<ms|-1> edges=<n> last=<0|1> off_ms=1000 step_ms=1 window_ms=2000
func AppendEdge(dst []byte, r EdgeResult) []byte {
	dst = append(dst, "edge low_at="...)
	dst = appendMs(dst, r.LowAt)
	dst = append(dst, " high_at="...)
	dst = appendMs(dst, r.HighAt)
	dst = append(dst, " edges="...)
	dst = appendUint(dst, uint(r.Edges))
	dst = append(dst, " last="...)
	dst = appendLevel(dst, r.Last)
	dst = append(dst, " off_ms="...)
	dst = appendUint(dst, uint(bootOff/time.Millisecond))
	dst = append(dst, " step_ms="...)
	dst = appendUint(dst, uint(edgeStep/time.Millisecond))
	dst = append(dst, " window_ms="...)
	dst = appendUint(dst, uint(bootWindow/time.Millisecond))
	return append(dst, '\n')
}

// appendMs appends d in whole milliseconds, or -1 for a negative d.
func appendMs(dst []byte, d time.Duration) []byte {
	if d < 0 {
		return append(dst, "-1"...)
	}
	return appendUint(dst, uint(d/time.Millisecond))
}
