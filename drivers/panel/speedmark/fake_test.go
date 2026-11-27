package speedmark

import (
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179/epdtest"
)

// A fake board for the run: the recording wire and panel power board of epdtest,
// the bus timing model (43 ms and 19.8 ms a frame for a refresh 0x12, the model of
// PANEL-GRAY-2 and SPEED-1) under a byte counter, a GC full refresh (0x17) that
// holds BUSY low for 1151 ms as measured, and the power-on (0x04) for 300 ms.
type fake struct {
	t     *testing.T
	d     *uc8179.Device
	boot  *uc8179.Boot
	w     *epdtest.Wire
	model *epdtest.TimeModel
	count *CountSPI
	b     *epdtest.BootBoard
	log   []string
	holds []int
	// slowAt, when non-zero, makes the slowAt-th fast refresh (0x12) hold BUSY low
	// for slowMs instead of the model's time.
	slowAt, slowMs int
	refreshes      int
}

// refreshTap sits between the model and the wire: it sees the 0x12 command after
// the model has set its BUSY time, and can lengthen it.
type refreshTap struct{ f *fake }

func (r refreshTap) Tx(p, rx []byte) error {
	err := r.f.w.Tx(p, rx)
	if !r.f.w.DC && len(p) == 1 && p[0] == 0x12 {
		r.f.refreshes++
		if r.f.slowAt != 0 && r.f.refreshes == r.f.slowAt {
			r.f.w.LowLeft = r.f.slowMs
		}
	}
	return err
}

func newFake(t *testing.T) *fake {
	f := &fake{t: t}
	b, h := epdtest.NewBootBoard(func(time.Duration, bool) bool { return true })
	boot := &uc8179.Boot{Lines: h.Lines, Power: h.Power, Reset: h.Reset, Rail: h.Rail, Busy: h.Busy, Restore: h.Restore, Delay: h.Delay}
	w := epdtest.NewWire(t, 0)
	w.LowAfter = map[byte]int{0x04: 300, 0x12: 297, 0x17: 1151}
	reset := boot.Reset
	boot.Reset = epdtest.Pin{Set: func(v bool) {
		if v {
			reset.High()
			w.LowLeft = 2
		} else {
			reset.Low()
		}
	}}
	f.b, f.w, f.boot = b, w, boot
	f.model = &epdtest.TimeModel{Inner: refreshTap{f}, W: w, Hz: uc8179.SPIHzDefault}
	f.count = &CountSPI{Inner: f.model}
	f.d = &uc8179.Device{
		SPI:   f.count,
		CS:    epdtest.Pin{Set: func(v bool) { w.CS = v }},
		DC:    epdtest.Pin{Set: func(v bool) { w.DC = v }},
		Reset: epdtest.Pin{Set: func(v bool) { w.ResetLow = w.ResetLow || !v }},
		Busy:  epdtest.BusyPin{W: w},
		Delay: h.Delay,
		Boot:  boot,
		Fast:  &uc8179.FastUpdater{},
	}
	boot.Busy = epdtest.Getter(epdtest.BusyPin{W: w}.Get)
	return f
}

func (f *fake) env() Env {
	return Env{
		Device: f.d, Boot: f.boot,
		Bytes: func() int { return f.count.Bytes },
		Say:   func(l []byte) { f.log = append(f.log, string(l)) },
		Hold:  func(s int) { f.holds = append(f.holds, s) },
		Ms:    func() uint32 { return uint32(f.b.Now / time.Millisecond) },
	}
}
