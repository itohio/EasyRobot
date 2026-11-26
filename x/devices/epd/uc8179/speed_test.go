package uc8179

import (
	"errors"
	"testing"
	"time"
)

// timeModel is a fake SPI with a timing model, wrapped around the recording
// wire: each byte costs 8 bit-times at the clock the bus was last set to, and
// a refresh (0x12) holds BUSY low for 43 ms plus 19.8 ms a frame, the frame
// count read from the tables the driver sent (PANEL-GRAY-2, section 2: 19.8 ms
// a frame and 43 ms fixed, measured by us on this glass with the 3 to 9 frame
// sweep). A model, not a measurement: for today's 12-frame clearing drive it
// gives 281 ms against the 297 ms measured.
type timeModel struct {
	inner  SPI
	w      *wire
	hz     uint32
	spi    time.Duration // SPI time so far
	sets   []uint32      // every SetBaudRate
	bytes  int           // bytes sent, commands included
	cmd    byte
	frames int // the longest phase of the tables sent
	tables [5][]byte
	stuck  bool // BUSY never pulls low on a refresh
}

// frameMs and fixedMs are the model's constants.
const (
	frameUs = 19800
	fixedMs = 43
)

func (m *timeModel) SetBaudRate(hz uint32) error {
	m.hz = hz
	m.sets = append(m.sets, hz)
	return nil
}

func (m *timeModel) Tx(p, r []byte) error {
	m.bytes += len(p)
	m.spi += time.Duration(int64(len(p)) * 8 * int64(time.Second) / int64(m.hz))
	if !m.w.dc {
		for _, c := range p {
			m.cmd = c
			if c == 0x12 {
				m.w.lowAfter[0x12] = m.refreshMs()
				if m.stuck {
					m.w.lowAfter[0x12] = 0
				}
			}
		}
	} else if m.cmd >= 0x20 && m.cmd <= 0x24 {
		m.tables[m.cmd-0x20] = append(m.tables[m.cmd-0x20][:0], p...)
	}
	return m.inner.Tx(p, r)
}

// refreshMs is the modelled BUSY-low time of a refresh with the tables sent.
func (m *timeModel) refreshMs() int {
	frames := 0
	for _, t := range m.tables {
		if len(t) > 1 {
			frames = max(frames, int(t[1]&0x3F))
		}
	}
	m.frames = frames
	return fixedMs + (frames*frameUs+500)/1000
}

// modelBoard is a fake board whose bus is the timing model, at 4 MHz.
type modelBoard struct {
	d    *SSD1683
	boot Boot
	w    *wire
	m    *timeModel
	b    *bootBoard
}

func newModelBoard(t *testing.T) *modelBoard {
	b, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	lows := map[byte]int{0x04: 300, 0x12: 297}
	w.lowAfter = lows
	m := &timeModel{inner: d.SPI, w: w, hz: SPIHzDefault}
	d.SPI = m
	return &modelBoard{d: d, boot: boot, w: w, m: m, b: b}
}

// elapsed is the modelled time so far: the SPI bytes plus every wait.
func (mb *modelBoard) elapsed() time.Duration { return mb.m.spi + mb.b.now }

func TestSPIClockDefaultsToFourMHzAndStopsAtTheTenMHzWriteCap(t *testing.T) {
	mb := newModelBoard(t)
	if got := mb.d.SPIHz(); got != 4_000_000 {
		t.Fatalf("default SPI clock %d, want 4 MHz", got)
	}
	if err := mb.d.SetSPIHz(10_000_000); err != nil || mb.d.SPIHz() != 10_000_000 {
		t.Fatalf("SetSPIHz(10 MHz) = %v, clock %d, want nil and 10 MHz", err, mb.d.SPIHz())
	}
	if len(mb.m.sets) != 1 || mb.m.sets[0] != 10_000_000 {
		t.Fatalf("the bus was set to %v, want [10 MHz]", mb.m.sets)
	}
	for _, hz := range []uint32{10_000_001, 20_000_000, 80_000_000} {
		if err := mb.d.SetSPIHz(hz); !errors.Is(err, ErrSPIClock) {
			t.Fatalf("SetSPIHz(%d) = %v, want ErrSPIClock", hz, err)
		}
	}
	if mb.d.SPIHz() != 10_000_000 || len(mb.m.sets) != 1 {
		t.Fatalf("a refused clock changed the setting: %d Hz, bus sets %v", mb.d.SPIHz(), mb.m.sets)
	}
	if err := mb.d.SetSPIHz(0); err != nil || mb.d.SPIHz() != SPIHzDefault || mb.m.hz != SPIHzDefault {
		t.Fatalf("SetSPIHz(0) = %v, clock %d, bus %d, want the 4 MHz default on both", err, mb.d.SPIHz(), mb.m.hz)
	}
}

// A bus that cannot change its clock keeps the 4 MHz it was configured with:
// asking for another is an error, not a silent no-op.
func TestSPIClockOnABusThatCannotChangeIt(t *testing.T) {
	d, _ := newDisplay(t, 0)
	if err := d.SetSPIHz(SPIHzDefault); err != nil {
		t.Fatalf("SetSPIHz(4 MHz) on a fixed bus: %v, want nil", err)
	}
	if err := d.SetSPIHz(10_000_000); !errors.Is(err, ErrSPIClockFixed) {
		t.Fatalf("SetSPIHz(10 MHz) on a fixed bus = %v, want ErrSPIClockFixed", err)
	}
	if d.SPIHz() != SPIHzDefault {
		t.Fatalf("clock %d after a refused change, want the default", d.SPIHz())
	}
}

// Two whole planes are 30,000 bytes: 60 ms at 4 MHz, 24 ms at 10 MHz.
func TestSPIClockSetsThePlaneTransferTime(t *testing.T) {
	for _, c := range []struct {
		hz   uint32
		want time.Duration
	}{{4_000_000, 60 * time.Millisecond}, {10_000_000, 24 * time.Millisecond}} {
		d, w := newDisplay(t, 0)
		m := &timeModel{inner: w, w: w, hz: SPIHzDefault}
		d.SPI = m
		if err := d.SetSPIHz(c.hz); err != nil {
			t.Fatal(err)
		}
		d.writeRAM(cmdDataOld, whiteRow)
		d.writeRAM(cmdDataNew, whiteRow)
		// 30,000 data bytes plus the two command bytes
		if got, tol := m.spi, 2*time.Microsecond*4; got < c.want || got > c.want+tol {
			t.Fatalf("two planes at %d Hz take %v, want %v", c.hz, got, c.want)
		}
		if m.bytes != 2*RowBytes*Height+2 {
			t.Fatalf("%d bytes sent, want 30,002", m.bytes)
		}
	}
}

// nullSPI counts nothing and records nothing, for the allocation tests.
type nullSPI struct{}

func (nullSPI) Tx(w, r []byte) error { return nil }

type nullPin struct{}

func (nullPin) High() {}
func (nullPin) Low()  {}

// nullBoard is a board whose BUSY reads low once after every command and high
// otherwise, with a bus that records nothing.
type pulseBusy struct{ n int }

func (b *pulseBusy) Get() bool { b.n++; return b.n%3 != 0 }

func nullBoard() (*SSD1683, Boot, *pulseBusy) {
	busy := &pulseBusy{}
	d := &SSD1683{SPI: nullSPI{}, CS: nullPin{}, DC: nullPin{}, Reset: nullPin{}, Busy: busy, Delay: func(time.Duration) {}}
	boot := Boot{Lines: func() {}, Power: nullPin{}, Reset: nullPin{}, Rail: getter(func() bool { return true }),
		Busy: busy, Restore: func() {}, Delay: func(time.Duration) {}}
	return d, boot, busy
}
