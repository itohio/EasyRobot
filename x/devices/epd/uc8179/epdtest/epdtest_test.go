package epdtest

import (
	"testing"
	"time"
)

// rec is a TB that records instead of failing, to see what a fake reports.
type rec struct{ msgs []string }

func (r *rec) Helper()                   {}
func (r *rec) Fatalf(f string, a ...any) { r.msgs = append(r.msgs, f) }

// send does what a device does: D/C low and a command, D/C high and its data.
func send(w *Wire, cmd byte, data ...byte) {
	w.CS, w.DC = false, false
	_ = w.Tx([]byte{cmd}, nil)
	w.DC = true
	if len(data) > 0 {
		_ = w.Tx(data, nil)
	}
	w.CS = true
}

func TestWireRecordsCommandsWithTheirData(t *testing.T) {
	w := NewWire(t, 0)
	send(w, 0x10, 1, 2, 3)
	send(w, 0x13, 9)
	send(w, 0x12)
	if string(w.Cmds) != "\x10\x13\x12" || len(w.Data) != 3 || string(w.Data[0]) != "\x01\x02\x03" || string(w.Data[1]) != "\x09" || len(w.Data[2]) != 0 {
		t.Fatalf("recorded commands % X, data %v", w.Cmds, w.Data)
	}
}

func TestWireRefusesAWriteWithCSHighAndDataBeforeACommand(t *testing.T) {
	r := &rec{}
	w := NewWire(r, 0)
	_ = w.Tx([]byte{1}, nil) // CS is high
	if len(r.msgs) != 1 {
		t.Fatalf("a write with CS high reported %v", r.msgs)
	}
	w = NewWire(r, 0)
	w.CS, w.DC = false, true
	_ = w.Tx([]byte{1}, nil)
	if len(r.msgs) != 2 {
		t.Fatalf("data before a command reported %v", r.msgs)
	}
}

// BUSY is high for BusyFor reads then low; with LowAfter it is high when idle
// and low for the reads a command holds it.
func TestBusyModels(t *testing.T) {
	w := NewWire(t, 2)
	b := BusyPin{w}
	if !b.Get() || !b.Get() || b.Get() {
		t.Fatal("BusyFor 2: want high, high, low")
	}
	w = NewWire(t, 0)
	w.LowAfter = map[byte]int{0x12: 3}
	b = BusyPin{w}
	if !b.Get() {
		t.Fatal("idle BUSY must be high")
	}
	send(w, 0x12)
	if b.Get() || b.Get() || b.Get() || !b.Get() {
		t.Fatal("a command with LowAfter 3: want three low reads, then high")
	}
}

func TestBootBoardFollowsPowerAndTime(t *testing.T) {
	b, h := NewBootBoard(func(since time.Duration, pulsed bool) bool { return !pulsed || since < 5*time.Millisecond })
	h.Lines()
	h.Reset.Low()
	h.Reset.High()
	if !h.Busy.Get() {
		t.Fatal("BUSY must be high right after RES")
	}
	h.Delay(6 * time.Millisecond)
	if h.Busy.Get() {
		t.Fatal("BUSY must be low 6 ms after RES")
	}
	h.Restore()
	h.Power.Low()
	if h.Rail.Get() {
		t.Fatal("the rail follows the power pin")
	}
	h.Power.High()
	b.CheckEnd(t, 6*time.Millisecond)
}

// 30,000 bytes at 4 MHz are 60 ms of bus time; a refresh of N frames holds BUSY
// low for 43 ms plus 19.8 ms a frame, read from the tables sent.
func TestTimeModelCountsBusAndRefreshTime(t *testing.T) {
	w := NewWire(t, 0)
	w.LowAfter = map[byte]int{}
	m := &TimeModel{Inner: w, W: w, Hz: 4_000_000}
	w.CS, w.DC = false, true
	w.Cmds, w.Data = []byte{0}, [][]byte{nil}
	_ = m.Tx(make([]byte, 30_000), nil)
	if m.SPI != 60*time.Millisecond || m.Bytes != 30_000 {
		t.Fatalf("30,000 bytes took %v for %d bytes, want 60 ms", m.SPI, m.Bytes)
	}
	_ = m.SetBaudRate(10_000_000)
	before := m.SPI
	_ = m.Tx(make([]byte, 30_000), nil)
	if got := m.SPI - before; got != 24*time.Millisecond || len(m.Sets) != 1 {
		t.Fatalf("30,000 bytes at 10 MHz took %v, sets %v, want 24 ms", got, m.Sets)
	}
	for i, frames := range []byte{3, 1, 2, 3, 1} { // table 0x20+i: 01 <frames> 00 00 00 01
		w.DC = false
		_ = m.Tx([]byte{0x20 + byte(i)}, nil)
		w.DC = true
		_ = m.Tx([]byte{0x01, frames, 0, 0, 0, 0x01}, nil)
	}
	w.DC = false
	_ = m.Tx([]byte{0x12}, nil)
	if got, want := w.LowAfter[0x12], 102; got != want || m.Frames != 3 {
		t.Fatalf("refresh holds BUSY low %d ms for %d frames, want %d (43 + 19.8 x 3 rounded) for 3", got, m.Frames, want)
	}
	m.Stuck = true
	_ = m.Tx([]byte{0x12}, nil)
	if w.LowAfter[0x12] != 0 {
		t.Fatal("a stuck refresh must not pull BUSY low")
	}
}
