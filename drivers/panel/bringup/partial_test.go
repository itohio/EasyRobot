package bringup

import (
	"bytes"
	"github.com/itohio/EasyRobot/drivers/panel"
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
	"testing"
)

// duTable is one 42-byte DU partial table as the vendor example writes it:
// 01 a 00 00 00 01, then zeros.
func duTable(a byte) []byte {
	t := make([]byte, 42)
	copy(t, []byte{0x01, a, 0x00, 0x00, 0x00, 0x01})
	return t
}

// partialUpdate is the byte stream `pattern partial` calls 1 to 4 must send
// after the reset: the setup (VCOM interval D7), the top-40-rows window, 2000
// white bytes, the five DU tables and the auto sequence. No deep sleep.
var partialUpdate = []struct {
	cmd  byte
	data []byte
}{
	{0x00, []byte{0x3F, 0x4D}},
	{0x01, []byte{0x03, 0x10, 0x3F, 0x3F, 0x03}},
	{0x06, []byte{0x96, 0x96, 0x29}},
	{0x30, []byte{0x09}},
	{0x61, []byte{0x01, 0x90, 0x01, 0x2C}},
	{0x82, []byte{0x05}},
	{0x50, []byte{0xD7}},
	{0x60, []byte{0x22}},
	{0xE3, []byte{0x88}},
	{0x44, []byte{0x00, 0x31}},
	{0x45, []byte{0x00, 0x00, 0x27, 0x00}},
	{0x4E, []byte{0x00}},
	{0x4F, []byte{0x00, 0x00}},
	{0x13, bytes.Repeat([]byte{0xFF}, 2000)},
	{0x20, duTable(0x14)},
	{0x21, duTable(0x14)},
	{0x22, duTable(0x94)},
	{0x23, duTable(0x54)},
	{0x24, duTable(0x14)},
	{0x17, []byte{0xA5}},
}

func checkPartialStream(t *testing.T, w *wire) {
	t.Helper()
	if len(w.Cmds) != len(partialUpdate) {
		t.Fatalf("commands % X, want %d partial commands", w.Cmds, len(partialUpdate))
	}
	for i, c := range partialUpdate {
		if w.Cmds[i] != c.cmd {
			t.Fatalf("command %d = %#02x, want %#02x (all: % X)", i, w.Cmds[i], c.cmd, w.Cmds)
		}
		if !bytes.Equal(w.Data[i], c.data) {
			t.Fatalf("command %#02x data % X, want % X", c.cmd, w.Data[i], c.data)
		}
	}
}

func TestPartialTopSequence(t *testing.T) {
	d, w := newDisplay(t, 0)
	w.LowAfter = activeLow
	lowMs, err := PartialTopD(d)
	if err != nil {
		t.Fatal(err)
	}
	if lowMs != 3000 {
		t.Fatalf("refresh low for %d ms, want 3000", lowMs)
	}
	checkPartialStream(t, w)
}

// TestPartialCounter runs `pattern partial` six times: calls 1 to 4 are the
// partial, call 5 is the full body with the count back to 0, call 6 starts
// counting again.
func TestPartialCounter(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	var c PartialCounter
	want := []string{
		"ok partial low_ms=3000 count=1\n",
		"ok partial low_ms=3000 count=2\n",
		"ok partial low_ms=3000 count=3\n",
		"ok partial low_ms=3000 count=4\n",
		"ok full low_ms=3000 count=0\n",
		"ok partial low_ms=3000 count=1\n",
	}
	for i, wantLine := range want {
		w.Cmds, w.Data = nil, nil
		var buf [64]byte
		got := string(AppendPartial(buf[:0], c.Pattern(boot, d, HalfBlackRow)))
		if got != wantLine {
			t.Fatalf("call %d answered %q, want %q", i+1, got, wantLine)
		}
		if i == 4 {
			if !bytes.Equal(w.Cmds, fullUpdateCmds()) {
				t.Fatalf("call 5 commands % X, want the full body % X", w.Cmds, fullUpdateCmds())
			}
			checkHalfFrame(t, 0x13, w.Data[10])
			continue
		}
		checkPartialStream(t, w)
	}
}

// noRefresh is a BUSY that no command pulls low: every refresh answers
// `err busy`.
var noRefresh = map[byte]int{}

// partialCall runs one `pattern partial` call with a refresh that works (ok)
// or never pulls BUSY low, and returns its answer.
func partialCall(c *PartialCounter, boot uc8179.Boot, d *uc8179.Device, w *wire, ok bool) string {
	w.LowAfter = noRefresh
	if ok {
		w.LowAfter = activeLow
	}
	var buf [64]byte
	return string(AppendPartial(buf[:0], c.Pattern(boot, d, HalfBlackRow)))
}

// TestPartialCounterErrBusyLeavesCount: a partial or a fifth-call full update
// that answers `err busy` leaves the count where it was.
func TestPartialCounterErrBusyLeavesCount(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	var c PartialCounter
	steps := []struct {
		ok   bool
		want string
	}{
		{false, "err busy low_ms=0 count=0\n"},
		{true, "ok partial low_ms=3000 count=1\n"},
		{false, "err busy low_ms=0 count=1\n"},
		{true, "ok partial low_ms=3000 count=2\n"},
		{true, "ok partial low_ms=3000 count=3\n"},
		{true, "ok partial low_ms=3000 count=4\n"},
		{false, "err busy low_ms=0 count=4\n"}, // the full update failed
		{true, "ok full low_ms=3000 count=0\n"},
		{true, "ok partial low_ms=3000 count=1\n"},
	}
	for i, s := range steps {
		if got := partialCall(&c, boot, d, w, s.ok); got != s.want {
			t.Fatalf("call %d answered %q, want %q", i+1, got, s.want)
		}
	}
}

// TestPatternFullResetsCount: `pattern full` that answers `ok full` sets the
// count to 0 and sends the full body; one that answers `err busy` leaves it.
func TestPatternFullResetsCount(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	var c PartialCounter
	full := func(ok bool) error {
		w.LowAfter = noRefresh
		if ok {
			w.LowAfter = activeLow
		}
		w.Cmds, w.Data = nil, nil
		_, err := c.Full(boot, d, HalfBlackRow)
		if !bytes.Equal(w.Cmds, fullUpdateCmds()) {
			t.Fatalf("pattern full commands % X, want the full body % X", w.Cmds, fullUpdateCmds())
		}
		return err
	}
	partialCall(&c, boot, d, w, true)
	partialCall(&c, boot, d, w, true)
	if err := full(false); err == nil {
		t.Fatal("full update without a refresh pulse answered ok")
	}
	if got := partialCall(&c, boot, d, w, true); got != "ok partial low_ms=3000 count=3\n" {
		t.Fatalf("after a failed full update the partial answered %q, want count=3", got)
	}
	if err := full(true); err != nil {
		t.Fatal(err)
	}
	if got := partialCall(&c, boot, d, w, true); got != "ok partial low_ms=3000 count=1\n" {
		t.Fatalf("after an ok full update the partial answered %q, want count=1", got)
	}
}

func TestAppendPartialBusy(t *testing.T) {
	r := PartialResult{LowMs: 0, Count: 2, Err: uc8179.ErrBusy}
	if got := string(AppendPartial(nil, r)); got != "err busy low_ms=0 count=2\n" {
		t.Fatalf("busy answer %q", got)
	}
}

func TestParsePartial(t *testing.T) {
	var r panel.LineReader
	if got := feed(&r, "pattern partial\n"); len(got) != 1 || got[0] != panel.CommandPartial {
		t.Fatalf("got %v, want [panel.CommandPartial]", got)
	}
}

// TestPatternPageSetsThePartialCount: a `pattern page` that answers ok sets the
// partial count to 0, one that answers err busy leaves it. (The stream it sends
// is the driver's TestPatternPage.)
func TestPatternPageSetsThePartialCount(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	var c PartialCounter
	partialCall(&c, boot, d, w, true)
	partialCall(&c, boot, d, w, true)

	w.LowAfter = noRefresh
	lowMs, err := c.Full(boot, d, PageRow)
	if got := string(AppendPage(nil, lowMs, err)); got != "err busy low_ms=0\n" {
		t.Fatalf("failed page answered %q", got)
	}
	if got := partialCall(&c, boot, d, w, true); got != "ok partial low_ms=3000 count=3\n" {
		t.Fatalf("after err busy the partial answered %q, want count=3", got)
	}

	w.LowAfter = activeLow
	lowMs, err = c.Full(boot, d, PageRow)
	if got := string(AppendPage(nil, lowMs, err)); got != "ok page low_ms=3000\n" {
		t.Fatalf("page answered %q", got)
	}
	if got := partialCall(&c, boot, d, w, true); got != "ok partial low_ms=3000 count=1\n" {
		t.Fatalf("after ok page the partial answered %q, want count=1", got)
	}
}
