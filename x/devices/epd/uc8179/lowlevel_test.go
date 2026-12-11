package uc8179

import (
	"bytes"
	"errors"
	"testing"
	"time"
)

// The exported seam is the unexported primitives, unchanged: SendCommand is a
// command byte with D/C low and up to five parameters with D/C high, SendData
// is data with D/C high, and the waits poll BUSY every millisecond.
func TestSendCommandAndSendDataPutBytesOnTheWire(t *testing.T) {
	d, w := newDisplay(t, 0)
	d.SendCommand(0x61, 0x01, 0x90, 0x01, 0x2C)
	d.SendCommand(0x12)
	d.SendCommand(0x10)
	d.SendData([]byte{0xAA, 0x55})
	if !bytes.Equal(w.cmds, []byte{0x61, 0x12, 0x10}) {
		t.Fatalf("commands % X, want 61 12 10", w.cmds)
	}
	if !bytes.Equal(w.data[0], []byte{0x01, 0x90, 0x01, 0x2C}) || len(w.data[1]) != 0 || !bytes.Equal(w.data[2], []byte{0xAA, 0x55}) {
		t.Fatalf("data %v, want 61's four parameters, nothing for 12, AA 55 for 10", w.data)
	}
	if !w.cs {
		t.Fatal("CS left low")
	}
}

// What SendCommand sends is what the unexported command sends, byte for byte.
func TestSendCommandIsTheUnexportedCommand(t *testing.T) {
	a, wa := newDisplay(t, 0)
	b, wb := newDisplay(t, 0)
	a.command(cmdResolution, Width>>8, Width&0xFF, Height>>8, Height&0xFF)
	b.SendCommand(cmdResolution, Width>>8, Width&0xFF, Height>>8, Height&0xFF)
	if !bytes.Equal(wa.cmds, wb.cmds) || len(wa.data) != len(wb.data) || !bytes.Equal(wa.data[0], wb.data[0]) {
		t.Fatalf("SendCommand differs from command: % X %v against % X %v", wb.cmds, wb.data, wa.cmds, wa.data)
	}
}

func TestWaitHighLowAndPulseAreTheUnexportedWaits(t *testing.T) {
	// BUSY high from the start: WaitHigh returns at once, WaitLow times out
	d, _ := newDisplay(t, -1)
	if err := d.WaitHigh(3); err != nil {
		t.Fatalf("WaitHigh with BUSY high = %v, want nil", err)
	}
	if err := d.WaitLow(3); !errors.Is(err, ErrBusy) {
		t.Fatalf("WaitLow with BUSY high = %v, want ErrBusy", err)
	}
	// BUSY low for good: WaitHigh times out, WaitLow returns
	d, _ = newDisplay(t, 0)
	if err := d.WaitLow(3); err != nil {
		t.Fatalf("WaitLow with BUSY low = %v, want nil", err)
	}
	if err := d.WaitHigh(3); !errors.Is(err, ErrBusy) {
		t.Fatalf("WaitHigh with BUSY low = %v, want ErrBusy", err)
	}
	// a command that holds BUSY low for 5 reads: the pulse counts them
	d, w := newDisplay(t, 0)
	w.lowAfter = map[byte]int{0x12: 5}
	d.SendCommand(0x12)
	low, err := d.WaitPulse(100)
	if err != nil || low != 5 {
		t.Fatalf("WaitPulse = %d, %v, want 5 low reads and nil", low, err)
	}
	// a pulse that never comes is ErrBusy
	d, w = newDisplay(t, 0)
	w.lowAfter = map[byte]int{}
	if _, err := d.WaitPulse(4); !errors.Is(err, ErrBusy) {
		t.Fatalf("WaitPulse with no pulse = %v, want ErrBusy", err)
	}
}

// The rest of the seam (what the bring-up code and the ladder need to move out
// of this package): each exported name is the unexported one, byte for byte.
func TestWriteRAMWriteRowsAndWriteTablesAreTheUnexportedOnes(t *testing.T) {
	rows := func(y int, dst []byte) {
		for i := range dst {
			dst[i] = byte(y + i)
		}
	}
	a, wa := newDisplay(t, 0)
	b, wb := newDisplay(t, 0)
	a.writeRAM(cmdDataOld, rows)
	a.writeRows(cmdDataNew, 7, rows)
	a.writeTables(&pathDUTables)
	b.WriteRAM(CmdDataOld, rows)
	b.WriteRows(CmdDataNew, 7, rows)
	b.WriteTables(PathDUTables())
	if !bytes.Equal(wa.cmds, wb.cmds) || len(wa.data) != len(wb.data) {
		t.Fatalf("commands % X against % X", wb.cmds, wa.cmds)
	}
	for i := range wa.data {
		if !bytes.Equal(wa.data[i], wb.data[i]) {
			t.Fatalf("data of command %#x differs", wa.cmds[i])
		}
	}
	if got := len(wb.data[0]); got != RowBytes*Height {
		t.Fatalf("WriteRAM sent %d bytes, want the whole plane %d", got, RowBytes*Height)
	}
	if got := len(wb.data[1]); got != 7*RowBytes {
		t.Fatalf("WriteRows(7) sent %d bytes, want %d", got, 7*RowBytes)
	}
}

func TestSendSetupFastStepAndPowerUpAreTheUnexportedOnes(t *testing.T) {
	a, wa := newDisplay(t, 0)
	b, wb := newDisplay(t, 0)
	a.setup(vcomIntervalPartial)
	b.SendSetup(VCOMIntervalPartial)
	if !bytes.Equal(wa.cmds, wb.cmds) || len(wa.data) != len(wb.data) {
		t.Fatalf("setup commands % X against % X", wb.cmds, wa.cmds)
	}
	for i := range wa.data {
		if !bytes.Equal(wa.data[i], wb.data[i]) {
			t.Fatalf("setup parameters of %#x differ", wa.cmds[i])
		}
	}
	// FastStep on a powered controller: both planes, partial mode on over the window, tables, refresh, off
	old, new := planeRow(3, 0, 300), planeRow(4, 100, 110)
	c, wc := newDisplay(t, 0)
	wc.lowAfter = map[byte]int{0x12: 4}
	d, wd := newDisplay(t, 0)
	wd.lowAfter = map[byte]int{0x12: 4}
	setPTL(0, Width-1, 0, Height-1)
	lowC, errC := c.fastStep(old, new, &pathDUTables)
	lowD, errD := d.FastStep(old, new, PathDUTables())
	if errC != nil || errD != nil || lowC != lowD || !bytes.Equal(wc.cmds, wd.cmds) {
		t.Fatalf("FastStep = %d, %v, commands % X; fastStep = %d, %v, % X", lowD, errD, wd.cmds, lowC, errC, wc.cmds)
	}
	// SetPTL and FastPTL: the window of the last SetPTL, 0x90 bytes
	SetPTL(40, 119, 184, 223)
	if got, want := *FastPTL(), [9]byte{0x00, 0x28, 0x00, 0x77, 0x00, 184, 0x00, 223, 0x01}; got != want {
		t.Fatalf("FastPTL = % X, want % X", got, want)
	}
	// Boot.PowerUp is Boot.powerUp
	_, bootA, _, _, _, _ := bootFullFrameBoard(t, postResetLowReads)
	_, bootB, _, _, _, _ := bootFullFrameBoard(t, postResetLowReads)
	offA, onA := bootA.powerUp(true)
	offB, onB := bootB.PowerUp(true)
	if offA != offB || onA != onB {
		t.Fatalf("PowerUp = %v %v, powerUp = %v %v", offB, onB, offA, onA)
	}
}

// The exported names of the controller's commands and limits are the
// unexported constants, so there is one value of each.
func TestExportedCommandNamesAreTheUnexportedConstants(t *testing.T) {
	for _, c := range []struct {
		name      string
		got, want int
	}{
		{"CmdDataOld", CmdDataOld, cmdDataOld}, {"CmdDataNew", CmdDataNew, cmdDataNew},
		{"CmdPowerOn", CmdPowerOn, cmdPowerOn}, {"CmdRefresh", CmdRefresh, cmdRefresh},
		{"CmdAutoSequence", CmdAutoSequence, cmdAutoSequence}, {"CheckA5", CheckA5, checkA5},
		{"CmdPartialWindow", CmdPartialWindow, cmdPartialWindow}, {"CmdPartialIn", CmdPartialIn, cmdPartialIn},
		{"CmdPartialOut", CmdPartialOut, cmdPartialOut}, {"ResetTimeoutMs", ResetTimeoutMs, resetTimeoutMs},
		{"RefreshTimeoutMs", RefreshTimeoutMs, refreshTimeoutMs}, {"VCOMIntervalPartial", VCOMIntervalPartial, vcomIntervalPartial},
		{"PathStepFrames", PathStepFrames, pathStepFrames}, {"PathClearFrames", PathClearFrames, pathClearFrames},
	} {
		if c.got != c.want {
			t.Fatalf("%s = %#x, want %#x", c.name, c.got, c.want)
		}
	}
	row := make([]byte, RowBytes)
	WhiteRow(0, row)
	if !bytes.Equal(row, bytes.Repeat([]byte{0xFF}, RowBytes)) {
		t.Fatalf("WhiteRow = % X", row)
	}
}

// PulseReset is pulseReset: CS high, RES high, low, high, 10 ms each, the same
// delays on the same fake.
func TestPulseResetIsThePulseTheDeviceUses(t *testing.T) {
	var da, db []time.Duration
	a, wa := newDisplay(t, 0)
	b, wb := newDisplay(t, 0)
	a.Delay = func(d time.Duration) { da = append(da, d) }
	b.Delay = func(d time.Duration) { db = append(db, d) }
	a.pulseReset()
	b.PulseReset()
	if !wa.resetLow || !wb.resetLow || !wb.cs {
		t.Fatalf("RES low %v/%v, CS high %v: the pulse did not run", wa.resetLow, wb.resetLow, wb.cs)
	}
	if len(da) != 3 || len(db) != 3 || da[0] != db[0] || da[1] != db[1] || da[2] != db[2] || db[0] != 10*time.Millisecond {
		t.Fatalf("delays %v against %v, want three of 10 ms", db, da)
	}
}

func TestAppendFormats(t *testing.T) {
	var b []byte
	b = AppendUint(b, 0)
	b = append(b, ' ')
	b = AppendUint(b, 40960)
	b = append(b, ' ')
	b = AppendLevel(b, true)
	b = AppendLevel(b, false)
	b = append(b, ' ')
	b = AppendMs(b, 1500*time.Microsecond)
	b = append(b, ' ')
	b = AppendMs(b, -time.Millisecond)
	if got, want := string(b), "0 40960 10 1 -1"; got != want {
		t.Fatalf("got %q, want %q", got, want)
	}
}
