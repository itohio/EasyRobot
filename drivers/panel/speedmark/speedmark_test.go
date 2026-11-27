package speedmark

import (
	"bytes"
	"reflect"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179/epdtest"
)

// runLogged runs the plan on a fake and returns the commands the wire saw in each
// UpdateChanged (index 0 is step 1), the log and the result.
func runLogged(t *testing.T, f *fake) (perStep [][]int, r Result) {
	e := f.env()
	var starts []int
	say := e.Say
	e.Say = func(l []byte) {
		say(l)
		if strings.HasPrefix(string(l), "speedmark step=") || strings.HasPrefix(string(l), "err busy speedmark step=") {
			starts = append(starts, len(f.w.Cmds))
		}
	}
	r = Run(e)
	// each step's commands are those since the previous step line (or the page)
	for i, end := range starts {
		begin := 0
		if i > 0 {
			begin = starts[i-1]
		} else {
			// the first step starts after the page's last command (deep sleep)
			for j := end - 1; j >= 0; j-- {
				if f.w.Cmds[j] == 0x07 {
					begin = j + 1
					break
				}
			}
		}
		var idx []int
		for j := begin; j < end; j++ {
			idx = append(idx, j)
		}
		perStep = append(perStep, idx)
	}
	return
}

// The walk: ten steps in Fast2 then ten in Fast1, the mark going 8 px right each
// step from x 24, so its left edge is 24 to 176 before the steps and 184 after
// the last, byte aligned throughout (a 40 px mark spans five whole byte columns).
func TestStepSequence(t *testing.T) {
	steps := Steps()
	if len(steps) != 20 {
		t.Fatalf("%d steps, want 20", len(steps))
	}
	for i, s := range steps {
		wantMode := uc8179.ModeFast2
		if i >= 10 {
			wantMode = uc8179.ModeFast1
		}
		if s.N != i+1 || s.Mode != wantMode || s.X != 24+8*i || s.X%8 != 0 {
			t.Fatalf("step %d = %+v, want N %d mode %d x %d", i, s, i+1, wantMode, 24+8*i)
		}
	}
	if last := steps[19]; last.X+StepPx+MarkW > uc8179.Width {
		t.Fatalf("the mark leaves the glass: %+v", last)
	}
}

// The page: a 1 px grid every 10 px and a corner label; the mark is black over it
// in rows 140 to 163 and nowhere else; two frames one step apart differ only in
// the byte column the mark leaves and the one it enters.
func TestPageAndMarkRows(t *testing.T) {
	var row [uc8179.RowBytes]byte
	PageRow(0, row[:])
	if !bytes.Equal(row[:], make([]byte, uc8179.RowBytes)) {
		t.Fatal("row 0 (a multiple of 10) is not all black")
	}
	PageRow(5, row[:])
	// grid columns at x = 0, 10, 20, ... in a non-grid row: bit set (white) elsewhere
	for x := 0; x < uc8179.Width; x++ {
		black := x%10 == 0 || x < 32 // the label's block covers x 0-31 in rows 0-15
		if y := 5; y >= 4 && y < 12 && x >= 8 && x < 16 {
			black = false // the notch: white, grid column included
		}
		if (row[x/8]>>(7-x%8)&1 == 0) != black {
			t.Fatalf("row 5 x=%d: black %v, want %v", x, row[x/8]>>(7-x%8)&1 == 0, black)
		}
	}
	PageRow(105, row[:])
	for x := 0; x < uc8179.Width; x++ {
		if (row[x/8]>>(7-x%8)&1 == 0) != (x%10 == 0) {
			t.Fatalf("row 105 x=%d is wrong", x)
		}
	}
	// the mark
	for _, y := range []int{139, 140, 141, 163, 164} {
		MarkRows(40)(y, row[:])
		inRows := y >= MarkY && y < MarkY+MarkH
		for x := 40; x < 80; x++ {
			if (row[x/8]>>(7-x%8)&1 == 0) != (inRows || x%10 == 0 || y%10 == 0) {
				t.Fatalf("mark rows y=%d x=%d wrong", y, x)
			}
		}
	}
	// frames one step apart differ only in two byte columns, in rows 141 to 163
	// (rows 140, 150, 160 are grid rows, black either way)
	var a, b [uc8179.RowBytes]byte
	for y := 0; y < uc8179.Height; y++ {
		MarkRows(40)(y, a[:])
		MarkRows(48)(y, b[:])
		for i := range a {
			differs := a[i] != b[i]
			want := y > MarkY && y < MarkY+MarkH && y%10 != 0 && (i == 5 || i == 10)
			if differs != want {
				t.Fatalf("y=%d byte %d differs=%v, want %v", y, i, differs, want)
			}
		}
	}
}

// The window per step, from the commands the wire saw: step 1 follows a full
// refresh, so the controller's RAM is unknown and the window is the whole glass;
// every other step's window is the old and new mark's byte columns joined with the
// last step's (the controller holds the last planes), seven byte columns, X-8 to
// X+47, over the changed rows 141 to 163: only the two rectangles of the mark.
func TestWindowPerStep(t *testing.T) {
	f := newFake(t)
	per, r := runLogged(t, f)
	if r.Aborted || r.Done != 20 || len(per) != 20 {
		t.Fatalf("run: %+v, %d steps seen", r, len(per))
	}
	win := func(step int) []byte {
		for _, j := range per[step] {
			if f.w.Cmds[j] == 0x90 {
				return f.w.Data[j]
			}
		}
		t.Fatalf("step %d sent no window", step+1)
		return nil
	}
	if got, want := win(0), []byte{0x00, 0x00, 0x01, 0x8F, 0x00, 0x00, 0x01, 0x2B, 0x01}; !bytes.Equal(got, want) {
		t.Fatalf("step 1 window % X, want the whole glass % X", got, want)
	}
	for i := 1; i < 20; i++ {
		x := 24 + 8*i // the mark's left edge before step i+1
		x0, x1 := x-8, x+47
		want := []byte{byte(x0 >> 8), byte(x0), byte(x1 >> 8), byte(x1), 0x00, 141, 0x00, 163, 0x01}
		if got := win(i); !bytes.Equal(got, want) {
			t.Fatalf("step %d window % X, want % X", i+1, got, want)
		}
	}
}

// Bytes per step, from the bus: a steady step is 552 bytes: 11 command bytes (partial
// in, window, the two planes, the five tables, refresh, partial out), the window's 9, two
// planes of 7 byte columns x 23 rows = 161 bytes and the five tables' 210. Step 1 writes
// the whole glass (two planes of 15,000 bytes) after the power-up.
func TestBytesPerStep(t *testing.T) {
	f := newFake(t)
	_, r := runLogged(t, f)
	const steady = 11 + 9 + 2*7*23 + 5*42
	if steady != 552 {
		t.Fatalf("the derivation gives %d", steady)
	}
	for i, b := range r.Bytes {
		if i == 0 {
			if b < 2*15000 || b > 2*15000+600 {
				t.Fatalf("step 1 sent %d bytes, want the whole glass (30,000 and the power-up)", b)
			}
			continue
		}
		if b != steady {
			t.Fatalf("step %d sent %d bytes, want %d", i+1, b, steady)
		}
	}
}

// The predicted BUSY low time is the SPEED-1 model: 43 ms and 19.8 ms a frame:
// 83 ms in Fast2 (2 frames), 63 ms in Fast1 (1 frame); the mode switches after step
// 10 with a 3 s hold, on a bus set to 10 MHz.
func TestModesAndTables(t *testing.T) {
	f := newFake(t)
	per, r := runLogged(t, f)
	for i, low := range r.LowMs {
		want := 83
		if i >= 10 {
			want = 63
		}
		if low != want {
			t.Fatalf("step %d low_ms %d, want %d", i+1, low, want)
		}
	}
	tables := func(step int) [][]byte {
		var out [][]byte
		for _, j := range per[step] {
			if c := f.w.Cmds[j]; c >= 0x20 && c <= 0x24 {
				out = append(out, f.w.Data[j][:6])
			}
		}
		return out
	}
	// Mode.fill: VCOM, WW and BB hold, BW clears (bit 7), WB blackens (bit 6), `01 phase 00 00 00 01`
	fast2 := [][]byte{{1, 2, 0, 0, 0, 1}, {1, 2, 0, 0, 0, 1}, {1, 0x82, 0, 0, 0, 1}, {1, 0x42, 0, 0, 0, 1}, {1, 2, 0, 0, 0, 1}}
	fast1 := [][]byte{{1, 1, 0, 0, 0, 1}, {1, 1, 0, 0, 0, 1}, {1, 0x81, 0, 0, 0, 1}, {1, 0x41, 0, 0, 0, 1}, {1, 1, 0, 0, 0, 1}}
	for i := 0; i < 20; i++ {
		want := fast2
		if i >= 10 {
			want = fast1
		}
		if got := tables(i); !reflect.DeepEqual(got, want) {
			t.Fatalf("step %d tables % X, want % X", i+1, got, want)
		}
	}
	if !reflect.DeepEqual(f.holds, []int{3, 3}) {
		t.Fatalf("holds %v, want 3 s after Fast2 and 3 s after Fast1", f.holds)
	}
	for _, hz := range f.model.Sets {
		if hz != 10_000_000 {
			t.Fatalf("the bus was set to %d Hz, want 10 MHz", hz)
		}
	}
	if len(f.model.Sets) == 0 {
		t.Fatal("the bus clock was never set")
	}
}

// The log: one line per step with its mode, mark position, bytes and BUSY low
// time, `hold` lines between the modes and at the end, a full clear and `speedmark
// done` last.
func TestLog(t *testing.T) {
	f := newFake(t)
	runLogged(t, f)
	var steps []string
	for _, l := range f.log {
		if strings.HasPrefix(l, "speedmark step=") {
			steps = append(steps, l[:strings.Index(l, " t=")])
		}
	}
	if len(steps) != 20 || steps[0] != "speedmark step=1 mode=fast2 x=24 bytes=30259 low_ms=83" ||
		steps[1] != "speedmark step=2 mode=fast2 x=32 bytes=552 low_ms=83" ||
		steps[10] != "speedmark step=11 mode=fast1 x=104 bytes=552 low_ms=63" ||
		steps[19] != "speedmark step=20 mode=fast1 x=176 bytes=552 low_ms=63" {
		t.Fatalf("step lines %q", steps)
	}
	if f.log[0] != "speedmark clear low_ms=1151\n" || f.log[1] != "speedmark page low_ms=1151\n" {
		t.Fatalf("the first lines %q", f.log[:2])
	}
	if last := f.log[len(f.log)-1]; !strings.HasPrefix(last, "speedmark done t=") {
		t.Fatalf("last line %q", last)
	}
	holds := 0
	for _, l := range f.log {
		if strings.HasPrefix(l, "speedmark hold s=3 t=") {
			holds++
		}
	}
	if holds != 2 {
		t.Fatalf("%d hold lines, want 2", holds)
	}
}

// The guard: a refresh over 2000 ms (or an error) prints `speedmark abort step=N
// low_ms=L`, skips the remaining steps and holds, does one full clear and prints done.
func TestAbortOverTwoSeconds(t *testing.T) {
	f := newFake(t)
	f.slowAt, f.slowMs = 5, 2500
	_, r := runLogged(t, f)
	if !r.Aborted || r.Done != 4 {
		t.Fatalf("result %+v, want aborted after 4 steps", r)
	}
	var lines []string
	for _, l := range f.log {
		lines = append(lines, strings.TrimSuffix(l, "\n"))
	}
	n := len(lines)
	if !strings.HasPrefix(lines[n-3], "speedmark step=5 ") || lines[n-2] != "speedmark abort step=5 low_ms=2500" && !strings.HasPrefix(lines[n-2], "speedmark abort step=5 low_ms=") {
		t.Fatalf("the log ends %q", lines[n-4:])
	}
	if !strings.HasPrefix(lines[n-1], "speedmark done t=") {
		t.Fatalf("the log ends %q", lines[n-2:])
	}
	if len(f.holds) != 0 {
		t.Fatalf("holds after an abort: %v", f.holds)
	}
	for _, l := range lines {
		if strings.HasPrefix(l, "speedmark step=6 ") {
			t.Fatal("a step ran after the abort")
		}
	}
	// the one full clear after the abort: the last 0x17 refresh follows the last step's 0x12.
	last12, last17 := -1, -1
	for j, c := range f.w.Cmds {
		switch c {
		case 0x12:
			last12 = j
		case 0x17:
			last17 = j
		}
	}
	if last17 < last12 {
		t.Fatal("no full clear after the aborted step")
	}
	if count := bytes.Count(f.w.Cmds[last12:], []byte{0x17}); count != 1 {
		t.Fatalf("%d full refreshes after the aborted step, want 1", count)
	}
	// and an error at a page refresh stops before any step
	g := newFake(t)
	g.w.LowAfter[0x17] = 0 // the page's refresh never pulls BUSY low
	res := Run(g.env())
	if !res.Aborted || res.Done != 0 {
		t.Fatalf("a failed page: %+v", res)
	}
}

var _ = epdtest.NoDelay

// TestPredictedTable prints the predicted bytes and BUSY low time of every step
// (go test -v -run PredictedTable): the table of the report. It is the fake bus
// and the SPEED-1 timing model, not a measurement.
func TestPredictedTable(t *testing.T) {
	f := newFake(t)
	_, r := runLogged(t, f)
	t.Logf("step mode  mark x -> x+8   bytes  low_ms")
	for i, s := range Steps() {
		t.Logf("%4d %-5s %4d -> %-4d %7d %6d", s.N, ModeName(s.Mode), s.X, s.X+StepPx, r.Bytes[i], r.LowMs[i])
	}
	sum := 0
	for _, l := range r.LowMs {
		sum += l
	}
	if sum != 10*83+10*63 {
		t.Fatalf("BUSY total %d ms, want %d", sum, 10*83+10*63)
	}
}
