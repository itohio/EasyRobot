package demo

import (
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/drivers/panel"
)

// The serial log of the keys (PANEL-BTN-2): one line per fact, ASCII, newline
// ended, built into a fixed buffer.

func TestKeysLine(t *testing.T) {
	// GPIO.IN bit n is GPIO n: bits 1 (exit), 2 (menu), 4 (down), 6 (up) high,
	// bit 5 (confirm) low. IO_MUX words 0x1b00 are GPIO function, input
	// enable, drive 2 and the pull-up.
	r := KeyReport{In: 1<<1 | 1<<2 | 1<<4 | 1<<6 | 1<<30}
	for b := range r.Mux {
		r.Mux[b] = 0x1b00
	}
	r.Mux[panel.Confirm] = 0x1a00
	got := string(AppendKeys(nil, "1e871360", 12345, r))
	want := "keys t=12345 id=1e871360 mode=pullup in=40000056 menu2=1 exit1=1 down4=1 confirm5=0 up6=1 mux2=00001b00 mux1=00001b00 mux4=00001b00 mux5=00001a00 mux6=00001b00\n"
	if got != want {
		t.Fatalf("keys line\n got %q\nwant %q", got, want)
	}
}

func TestEventLines(t *testing.T) {
	for _, c := range []struct{ got, want string }{
		{string(AppendPin(nil, 4, false, 1500)), "pin 4 0 t=1500\n"},
		{string(AppendPin(nil, 6, true, 0)), "pin 6 1 t=0\n"},
		{string(AppendBtn(nil, panel.Menu, panel.Press)), "btn menu press\n"},
		{string(AppendBtn(nil, panel.Exit, panel.Release)), "btn exit release\n"},
		{string(AppendBtn(nil, panel.Down, panel.Press)), "btn down press\n"},
		{string(AppendBtn(nil, panel.Confirm, panel.Release)), "btn confirm release\n"},
		{string(AppendBtn(nil, panel.Up, panel.Press)), "btn up press\n"},
		{string(AppendAct(nil, "next", SceneType)), "act next scene=2\n"},
		{string(AppendAct(nil, "prev", SceneTitle)), "act prev scene=1\n"},
		{string(AppendAct(nil, "pause", SceneTitle)), "act pause scene=1\n"},
		{string(AppendAct(nil, "resume", SceneType)), "act resume scene=2\n"},
		{string(AppendAct(nil, "step", SceneType)), "act step scene=2\n"},
		{string(AppendAct(nil, "exit", SceneTitle)), "act exit scene=1\n"},
		{string(AppendAct(nil, "menu-open", SceneType)), "act menu-open scene=2\n"},
		{string(AppendAct(nil, "menu-pick", SceneTitle)), "act menu-pick scene=1\n"},
		{string(AppendAct(nil, "menu-close", SceneType)), "act menu-close scene=2\n"},
		{string(AppendMove(nil, 1)), "act menu-move row=2\n"},
		{string(AppendPartial(nil, "pause", 4321, 297)), "partial pause t=4321 ms=297\n"},
		{string(AppendPartial(nil, "boids", 10, 5)), "partial boids t=10 ms=5\n"},
		{string(AppendRefresh(nil, SceneMenu, 7)), "refresh menu t=7\n"},
		{string(AppendIgnored(nil, panel.Down, "boot-held")), "ignored down boot-held\n"},
		{string(AppendRefresh(nil, SceneType, 98765)), "refresh scene=2 t=98765\n"},
	} {
		if c.got != c.want {
			t.Fatalf("got %q, want %q", c.got, c.want)
		}
	}
}

// logRecorder keeps every logged line, copied into room reserved up front so
// recording itself never allocates.
type logRecorder struct{ buf []byte }

func (l *logRecorder) log(line []byte) { l.buf = append(l.buf, line...) }
func (l *logRecorder) lines() []string {
	return strings.Split(strings.TrimSuffix(string(l.buf), "\n"), "\n")
}

func newLoggedShow() (*fakeShow, *logRecorder) {
	f := newFakeShow().withPartial()
	rec := &logRecorder{buf: make([]byte, 0, 1<<20)}
	f.Show.Log = rec.log
	return f, rec
}

// A press of down gives, in order: the raw level change, the debounced press,
// the raw release and the debounced release, and at once the gesture, the
// action and the refresh (doubles are off: no window to wait out).
func TestLogFollowsAPressOfDown(t *testing.T) {
	f, rec := newLoggedShow()
	f.run(100) // scene 1 entered at t=10
	rec.buf = rec.buf[:0]
	f.keys[panel.Down] = false
	f.run(f.t + 50)
	f.keys[panel.Down] = true
	f.run(f.t + 100)
	want := []string{
		"pin 4 0 t=110", // the pass at t=110 reads the key low
		"btn down press",
		"pin 4 1 t=160", // released at t=150, read on the next pass
		"btn down release",
		"act gesture down short", // at the debounced release, t=180
		"act next scene=2",
		"refresh scene=2 t=180",
	}
	got := rec.lines()
	if len(got) != len(want) {
		t.Fatalf("log %q, want %d lines %q", got, len(want), want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("line %d = %q, want %q (all %q)", i+1, got[i], want[i], got)
		}
	}
}

func TestLogNamesEveryAction(t *testing.T) {
	f, rec := newLoggedShow()
	f.run(100)
	rec.buf = rec.buf[:0]
	f.press(panel.Confirm, 100)
	f.press(panel.Down, 100) // paused: a step
	f.press(panel.Confirm, 100)
	f.press(panel.Up, 100)      // prev: scene 2
	f.press(panel.Menu, 100)    // open, from scene 2
	f.press(panel.Down, 100)    // row 1
	f.press(panel.Confirm, 100) // pick scene 1
	f.press(panel.Menu, 100)    // open, from scene 1
	f.press(panel.Menu, 100)    // close
	f.press(panel.Exit, 100)
	var acts []string
	for _, l := range rec.lines() {
		if strings.HasPrefix(l, "act ") {
			acts = append(acts, l)
		}
	}
	pairs := []struct{ gesture, act string }{
		{"confirm", "act pause scene=1"}, {"down", "act step scene=1"}, {"confirm", "act resume scene=1"},
		{"up", "act prev scene=6"}, {"menu", "act menu-open scene=6"}, {"down", "act menu-move row=1"},
		{"confirm", "act menu-pick scene=1"}, {"menu", "act menu-open scene=1"}, {"menu", "act menu-close scene=1"},
		{"exit", "act exit scene=1"},
	}
	var want []string // every action line is preceded by its gesture line
	for _, p := range pairs {
		want = append(want, "act gesture "+p.gesture+" short", p.act)
	}
	if len(acts) != len(want) {
		t.Fatalf("acts %q, want %q", acts, want)
	}
	for i := range want {
		if acts[i] != want[i] {
			t.Fatalf("act %d = %q, want %q", i+1, acts[i], want[i])
		}
	}
	for _, l := range []string{"partial pause t=", "partial resume t=", "partial menu t=", "refresh menu t="} {
		if !strings.Contains(string(rec.buf), l) {
			t.Fatalf("log has no %q line: %q", l, rec.lines())
		}
	}
}

func TestLogNamesAKeyHeldAtBoot(t *testing.T) {
	f := newFakeShowWith([]panel.Button{panel.Down})
	rec := &logRecorder{buf: make([]byte, 0, 1<<16)}
	f.Show.Log = rec.log
	f.run(500)
	if !strings.Contains(string(rec.buf), "btn down press\nignored down boot-held\n") {
		t.Fatalf("log %q does not name the press of the key held at boot as ignored", rec.lines())
	}
}

// The keys line goes out at the first pass and then every 5 s, from the
// register reader the firmware supplies.
func TestKeysLineIsRepeated(t *testing.T) {
	f, rec := newLoggedShow()
	reads := 0
	f.Show.Report = func() KeyReport { reads++; return KeyReport{In: 1<<1 | 1<<2 | 1<<4 | 1<<5 | 1<<6} }
	f.Show.ID = "abc"
	f.run(12000)
	n := strings.Count(string(rec.buf), "keys t=")
	if n != 3 || reads != 3 { // at the first pass (t=10), 5010 and 10010
		t.Fatalf("%d keys lines, %d reads in 12 s, want 3 and 3 (first pass, then every 5 s): %q", n, reads, rec.lines())
	}
	if !strings.HasPrefix(string(rec.buf), "keys t=10 id=abc mode=pullup in=00000076 ") {
		t.Fatalf("first line %q", rec.lines()[0])
	}
}

func TestLoggingAllocatesNothing(t *testing.T) {
	f, rec := newLoggedShow()
	f.Show.Report = func() KeyReport { return KeyReport{In: 0x76} }
	f.run(100)
	if n := allocsPerRun(6, func() {
		rec.buf = rec.buf[:0]
		f.keys[panel.Down] = false
		f.run(f.t + 60)
		f.keys[panel.Down] = true
		f.run(f.t + 60)
		f.press(panel.Confirm, 60)
		f.press(panel.Confirm, 60)
		f.press(panel.Menu, 60)
		f.run(f.t + 5100) // a keys line
	}); n != 0 {
		t.Fatalf("a loop with logging on allocates %v times, want 0", n)
	}
}

// The serial lines carry the run numbers (Title 1, Type 2, Picture 3, Widgets 4,
// Life 5, Boids 6).
func TestLogCarriesRunNumbers(t *testing.T) {
	f, rec := newLoggedShow()
	f.run(100)
	rec.buf = rec.buf[:0]
	for i := 0; i < 5; i++ {
		f.press(panel.Down, 100)
	}
	var got []string
	for _, l := range rec.lines() {
		if strings.HasPrefix(l, "refresh scene=") {
			got = append(got, l[:len("refresh scene=1")])
		}
	}
	want := []string{"refresh scene=2", "refresh scene=3", "refresh scene=4", "refresh scene=5", "refresh scene=6"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("refresh lines %q, want %q", got, want)
	}
}

// Life and Boids log every step as a `partial` line with its start and how
// long the update took, so a capture shows the step time.
func TestLogHasAPartialLinePerAnimationStep(t *testing.T) {
	f, rec := newLoggedShow()
	f.run(100)
	for i := 0; i < 4; i++ {
		f.press(panel.Down, 100) // Type, Picture, Widgets, Life
	}
	rec.buf = rec.buf[:0]
	f.run(f.t + 1000)
	n := strings.Count(string(rec.buf), "partial life t=")
	if n < 2 || n > 4 || !strings.Contains(string(rec.buf), " ms=0\n") {
		t.Fatalf("%d partial life lines in 1 s (want 3 at 330 ms), log %q", n, rec.lines())
	}
	for i := 0; i < 1; i++ {
		f.press(panel.Down, 100) // Boids
	}
	rec.buf = rec.buf[:0]
	f.run(f.t + 1000)
	if n := strings.Count(string(rec.buf), "partial boids t="); n < 2 || n > 4 {
		t.Fatalf("%d partial boids lines in 1 s, want about 3", n)
	}
}

// A press that finds its key's one queue slot taken (the key was already
// pressed during the same refresh) is dropped and logged `ignored <name>
// queued`. Three presses of down inside one refresh give one `act next`: the
// first is queued, the second and the third are dropped, so two `ignored down
// queued` lines, each right after its `btn down press`.
func TestLogNamesAPressDroppedFromAFullQueueSlot(t *testing.T) {
	f, rec := newLoggedShow()
	f.refreshMs = 2300
	f.during = func(ms uint32) {
		if f.refreshes != 0 {
			return
		}
		switch ms {
		case 300, 700, 1100: // three presses, 100 ms each, inside the first refresh
			f.keys[panel.Down] = false
		case 400, 900, 1400:
			f.keys[panel.Down] = true
		}
	}
	f.run(10) // the first pass: scene 1 enters, then the queued gesture is applied
	var lines []string
	for _, l := range rec.lines() {
		if l == "btn down press" || l == "ignored down queued" || strings.HasPrefix(l, "act ") {
			lines = append(lines, l)
		}
	}
	want := []string{"btn down press", "btn down press", "ignored down queued", "btn down press", "ignored down queued", "act gesture down short", "act next scene=2"}
	if strings.Join(lines, "|") != strings.Join(want, "|") {
		t.Fatalf("lines %q, want %q", lines, want)
	}
	if n := strings.Count(string(rec.buf), "act next"); n != 1 {
		t.Fatalf("%d `act next` for three presses in one refresh, want 1", n)
	}
}

func TestLogLineForADroppedPress(t *testing.T) {
	if got, want := string(AppendIgnored(nil, panel.Confirm, "queued")), "ignored confirm queued\n"; got != want {
		t.Fatalf("got %q, want %q", got, want)
	}
}

// The dropped-press line is built into the fixed buffer like the others: a
// whole refresh with three presses inside it, repeated, allocates nothing.
func TestDroppedPressLogAllocatesNothing(t *testing.T) {
	f, rec := newLoggedShow()
	f.refreshMs = 2300
	f.run(20)
	start := f.refreshes
	f.during = func(ms uint32) {
		if f.refreshes != start { // only the refresh the dwell starts, not the ones the presses cause
			return
		}
		switch ms {
		case 100, 600, 1100: // three presses 500 ms apart: three shorts
			f.keys[panel.Up] = false
		case 200, 700, 1200:
			f.keys[panel.Up] = true
		}
	}
	if n := allocsPerRun(4, func() {
		rec.buf = rec.buf[:0]
		start = f.refreshes
		f.t += 10000 // the dwell has run out: this Step refreshes, and the presses land inside it
		f.Step()
		f.run(f.t + 500)
	}); n != 0 {
		t.Fatalf("a refresh with a dropped press allocates %v times, want 0", n)
	}
	if !strings.Contains(string(rec.buf), "ignored up queued") {
		t.Fatalf("the last run logged no dropped press: %q", rec.lines())
	}
}
