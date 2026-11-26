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
		{string(AppendPartial(nil, "pause", 4321)), "partial pause t=4321\n"},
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
	f := newFakeShow()
	rec := &logRecorder{buf: make([]byte, 0, 1<<20)}
	f.Show.Log = rec.log
	return f, rec
}

// A press of down gives, in order: the raw level change, the debounced press,
// the action, the refresh, then the raw release and the debounced release.
func TestLogFollowsAPressOfDown(t *testing.T) {
	f, rec := newLoggedShow()
	f.run(100) // scene 1 entered at t=10
	rec.buf = rec.buf[:0]
	f.keys[panel.Down] = false
	f.run(f.t + 50)
	f.keys[panel.Down] = true
	f.run(f.t + 50)
	want := []string{
		"pin 4 0 t=110", // the pass at t=110 reads the key low
		"btn down press",
		"act next scene=2",
		"refresh scene=2 t=130",
		"pin 4 1 t=160", // released at t=150, read on the next pass
		"btn down release",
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
	want := []string{"act pause scene=1", "act step scene=1", "act resume scene=1", "act prev scene=2",
		"act menu-open scene=2", "act menu-move row=1", "act menu-pick scene=1",
		"act menu-open scene=1", "act menu-close scene=1", "act exit scene=1"}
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
	if n := testing.AllocsPerRun(6, func() {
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
