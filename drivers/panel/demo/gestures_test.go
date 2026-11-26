package demo

import (
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/drivers/panel"
)

// The keys go through tinygui's gesture detector (Long at 600 ms, doubles off):
// a short press acts at its release, a long press while the key is held, and
// every other long does nothing; two quick presses are two shorts.

func has(rec *logRecorder, line string) bool {
	return strings.Contains(string(rec.buf), line+"\n")
}

func count(rec *logRecorder, line string) int {
	return strings.Count(string(rec.buf), line+"\n")
}

// A press and release 100 ms apart is a Short; a press held 700 ms is a Long
// that fires while the key is still held (600 ms in); two presses 100 ms apart
// are two Shorts, never a Double.
func TestGesturesShortLongAndTwoShorts(t *testing.T) {
	f, rec := newLoggedShow()
	f.run(1000)
	rec.buf = rec.buf[:0]

	// Short: nothing while held, the gesture at the release (20 ms debounce).
	f.keys[panel.Down] = false
	f.run(f.t + 100)
	if has(rec, "act gesture down short") {
		t.Fatalf("a short press was a gesture while still held")
	}
	f.keys[panel.Down] = true
	f.run(f.t + 50)
	if !has(rec, "act gesture down short") {
		t.Fatalf("no short gesture 50 ms after the release: %q", rec.lines())
	}

	// Long: fires while held.
	rec.buf = rec.buf[:0]
	f.keys[panel.Menu] = false
	f.run(f.t + 560)
	if has(rec, "act gesture-unmapped menu long") {
		t.Fatalf("a long fired before 600 ms")
	}
	f.run(f.t + 100) // 660 ms down: the long has fired, the key is still down
	if !has(rec, "act gesture-unmapped menu long") || f.keys[panel.Menu] {
		t.Fatalf("no long gesture while the key is held 660 ms: %q", rec.lines())
	}
	f.keys[panel.Menu] = true
	f.run(f.t + 600)
	if count(rec, "act gesture-unmapped menu long") != 1 || has(rec, "act gesture menu short") {
		t.Fatalf("a held press gave %q, want one long and no short", rec.lines())
	}

	// Two presses 100 ms apart: two shorts, no double.
	rec.buf = rec.buf[:0]
	f.run(f.t + 1000) // the refresh of the first short is over
	f.keys[panel.Up] = false
	f.run(f.t + 100)
	f.keys[panel.Up] = true
	f.run(f.t + 100)
	f.keys[panel.Up] = false
	f.run(f.t + 100)
	f.keys[panel.Up] = true
	f.run(f.t + 3000)
	if count(rec, "act gesture up short") != 2 || strings.Contains(string(rec.buf), "double") {
		t.Fatalf("two presses 100 ms apart: log %q, want two shorts and no double", rec.lines())
	}
}

// Long exit is a clean refresh of the scene on the glass and nothing else:
// the same scene, running, not scene 1. The release after it does nothing, so
// exit's short action (back to scene 1) does not also fire. A held single press
// gives the Long only, never a Short and then a Long.
func TestLongExitCleansTheSceneAndDoesNotGoToSceneOne(t *testing.T) {
	f, rec := newLoggedShow()
	f.run(1000)
	f.press(panel.Down, 100) // scene 2
	refreshes := f.refreshes
	rec.buf = rec.buf[:0]
	f.keys[panel.Exit] = false
	f.run(f.t + 700) // the long fires at 600 ms, with the key held
	if f.refreshes != refreshes+1 || f.views[len(f.views)-1] != (View{Scene: SceneType}) || f.Scene() != SceneType {
		t.Fatalf("long exit: %d refreshes (was %d), last view %+v, scene %d, want one more full refresh of scene 2", f.refreshes, refreshes, f.views[len(f.views)-1], f.Scene())
	}
	if !has(rec, "act gesture exit long") || !has(rec, "act clean scene=2") {
		t.Fatalf("log %q lacks `act gesture exit long` and `act clean scene=2`", rec.lines())
	}
	f.keys[panel.Exit] = true
	f.run(f.t + 1000)
	if f.refreshes != refreshes+1 || f.Scene() != SceneType {
		t.Fatalf("releasing exit after the long: %d refreshes, scene %d, want nothing more", f.refreshes, f.Scene())
	}
	if has(rec, "act gesture exit short") || has(rec, "act exit scene=1") {
		t.Fatalf("a held exit also gave a short: %q", rec.lines())
	}
	// A short exit still goes to scene 1.
	f.press(panel.Exit, 100)
	if f.Scene() != SceneTitle || !has(rec, "act gesture exit short") {
		t.Fatalf("short exit: scene %d, log %q, want scene 1", f.Scene(), rec.lines())
	}
}

// A long press on down, up, confirm or menu does nothing and is logged
// unmapped; on down and up above all it must not change the scene on top of
// the short press already made.
func TestOtherLongsDoNothing(t *testing.T) {
	f, rec := newLoggedShow()
	f.run(1000)
	refreshes := f.refreshes
	for _, b := range []panel.Button{panel.Down, panel.Up, panel.Confirm, panel.Menu} {
		rec.buf = rec.buf[:0]
		f.Show.since = f.t // the scene's dwell must not run out under the test
		f.keys[b] = false
		f.run(f.t + 700)
		f.keys[b] = true
		f.run(f.t + 600)
		want := "act gesture-unmapped " + buttonName[b] + " long"
		if !has(rec, want) {
			t.Fatalf("long %s: log %q lacks %q", buttonName[b], rec.lines(), want)
		}
		if f.refreshes != refreshes || f.partials != 0 || f.Scene() != SceneTitle || f.Paused() || f.menu {
			t.Fatalf("long %s changed something: %d refreshes, %d partials, scene %d, paused %v, menu %v", buttonName[b], f.refreshes, f.partials, f.Scene(), f.Paused(), f.menu)
		}
	}
}

// With doubles off, two quick presses of any key are two shorts, each acted on
// at its release, and nothing is ever logged as a double.
func TestTwoQuickPressesOfAnyKeyAreTwoShorts(t *testing.T) {
	for _, b := range []panel.Button{panel.Down, panel.Up, panel.Confirm, panel.Menu, panel.Exit} {
		f, rec := newLoggedShow()
		f.run(1000)
		rec.buf = rec.buf[:0]
		for range 2 {
			f.keys[b] = false
			f.run(f.t + 80)
			f.keys[b] = true
			f.run(f.t + 40)
		}
		f.run(f.t + 3000)
		want := "act gesture " + buttonName[b] + " short"
		if count(rec, want) != 2 || strings.Contains(string(rec.buf), "double") {
			t.Fatalf("two presses of %s 80 ms apart: log %q, want two of %q and no double", buttonName[b], rec.lines(), want)
		}
	}
}

// The gesture line comes before the action line it caused.
func TestGestureLineComesBeforeItsAction(t *testing.T) {
	f, rec := newLoggedShow()
	f.run(1000)
	rec.buf = rec.buf[:0]
	f.press(panel.Down, 100)
	log := string(rec.buf)
	g, a := strings.Index(log, "act gesture down short\n"), strings.Index(log, "act next scene=2\n")
	if g < 0 || a < 0 || g > a {
		t.Fatalf("log %q: want `act gesture down short` before `act next scene=2`", rec.lines())
	}
}

// The edges go to the detector at the time they were seen, not at the time of
// the poll that returns them: the loop polls every 10 ms and inside a refresh
// every 2 ms, but the SPI streaming of a refresh's rows does not poll at all,
// so a poll can come 200 ms or more after the one before.

// A press held 700 ms gives its Long 600 ms after the press edge, even when
// the poll that makes the press stable comes 300 ms late.
func TestLongIsTimedFromThePressEdgeNotFromALatePoll(t *testing.T) {
	f, rec := newLoggedShow()
	f.run(1000)
	rec.buf = rec.buf[:0]
	f.keys[panel.Down] = false
	f.t = 1010
	f.Step() // the low level is seen at 1010
	f.t = 1310
	f.Step()    // the next poll is 300 ms late: the press is stable only now
	f.run(1600) // the last pass is at 1600: 590 ms after the edge
	if has(rec, "act gesture-unmapped down long") {
		t.Fatalf("a long fired before 600 ms from the press edge: %q", rec.lines())
	}
	f.run(1620) // the pass at 1610 is 600 ms after the edge at 1010
	if !has(rec, "act gesture-unmapped down long") {
		t.Fatalf("no long 600 ms after the press edge, the poll that saw it was 300 ms late: %q", rec.lines())
	}
}

// A press released after 100 ms is a Short at its release, though the poll
// that sees the release comes 200 ms late.
func TestShortAtReleaseEvenWhenThePollIsLate(t *testing.T) {
	f, rec := newLoggedShow()
	f.run(1000)
	rec.buf = rec.buf[:0]
	f.keys[panel.Down] = false
	f.run(1100)
	f.keys[panel.Down] = true
	f.t = 1300 // no poll for 200 ms after the release
	f.Step()
	f.t = 1320
	f.Step() // the release is stable
	if !has(rec, "act gesture down short") || has(rec, "long") {
		t.Fatalf("a press released after 100 ms gave %q, want a short at the release", rec.lines())
	}
}
