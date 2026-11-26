package demo

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/drivers/panel"
)

// keyPin is one fake key: its level is true (high) when released and false
// when pressed, as with the board's pull-ups.
type keyPin struct {
	keys *[panel.ButtonCount]bool
	b    panel.Button
}

func (k keyPin) Get() bool { return k.keys[k.b] }

// fakeShow is a show over a fake clock, fake key pins and a refresh that draws
// all 300 rows like the panel driver's full update, counts the refreshes and
// takes refreshMs of clock time, polling the keys while it does, as the
// driver's Delay does on the board.
type fakeShow struct {
	*Show
	t         uint32
	keys      [panel.ButtonCount]bool // true = released
	refreshes int
	scenes    []int  // the scene on each refresh
	views     []View // the view on each full refresh
	partials  int    // whole-window partial updates
	partialAt [][2]View
	fail      error
	refreshMs uint32
	during    func(elapsed uint32) // called every 10 ms inside a refresh, before its Poll
	inRefresh bool
	nested    int // refreshes that began inside another refresh
}

func newFakeShow() *fakeShow { return newFakeShowWith(nil) }

// newFakeShowWith makes a show with the keys in down already pressed at
// boot.
func newFakeShowWith(down []panel.Button) *fakeShow {
	f := &fakeShow{scenes: make([]int, 0, 4096)} // room for every test's refreshes, so recording never allocates
	for b := range f.keys {
		f.keys[b] = true
	}
	for _, b := range down {
		f.keys[b] = false
	}
	var r Renderer
	r.Init(testBuildID)
	var row [RowBytes]byte
	var pins [panel.ButtonCount]panel.InPin
	for b := range pins {
		pins[b] = keyPin{&f.keys, panel.Button(b)}
	}
	f.views = make([]View, 0, 4096)
	f.partialAt = make([][2]View, 0, 4096)
	f.Show = NewShow(&r, func() uint32 { return f.t }, pins, func(rows func(y int, dst []byte)) error {
		if f.inRefresh {
			f.nested++
		}
		f.inRefresh = true
		for y := range Height {
			rows(y, row[:])
		}
		for ms := uint32(0); ms < f.refreshMs; ms += 10 {
			f.t += 10
			if f.during != nil {
				f.during(ms)
			}
			f.Show.Poll()
		}
		f.inRefresh = false
		f.refreshes++
		f.scenes = append(f.scenes, f.Show.Scene())
		f.views = append(f.views, r.view)
		return f.fail
	})
	f.Show.Partial = func(old, new func(y int, dst []byte)) error {
		for y := range Height {
			old(y, row[:])
		}
		for y := range Height {
			new(y, row[:])
		}
		f.partials++
		f.partialAt = append(f.partialAt, [2]View{f.Show.oldView, f.Show.newView})
		return nil
	}
	return f
}

// run advances the clock to t in 10 ms passes, one Step each, like the
// firmware's loop. It reports how many of the passes refreshed.
func (f *fakeShow) run(to uint32) (refreshed int) {
	for f.t < to {
		f.t += 10
		if f.Step() {
			refreshed++
		}
	}
	return
}

// press holds key b down for ms of clock, stepping every 10 ms, then lets go.
func (f *fakeShow) press(b panel.Button, ms uint32) {
	f.keys[b] = false
	f.run(f.t + ms)
	f.keys[b] = true
	f.run(f.t + 40) // the release is debounced, and the press acts at this boundary
}

func TestShowLoopsTitleThenTypeWithOneRefreshEach(t *testing.T) {
	f := newFakeShow()
	step := func(at uint32) bool { f.t = at; return f.Step() }
	for _, c := range []struct {
		at        uint32
		refreshed bool
		scene     int
	}{
		{0, true, SceneTitle},
		{1, false, SceneTitle},
		{5999, false, SceneTitle},
		{6000, true, SceneType},
		{6001, false, SceneType},
		{15999, false, SceneType},
		{16000, true, SceneTitle},
		{21999, false, SceneTitle},
		{22000, true, SceneType},
	} {
		if got := step(c.at); got != c.refreshed || f.Scene() != c.scene {
			t.Fatalf("t=%d: refreshed=%v scene=%d, want refreshed=%v scene=%d", c.at, got, f.Scene(), c.refreshed, c.scene)
		}
	}
	if want := []int{SceneTitle, SceneType, SceneTitle, SceneType}; f.refreshes != 4 || len(f.scenes) != 4 || f.scenes[0] != want[0] || f.scenes[1] != want[1] || f.scenes[2] != want[2] || f.scenes[3] != want[3] {
		t.Fatalf("%d refreshes, scenes %v, want one per entry: %v", f.refreshes, f.scenes, want)
	}
}

// The dwell runs from the end of the refresh, and the clock may wrap.
func TestShowDwellFromTheRefreshEndAcrossAWrap(t *testing.T) {
	f := newFakeShow()
	f.t = ^uint32(0) - 2999 // 3000 ms before the wrap
	f.Step()
	f.t += 5999
	if f.Step() {
		t.Fatalf("scene 2 entered 5999 ms in, want 6000")
	}
	f.t++
	if !f.Step() || f.Scene() != SceneType {
		t.Fatalf("scene 2 not entered at 6000 ms across the clock wrap")
	}
}

func TestShowFailedRefreshIsNotRetried(t *testing.T) {
	f := newFakeShow()
	f.fail = errors.New("busy")
	f.t = 100
	f.Step()
	if f.Err == nil || f.refreshes != 1 {
		t.Fatalf("Err=%v refreshes=%d after a failed refresh, want the error and 1", f.Err, f.refreshes)
	}
	f.t = 5000
	if f.Step() || f.refreshes != 1 {
		t.Fatalf("a failed refresh was retried inside the dwell")
	}
	f.fail = nil
	f.t = 6100
	if !f.Step() || f.Err != nil || f.Scene() != SceneType {
		t.Fatalf("the show did not move on to scene 2 after the dwell (Err=%v scene=%d)", f.Err, f.Scene())
	}
}

func TestShowStepAllocatesNothing(t *testing.T) {
	f := newFakeShow()
	f.t = 0
	f.Step() // setup
	// Each run steps past a dwell, so it refreshes: all 300 rows of a scene.
	if n := testing.AllocsPerRun(6, func() {
		f.t += 10000
		f.Step()
	}); n != 0 {
		t.Fatalf("a Step that refreshes allocates %v times, want 0", n)
	}
}

// The buttons (ux/PANEL-DEMO.md, "Buttons"): down next scene, up previous,
// confirm pause or resume, exit scene 1, menu ignored. Presses act at the next
// step boundary, never during a refresh.

func TestDownShowsTheNextSceneAtOnce(t *testing.T) {
	f := newFakeShow()
	f.run(1000)
	if f.Scene() != SceneTitle || f.refreshes != 1 {
		t.Fatalf("scene %d after %d refreshes at t=1000, want scene 1 after 1", f.Scene(), f.refreshes)
	}
	f.keys[panel.Down] = false
	f.run(f.t + 50) // 20 ms debounce, then the next pass acts
	if f.Scene() != SceneType || f.refreshes != 2 {
		t.Fatalf("down: scene %d after %d refreshes, want scene 2 after 2, within 50 ms of the press", f.Scene(), f.refreshes)
	}
	f.keys[panel.Down] = true
	f.run(f.t + 100)
	if f.refreshes != 2 {
		t.Fatalf("releasing down refreshed again (%d refreshes), want a press to act once", f.refreshes)
	}
}

func TestUpFromSceneOneWrapsToTheLastScene(t *testing.T) {
	f := newFakeShow()
	f.run(1000)
	f.press(panel.Up, 100)
	if f.Scene() != Scenes-1 || f.refreshes != 2 {
		t.Fatalf("up from scene 1: scene %d after %d refreshes, want the last scene (%d) after 2", f.Scene(), f.refreshes, Scenes-1)
	}
	f.press(panel.Up, 100)
	if f.Scene() != SceneTitle || f.refreshes != 3 {
		t.Fatalf("up from the last scene: scene %d after %d refreshes, want scene 1 after 3", f.Scene(), f.refreshes)
	}
	f.press(panel.Down, 100)
	f.press(panel.Down, 100)
	if f.Scene() != SceneTitle || f.refreshes != 5 {
		t.Fatalf("down twice wraps: scene %d after %d refreshes, want scene 1 after 5", f.Scene(), f.refreshes)
	}
}

func TestConfirmPausesTheDwellAndASecondOneResumesIt(t *testing.T) {
	f := newFakeShow()
	f.run(1000) // scene 1 entered at t=10; 990 ms of its 6000 have run
	f.press(panel.Confirm, 100)
	paused := f.t
	f.run(30000)
	if f.Scene() != SceneTitle || f.refreshes != 1 {
		t.Fatalf("paused for 29 s: scene %d, %d refreshes, want scene 1 and no change past the 6 s dwell", f.Scene(), f.refreshes)
	}
	f.press(panel.Confirm, 100)
	resumed := f.t
	// The dwell clock stopped at the first confirm: what was left of the
	// dwell (6000 minus what had run) runs from the second one. The press is
	// seen about 20 ms after it starts, so the clock stopped at paused-40 to
	// paused-20 ms; the test's margin of 200 ms covers that.
	left := 6000 - (paused - 10 - 40)
	f.run(resumed + left - 200)
	if f.refreshes != 1 {
		t.Fatalf("resumed, 200 ms before the rest of the dwell: %d refreshes, want none yet", f.refreshes)
	}
	f.run(resumed + left + 200)
	if f.Scene() != SceneType || f.refreshes != 2 {
		t.Fatalf("resumed, dwell run out: scene %d after %d refreshes, want scene 2 after 2", f.Scene(), f.refreshes)
	}
}

func TestPausedDownAndUpStepNoFrameOfAStaticScene(t *testing.T) {
	f := newFakeShow()
	f.run(1000)
	f.press(panel.Confirm, 100)
	f.press(panel.Down, 100)
	f.press(panel.Up, 100)
	f.run(f.t + 500)
	if f.Scene() != SceneTitle || f.refreshes != 1 {
		t.Fatalf("paused, down and up: scene %d, %d refreshes, want scene 1 and 1: static scenes have no frame to step", f.Scene(), f.refreshes)
	}
	f.press(panel.Confirm, 100) // resumed: down changes the scene again
	f.press(panel.Down, 100)
	if f.Scene() != SceneType || f.refreshes != 2 {
		t.Fatalf("resumed, down: scene %d after %d refreshes, want scene 2 after 2", f.Scene(), f.refreshes)
	}
}

func TestExitFromSceneTwoWhilePausedGivesSceneOneRunning(t *testing.T) {
	f := newFakeShow()
	f.run(1000)
	f.press(panel.Down, 100) // scene 2
	f.press(panel.Confirm, 100)
	f.run(f.t + 20000) // paused: nothing happens
	if f.Scene() != SceneType || f.refreshes != 2 {
		t.Fatalf("paused in scene 2: scene %d after %d refreshes, want scene 2 after 2", f.Scene(), f.refreshes)
	}
	f.press(panel.Exit, 100)
	if f.Scene() != SceneTitle || f.refreshes != 3 {
		t.Fatalf("exit: scene %d after %d refreshes, want scene 1 after 3", f.Scene(), f.refreshes)
	}
	entered := f.t
	f.run(entered + 5800)
	if f.refreshes != 3 {
		t.Fatalf("after exit the show is still paused: %d refreshes before the dwell ended", f.refreshes)
	}
	f.run(entered + 6400)
	if f.Scene() != SceneType || f.refreshes != 4 {
		t.Fatalf("after exit, 6 s on: scene %d after %d refreshes, want running: scene 2 after 4", f.Scene(), f.refreshes)
	}
	f.press(panel.Exit, 100) // exit from scene 1, running, still refreshes it
	f.press(panel.Exit, 100)
	if f.Scene() != SceneTitle || f.refreshes != 6 {
		t.Fatalf("exit twice: scene %d after %d refreshes, want scene 1 after 6", f.Scene(), f.refreshes)
	}
}

// The menu page: menu opens it with a full refresh, down and up move the
// selection (one partial update each), confirm opens the selected scene with a
// full refresh, a second menu press closes it back to where he was, and so
// does 10 s with no key.

func TestMenuOpensMovesAndPicks(t *testing.T) {
	f := newFakeShow()
	f.run(1000)
	f.press(panel.Menu, 100)
	if f.refreshes != 2 || f.views[1] != (View{Scene: SceneMenu, Row: SceneTitle}) {
		t.Fatalf("menu: %d refreshes, last view %+v, want 2 and the menu page with row 1 selected", f.refreshes, f.views[len(f.views)-1])
	}
	f.press(panel.Down, 100)
	if f.partials != 1 || f.refreshes != 2 || f.partialAt[0] != [2]View{{Scene: SceneMenu, Row: 0}, {Scene: SceneMenu, Row: 1}} {
		t.Fatalf("down in the menu: %d partials, %d refreshes, views %+v, want one partial from row 1 to row 2", f.partials, f.refreshes, f.partialAt)
	}
	f.press(panel.Up, 100)
	f.press(panel.Up, 100) // wraps to the last row
	if f.partials != 3 || f.partialAt[2][1] != (View{Scene: SceneMenu, Row: 1}) {
		t.Fatalf("up twice: %d partials, last view %+v, want 3 and row 2", f.partials, f.partialAt[len(f.partialAt)-1])
	}
	f.press(panel.Confirm, 100) // pick row 2: scene 2
	if f.refreshes != 3 || f.Scene() != SceneType || f.views[2] != (View{Scene: SceneType}) {
		t.Fatalf("confirm: %d refreshes, scene %d, view %+v, want 3, scene 2 and its full refresh", f.refreshes, f.Scene(), f.views[len(f.views)-1])
	}
	f.run(f.t + 6000) // the menu is closed: the dwell runs again, 10 s in scene 2
	if f.refreshes != 3 {
		t.Fatalf("scene 2 left %d ms after it was picked (%d refreshes)", 6000, f.refreshes)
	}
	f.run(f.t + 4500)
	if f.refreshes != 4 || f.Scene() != SceneTitle {
		t.Fatalf("scene 2's dwell: %d refreshes, scene %d, want its 10 s over: 4 and scene 1", f.refreshes, f.Scene())
	}
}

func TestSecondMenuPressClosesBackToWhereHeWas(t *testing.T) {
	f := newFakeShow()
	f.run(1000)
	f.press(panel.Down, 100) // scene 2
	f.press(panel.Menu, 100)
	f.press(panel.Down, 100) // moved to row 1; nothing picked
	f.press(panel.Menu, 100)
	last := len(f.views) - 1
	if f.refreshes != 4 || f.Scene() != SceneType || f.views[last] != (View{Scene: SceneType}) {
		t.Fatalf("menu closed: %d refreshes, scene %d, view %+v, want 4, scene 2 and its refresh", f.refreshes, f.Scene(), f.views[last])
	}
	f.press(panel.Exit, 100)
	if f.Scene() != SceneTitle {
		t.Fatalf("exit after the menu: scene %d", f.Scene())
	}
}

func TestMenuClosesAfterTenSecondsWithNoKey(t *testing.T) {
	f := newFakeShow()
	f.run(1000)
	f.press(panel.Menu, 100)
	opened := f.t
	f.run(opened + 9000)
	if f.refreshes != 2 {
		t.Fatalf("menu closed after 9 s: %d refreshes", f.refreshes)
	}
	f.press(panel.Down, 100) // a key: the idle clock starts again
	moved := f.t
	f.run(moved + 9000)
	if f.refreshes != 2 || f.Scene() != SceneTitle {
		t.Fatalf("menu closed 9 s after its last key: %d refreshes, scene %d", f.refreshes, f.Scene())
	}
	f.run(moved + 10500)
	last := len(f.views) - 1
	if f.refreshes != 3 || f.views[last] != (View{Scene: SceneTitle}) {
		t.Fatalf("10 s with no key: %d refreshes, view %+v, want the scene he was on, refreshed", f.refreshes, f.views[last])
	}
	// The dwell did not run while the menu was up, so scene 1 shows 6 s from now.
	closed := f.t
	f.run(closed + 5000)
	if f.refreshes != 3 {
		t.Fatalf("scene 1 left too soon after the menu closed: %d refreshes", f.refreshes)
	}
}

func TestExitInTheMenuGoesToSceneOne(t *testing.T) {
	f := newFakeShow()
	f.run(1000)
	f.press(panel.Down, 100)
	f.press(panel.Menu, 100)
	f.press(panel.Exit, 100)
	if f.Scene() != SceneTitle || f.refreshes != 4 || f.views[3] != (View{Scene: SceneTitle}) {
		t.Fatalf("exit in the menu: scene %d, %d refreshes, view %+v", f.Scene(), f.refreshes, f.views[len(f.views)-1])
	}
	f.press(panel.Down, 100) // the menu is closed: down is a scene change again
	if f.Scene() != SceneType {
		t.Fatalf("down after the menu closed: scene %d", f.Scene())
	}
}

// The menu opened while paused returns to the paused page, mark and all, with
// the dwell clock still stopped; picking a scene runs it.
func TestMenuWhilePausedReturnsPaused(t *testing.T) {
	f := newFakeShow()
	f.run(1000)
	f.press(panel.Confirm, 100) // pause: one partial
	f.press(panel.Menu, 100)
	f.press(panel.Menu, 100)
	last := len(f.views) - 1
	if f.refreshes != 3 || f.views[last] != (View{Scene: SceneTitle, Paused: true}) || !f.Paused() {
		t.Fatalf("menu closed while paused: %d refreshes, view %+v, paused %v, want the paused page", f.refreshes, f.views[last], f.Paused())
	}
	f.run(f.t + 30000)
	if f.refreshes != 3 {
		t.Fatalf("the paused scene moved on: %d refreshes", f.refreshes)
	}
}

// Pause draws the mark with exactly one whole-window partial update, resume
// takes it off with one, and neither is a full refresh; stepping while paused
// leaves both marks and updates nothing.
func TestPauseAndResumeAreOnePartialUpdateEach(t *testing.T) {
	f := newFakeShow()
	f.run(1000)
	f.press(panel.Confirm, 100)
	if f.partials != 1 || f.refreshes != 1 || f.partialAt[0] != [2]View{{Scene: SceneTitle}, {Scene: SceneTitle, Paused: true}} {
		t.Fatalf("pause: %d partials, %d refreshes, views %+v, want one partial from running to paused and no refresh", f.partials, f.refreshes, f.partialAt)
	}
	f.press(panel.Down, 100)
	f.press(panel.Up, 100)
	f.run(f.t + 500)
	if f.partials != 1 || f.refreshes != 1 {
		t.Fatalf("stepping while paused: %d partials, %d refreshes, want the marks kept and nothing drawn", f.partials, f.refreshes)
	}
	f.press(panel.Confirm, 100)
	if f.partials != 2 || f.refreshes != 1 || f.partialAt[1] != [2]View{{Scene: SceneTitle, Paused: true}, {Scene: SceneTitle}} {
		t.Fatalf("resume: %d partials, %d refreshes, views %+v, want a second partial from paused to running", f.partials, f.refreshes, f.partialAt)
	}
	// Scene 2 as well: the old plane is whatever is on the glass.
	f.press(panel.Down, 100)
	f.press(panel.Confirm, 100)
	if f.partialAt[2] != [2]View{{Scene: SceneType}, {Scene: SceneType, Paused: true}} {
		t.Fatalf("pause in scene 2: views %+v", f.partialAt[2])
	}
}

// A key already down at boot, through the reset, is not a press: it acts only
// once it has been let go and pressed again.
func TestKeyHeldAtBootActsOnlyAfterItIsReleasedAndPressedAgain(t *testing.T) {
	f := newFakeShowWith([]panel.Button{panel.Down, panel.Exit})
	f.run(3000) // held the whole time
	if f.Scene() != SceneTitle || f.refreshes != 1 {
		t.Fatalf("down and exit held at boot: scene %d after %d refreshes, want no action", f.Scene(), f.refreshes)
	}
	f.keys[panel.Down] = true
	f.run(f.t + 200) // let go: still no action
	if f.Scene() != SceneTitle || f.refreshes != 1 {
		t.Fatalf("down let go: scene %d after %d refreshes, want no action from the release", f.Scene(), f.refreshes)
	}
	f.press(panel.Down, 100)
	if f.Scene() != SceneType || f.refreshes != 2 {
		t.Fatalf("down pressed again: scene %d after %d refreshes, want scene 2 after 2", f.Scene(), f.refreshes)
	}
	f.run(f.t + 300) // exit is still held: still ignored
	if f.refreshes != 2 {
		t.Fatalf("exit still held from boot acted: %d refreshes", f.refreshes)
	}
}

// A press that lands inside a refresh waits: it is queued, one per button, and
// applied after the refresh ends. No refresh begins inside another.
func TestPressDuringARefreshIsAppliedAfterIt(t *testing.T) {
	f := newFakeShow()
	f.refreshMs = 2300
	f.during = func(ms uint32) {
		if f.refreshes != 0 {
			return
		}
		switch ms {
		case 500:
			f.keys[panel.Down] = false
		case 700:
			f.keys[panel.Down] = true // one press, 200 ms, inside the first refresh
		case 1000:
			f.keys[panel.Down] = false
		case 1200:
			f.keys[panel.Down] = true // a second press of the same key: queued once only
		}
	}
	f.run(10) // the first pass: scene 1 enters (2.3 s), then the queued press is applied
	if f.nested != 0 {
		t.Fatalf("%d refreshes began inside another", f.nested)
	}
	if f.refreshes != 2 || len(f.scenes) != 2 || f.scenes[0] != SceneTitle || f.scenes[1] != SceneType {
		t.Fatalf("%d refreshes, scenes %v, want the entry refresh and then one for the two queued presses: [%d %d]", f.refreshes, f.scenes, SceneTitle, SceneType)
	}
	f.during = nil
	f.run(f.t + 1000)
	if f.refreshes != 2 || f.Scene() != SceneType {
		t.Fatalf("afterwards: %d refreshes, scene %d, want the queue empty (2, scene 2)", f.refreshes, f.Scene())
	}
}

func TestButtonsAllocateNothing(t *testing.T) {
	f := newFakeShow()
	f.run(100)
	if n := testing.AllocsPerRun(6, func() {
		// A press of down (a refresh, all 300 rows), its release, a confirm
		// pair, a menu press, and some idle passes.
		f.keys[panel.Down] = false
		f.run(f.t + 60)
		f.keys[panel.Down] = true
		f.run(f.t + 60)
		f.press(panel.Confirm, 60)
		f.press(panel.Confirm, 60)
		f.press(panel.Menu, 60) // open the menu page
		f.press(panel.Down, 60) // a partial update
		f.press(panel.Menu, 60) // close it
		f.run(f.t + 100)
	}); n != 0 {
		t.Fatalf("a loop with presses allocates %v times, want 0", n)
	}
}
