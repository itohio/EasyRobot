package demo

import (
	"time"

	"github.com/itohio/EasyRobot/drivers/panel"
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
	ui "github.com/itohio/tinygui"
	"github.com/itohio/tinygui/container"
	"github.com/itohio/tinygui/gesture"
)

// dwellMs is how long each scene stays after its refresh (ux/PANEL-DEMO.md).
var dwellMs = [Scenes]uint32{6000, 10000, 12000, 12000, 30000, 30000}

// Show runs the scenes in order and loops: each entry is one full refresh of
// the scene, then nothing redraws until its dwell ends. The five panel keys
// steer it (see act). All state is in the value; Step and Poll allocate
// nothing.
type Show struct {
	r       *Renderer
	rowFn   func(y int, dst []byte) // r.Row, made once
	oldFn   func(y int, dst []byte) // r.OldRow, made once
	now     func() uint32           // millisecond clock, may wrap
	refresh func(row func(y int, dst []byte)) error
	keys    *panel.Buttons

	// Partial is one whole-window partial update from the frame the old rows
	// draw to the frame the new rows draw (the panel driver's FastUpdater): a
	// step of Life or Boids, the pause mark, a move of the menu's selection.
	// It is optional: without it those scenes stay on their first frame and the
	// pause mark and the menu's moves draw nothing.
	Partial func(oldRow, newRow func(y int, dst []byte)) error
	// PartialUI is Partial for the interface: the pause mark and the menu's
	// row moves, with a longer black drive (the panel driver's UpdateUI, so that
	// white to black lands black, not grey). Optional: without it they use
	// Partial.
	PartialUI func(oldRow, newRow func(y int, dst []byte)) error
	// Grey is the panel's four-grey full refresh: the five tables (0x20–0x24, our
	// packing), the plane for 0x10 and the plane for 0x13, one refresh. The
	// Picture is drawn with it when it is set and pictureFourGrey is true; without
	// it the Picture is the split dither, drawn with the 1-bit full refresh.
	Grey func(tables *[5][42]byte, a, b func(y int, dst []byte)) error
	// GreyTimes, if set, gives the BUSY low times of the last Grey call (the
	// white clear and the greys); the Picture logs them after each.
	GreyTimes      func() (clearMs, greyMs int)
	greyA, greyB   func(y int, dst []byte) // r.GreyRow of the two planes, made once
	rampShown      bool                    // the ramp update has been made this visit
	greyTab        [5][42]byte             // the tables Grey is given, from uc8179.GreyTables
	oldRow, newRow func(y int, dst []byte) // r.Row under oldView / newView, made once
	oldView        View
	newView        View
	shown          View // what the glass shows

	// The keys' edges go to tinygui's gesture detector, which says short,
	// or long (doubles are off); the show acts on those. A gesture settles on a Tick
	// (every Poll), so a gesture that settles during a refresh waits in the
	// queue, one per key, and is applied after it.
	det    *gesture.Detector
	armed  [panel.ButtonCount]bool // false for a key down at boot, until it is let go once
	queue  [panel.ButtonCount]gesture.Gesture
	queued [panel.ButtonCount]bool // a gesture of the key is in queue: one per key
	nq     int

	// Logging (PANEL-BTN-2), all optional: Log gets each line (the slice is
	// reused, copy it if kept), Report reads the chip for the keys line, ID is
	// the build id on it.
	Log      func(line []byte)
	Report   func() KeyReport
	ID       string
	pins     [panel.ButtonCount]uc8179.InPin
	raw      [panel.ButtonCount]bool // last level read, true = high
	buf      [256]byte
	lastKeys uint32
	keysOut  bool

	menu     bool // the menu page is up
	menuFrom int  // the scene he was on when he opened it
	// idle is the menu's timeout: a container.Pages of the two screens (the
	// scene, which is home, and the menu page) with container.WithHome. Showing
	// the menu page, and every key while it is up, restart the timer; Tick
	// says the idle time is up and it went home. idleClock is its clock, the
	// show's millisecond clock made monotonic across a wrap.
	idle      *container.Pages
	idleClock time.Duration
	idleLast  uint32

	scene   int
	since   uint32 // clock after the current scene's refresh, or the resume time less the dwell run so far
	elapsed uint32 // dwell already run when the show was paused
	paused  bool
	started bool
	lastGen uint32 // clock at the start of the last animation step, or at the resume
	Err     error  // the last refresh's error, nil after an ok one
}

// NewShow returns a show over r. refresh does one full refresh with the rows
// row gives (the panel driver's full update); now is the millisecond clock;
// pins are the five keys, configured as inputs with pull-up (low is pressed).
// A key that is low now was held through the boot and is ignored until it has
// been let go once.
func NewShow(r *Renderer, now func() uint32, pins [panel.ButtonCount]uc8179.InPin, refresh func(row func(y int, dst []byte)) error) *Show {
	s := &Show{r: r, rowFn: r.Row, oldFn: r.OldRow, now: now, refresh: refresh, keys: panel.NewButtons(pins), pins: pins, det: gesture.New(gesture.WithLongMs(600), gesture.WithoutDouble())}
	s.greyA = func(y int, dst []byte) { s.r.GreyRow(0, y, dst) }
	s.greyB = func(y int, dst []byte) { s.r.GreyRow(1, y, dst) }
	s.oldRow = func(y int, dst []byte) { s.r.SetView(s.oldView); s.r.Row(y, dst) }
	s.newRow = func(y int, dst []byte) { s.r.SetView(s.newView); s.r.Row(y, dst) }
	s.greyTab, _ = uc8179.GreyTables(uc8179.DefaultGreyDrive)
	s.idleLast = now()
	s.idle = container.NewPages(uint16(Width), uint16(Height), []container.PageSpec{
		pageScene: {Name: "scene", Build: func() ui.Widget { return &scenePage{WidgetBase: ui.NewWidgetBase(Width, Height)} }},
		pageMenu:  {Name: "menu", Build: func() ui.Widget { return r.menu }},
	}, container.WithHome(container.Home{Page: pageScene, Idle: menuIdle, Clock: s.monotonic}))
	s.idle.Show(pageScene)
	for b := range pins {
		s.raw[b] = pins[b].Get()
		s.armed[b] = s.raw[b]
	}
	return s
}

// Scene is the scene on the glass (or being drawn).
func (s *Show) Scene() int { return s.scene }

// Paused reports whether the dwell clock is stopped.
func (s *Show) Paused() bool { return s.paused }

// Poll reads the keys and queues every press that has settled: at most one
// per key, in the order they came. It never refreshes, so it is safe to call
// from inside a refresh (the firmware calls it from the driver's Delay, every
// millisecond or so of the refresh's waits) and it must be called on every
// pass of the loop: the reader gives one event a call.
func (s *Show) Poll() {
	now := s.now()
	if s.Log != nil {
		for b := range s.pins {
			if level := s.pins[b].Get(); level != s.raw[b] {
				s.raw[b] = level
				s.emit(AppendPin(s.buf[:0], ButtonGPIO[b], level, now))
			}
		}
	}
	for {
		e, ok := s.keys.Poll(now)
		if !ok {
			break
		}
		if s.Log != nil {
			s.emit(AppendBtn(s.buf[:0], e.Button, e.Kind))
		}
		switch {
		case e.Kind == panel.Release:
			s.armed[e.Button] = true
			s.det.Feed(gesture.Edge{Button: uint8(e.Button), Pressed: false, AtMs: e.AtMs})
		case !s.armed[e.Button]:
			if s.Log != nil {
				s.emit(AppendIgnored(s.buf[:0], e.Button, "boot-held"))
			}
		default:
			if s.menu {
				s.idle.Show(pageMenu) // any key keeps the menu open
			}
			s.det.Feed(gesture.Edge{Button: uint8(e.Button), Pressed: e.Kind == panel.Press, AtMs: e.AtMs})
		}
	}
	s.det.Tick(now)
	for g, ok := s.det.Next(); ok; g, ok = s.det.Next() {
		s.enqueue(g)
	}
}

// enqueue holds a settled gesture for the next step boundary. A key has one
// slot: a gesture that finds it taken is dropped and logged.
func (s *Show) enqueue(g gesture.Gesture) {
	b := panel.Button(g.Button)
	if s.queued[b] {
		if s.Log != nil {
			s.emit(AppendIgnored(s.buf[:0], b, "queued"))
		}
		return
	}
	s.queued[b] = true
	s.queue[s.nq] = g
	s.nq++
}

// emit hands one finished line to Log.
func (s *Show) emit(line []byte) { s.Log(line) }

// logKeys sends the keys line at the first pass and every 5 s after, when Log
// and Report are set.
func (s *Show) logKeys() {
	if s.Log == nil || s.Report == nil {
		return
	}
	now := s.now()
	if s.keysOut && now-s.lastKeys < keysEveryMs {
		return
	}
	s.keysOut, s.lastKeys = true, now
	s.emit(AppendKeys(s.buf[:0], s.ID, now, s.Report()))
}

// keysEveryMs is how often the keys line repeats, so a capture that starts
// after the boot still gets one.
const keysEveryMs = 5000

// pop takes the oldest queued press.
func (s *Show) pop() gesture.Gesture {
	g := s.queue[0]
	copy(s.queue[:], s.queue[1:s.nq])
	s.nq--
	s.queued[g.Button] = false
	return g
}

// Step is one pass of the loop, a step boundary: it drains the keys, enters
// the first scene on its first call, applies the queued presses in order (a
// press that came during a refresh waits here), and enters the next scene when
// the current one's dwell has run out (not while paused), the dwell measured
// from the end of the refresh. It reports whether it refreshed the panel. A
// failed refresh is not retried: the scene counts as entered, Err holds the
// error, and the show moves on after the dwell.
func (s *Show) Step() bool {
	refreshed := false
	s.logKeys()
	if !s.started {
		s.started = true
		s.enter(s.scene)
		refreshed = true
	}
	for {
		s.Poll()
		if s.nq == 0 {
			break
		}
		if s.act(s.pop()) {
			refreshed = true
		}
	}
	if s.menu && s.idle.Tick(0) {
		s.logAct("menu-close", s.menuFrom)
		s.closeMenu()
		refreshed = true
	}
	if !s.paused && !s.menu && (s.now()-s.since >= s.dwell() || s.sceneDone()) {
		s.enter((s.scene + 1) % Scenes)
		refreshed = true
	} else if s.greyPicture() && !s.rampShown && !s.paused && !s.menu && s.now()-s.since >= greyRampMs {
		s.ramp()
		refreshed = true
	} else if s.animated() && !s.paused && !s.menu && s.Partial != nil && s.now()-s.lastGen >= s.stepMs() {
		s.lastGen = s.now()
		s.stepScene()
		refreshed = true
	}
	return refreshed
}

// act applies one gesture and reports whether it updated the panel. Every
// gesture is logged first (`act gesture <button> <kind>`). The short presses
// are the table of actShort; the one long that means something is exit: a
// clean refresh of the scene on the glass. A long fires while the key is held
// and the release after it emits nothing, so a long exit does not also go to
// scene 1. Every other long does nothing and is logged
// `act gesture-unmapped <button> <kind>`.
func (s *Show) act(g gesture.Gesture) bool {
	b := panel.Button(g.Button)
	switch {
	case g.Kind == gesture.Short:
		s.logGesture("gesture", b, g.Kind)
		if s.menu {
			return s.actMenu(b)
		}
		return s.actShort(b)
	case g.Kind == gesture.Long && b == panel.Exit:
		s.logGesture("gesture", b, g.Kind)
		s.logAct("clean", s.shown.Scene)
		s.clean()
		return true
	}
	s.logGesture("gesture-unmapped", b, g.Kind)
	return false
}

// clean does a full refresh of what the glass shows, the same view, nothing
// else changed: the page flashes through the clearing drive and comes back
// solid. The dwell clock keeps running through it.
func (s *Show) clean() {
	s.show(s.shown)
	s.lastGen = s.now()
}

// actShort applies one short press:
//
//	down    next scene, at once, with its full refresh; paused, one frame on
//	up      previous scene, the same way; paused, one frame back
//	confirm pause or resume: one partial update puts the pause mark on or off
//	exit    scene 1, running, with its refresh, from any state
//	menu    the menu page (see actMenu)
func (s *Show) actShort(b panel.Button) bool {
	switch b {
	case panel.Down:
		if s.paused {
			s.logAct("step", s.scene)
			return s.stepFrame(+1)
		}
		s.logAct("next", (s.scene+1)%Scenes)
		s.enter((s.scene + 1) % Scenes)
		return true
	case panel.Up:
		if s.paused {
			s.logAct("step", s.scene)
			return s.stepFrame(-1)
		}
		s.logAct("prev", (s.scene+Scenes-1)%Scenes)
		s.enter((s.scene + Scenes - 1) % Scenes)
		return true
	case panel.Confirm:
		if s.paused {
			s.logAct("resume", s.scene)
			s.paused = false
			s.partial("resume", View{Scene: s.scene})
			s.since = s.now() - s.elapsed
			s.lastGen = s.now()
		} else {
			s.logAct("pause", s.scene)
			s.paused = true
			s.elapsed = s.now() - s.since
			s.partial("pause", View{Scene: s.scene, Paused: true})
		}
		return true
	case panel.Exit:
		s.logAct("exit", SceneTitle)
		s.paused = false
		s.enter(SceneTitle)
		return true
	case panel.Menu:
		s.logAct("menu-open", s.scene)
		s.menu, s.menuFrom = true, s.scene
		s.r.menu.SetIndex(s.scene)
		s.show(View{Scene: SceneMenu, Row: s.r.menu.Index()})
		s.idle.Show(pageMenu)
		return true
	}
	return false
}

// menuIdle is how long the menu page stays up with no key.
const menuIdle = 10 * time.Second

// The two screens of the idle timer.
const (
	pageScene container.PageID = iota
	pageMenu
)

// scenePage stands for the scenes in the idle timer: it draws nothing, the
// renderer draws the scenes.
type scenePage struct{ ui.WidgetBase }

func (*scenePage) Draw(ui.Context)              {}
func (*scenePage) Interact(ui.UserCommand) bool { return false }

// monotonic is the show's clock as a time.Duration that does not go back when
// the millisecond clock wraps (it must be read at least once in 49 days; the
// timer reads it on every Step).
func (s *Show) monotonic() time.Duration {
	n := s.now()
	s.idleClock += time.Duration(n-s.idleLast) * time.Millisecond
	s.idleLast = n
	return s.idleClock
}

// actMenu applies one press while the menu page is up: down and up move the
// selection (one partial update each), confirm opens the selected scene with
// its full refresh, a second menu press closes the page and returns to where
// he was (paused or running, with the mark), and exit goes to scene 1.
func (s *Show) actMenu(b panel.Button) bool {
	switch b {
	case panel.Down, panel.Up:
		dir := 1
		if b == panel.Up {
			dir = -1
		}
		if dir < 0 {
			s.r.menu.Interact(ui.PREV)
		} else {
			s.r.menu.Interact(ui.NEXT)
		}
		row := s.r.menu.Index()
		s.logMove(row)
		s.partial("menu", View{Scene: SceneMenu, Row: row})
		s.idle.Show(pageMenu)
	case panel.Confirm:
		if !s.r.menu.Interact(ui.ENTER) { // the row's Do; the cursor row is the scene
			return false
		}
		scene := s.r.menu.Index()
		s.logAct("menu-pick", scene)
		s.menu, s.paused = false, false
		s.idle.Show(pageScene)
		s.enter(scene)
	case panel.Menu:
		s.logAct("menu-close", s.menuFrom)
		s.closeMenu()
	case panel.Exit:
		s.logAct("exit", SceneTitle)
		s.menu, s.paused = false, false
		s.idle.Show(pageScene)
		s.enter(SceneTitle)
	}
	return true
}

// closeMenu returns to the scene he opened the menu from, in the state he left
// it, with a full refresh.
func (s *Show) closeMenu() {
	s.menu = false
	s.idle.Show(pageScene)
	s.scene = s.menuFrom
	s.show(View{Scene: s.menuFrom, Paused: s.paused})
	if !s.paused { // paused, the dwell clock stays stopped
		s.since = s.now()
	}
	s.lastGen = s.now()
}

// stepFrame steps the paused scene one frame and reports whether it redrew.
// Scenes 1, 2 and 3 are static, so nothing happens. Life, Boids and Widgets run
// one step forward for either key (none runs backwards), unless there is no
// Partial, Life's field is already still or the bar is full.
func (s *Show) stepFrame(dir int) bool {
	if !s.animated() || s.Partial == nil || s.sceneDone() {
		return false
	}
	s.stepScene()
	return true
}

// widgetStepMs is the time between the bar's steps.
const widgetStepMs = 1000

// stepMs is the time between two animation steps of the scene on the glass.
func (s *Show) stepMs() uint32 {
	if s.scene == SceneWidgets {
		return widgetStepMs
	}
	return lifeStepMs
}

// animated reports that the scene on the glass has a step to take: Life and
// Boids always, Widgets until its bar is full.
func (s *Show) animated() bool {
	return s.scene == SceneLife || s.scene == SceneBoids || s.scene == SceneWidgets && !s.r.plate.done()
}

// sceneDone reports that the scene is showing a still or repeating Life
// field; Boids never ends early.
func (s *Show) sceneDone() bool { return s.scene == SceneLife && s.r.life.Still() }

// stepScene runs one step of the animated scene and sends it as a
// whole-window partial update. A failed update is not retried; Err holds the
// error.
func (s *Show) stepScene() {
	what := "boids"
	switch s.scene {
	case SceneLife:
		s.r.StepLife()
		what = "life"
	case SceneWidgets:
		s.r.StepWidgets()
		what = "widgets"
	default:
		s.r.StepBoids()
	}
	s.update(what, s.Partial, s.oldFn, s.rowFn)
}

// enter makes scene the scene on the glass, running: one full refresh of it,
// and the dwell clock starts when the refresh ends.
func (s *Show) enter(scene int) {
	s.scene = scene
	s.rampShown = false
	s.r.SetScene(scene) // a new visit: Life's next seed, Boids' fresh flock
	s.show(View{Scene: scene})
	s.since = s.now()
	s.lastGen = s.since
}

// show does one full refresh of the view v.
func (s *Show) show(v View) {
	s.r.SetView(v)
	if s.Log != nil {
		s.emit(AppendRefresh(s.buf[:0], v.Scene, s.now()))
	}
	if v.Scene == ScenePicture && s.greyPicture() {
		s.r.SetRamp(s.rampShown)
		s.Err = s.Grey(&s.greyTab, s.greyA, s.greyB)
		s.logGrey()
	} else {
		s.Err = s.refresh(s.rowFn)
	}
	s.shown = v
}

// logGrey logs the times of the four-grey call that just ran, when both a log
// and the times are wired.
func (s *Show) logGrey() {
	if s.Log != nil && s.GreyTimes != nil {
		clearMs, greyMs := s.GreyTimes()
		s.emit(AppendGrey(s.buf[:0], clearMs, greyMs))
	}
}

// greyPicture reports that the Picture on the glass is the four-grey one.
func (s *Show) greyPicture() bool {
	return pictureFourGrey && s.Grey != nil && s.scene == ScenePicture
}

// dwell is how long the scene on the glass stays after its refresh.
func (s *Show) dwell() uint32 {
	if s.greyPicture() {
		return greyDwellMs
	}
	return dwellMs[s.scene]
}

// ramp makes the four-grey Picture's second update: the same planes with the
// ramp strip over them, one more four-grey refresh.
func (s *Show) ramp() {
	s.rampShown = true
	s.r.SetRamp(true)
	start := s.now()
	s.Err = s.Grey(&s.greyTab, s.greyA, s.greyB)
	s.logGrey()
	if s.Log != nil {
		s.emit(AppendPartial(s.buf[:0], "ramp", start, s.now()-start))
	}
}

// partial does one whole-window partial update from what the glass shows to
// v, and logs it as what ("pause", "resume", "menu"). Without a Partial
// function the glass is left as it is.
func (s *Show) partial(what string, v View) {
	if s.Partial == nil || (v.Scene == ScenePicture && s.shown.Scene == ScenePicture) {
		return // the Picture has no footer: nothing would change
	}
	s.oldView, s.newView = s.shown, v
	fn := s.PartialUI
	if fn == nil {
		fn = s.Partial
	}
	s.update(what, fn, s.oldRow, s.newRow)
	s.shown = v
}

// update runs the partial update fn and logs it, after it, with its start and
// how long it took (the serial `partial` line).
func (s *Show) update(what string, fn func(oldRow, newRow func(y int, dst []byte)) error, oldRow, newRow func(y int, dst []byte)) {
	start := s.now()
	s.Err = fn(oldRow, newRow)
	if s.Log != nil {
		s.emit(AppendPartial(s.buf[:0], what, start, s.now()-start))
	}
}

func (s *Show) logAct(act string, scene int) {
	if s.Log != nil {
		s.emit(AppendAct(s.buf[:0], act, scene))
	}
}

func (s *Show) logGesture(what string, b panel.Button, k gesture.Kind) {
	if s.Log != nil {
		s.emit(AppendGesture(s.buf[:0], what, b, k))
	}
}

func (s *Show) logMove(row int) {
	if s.Log != nil {
		s.emit(AppendMove(s.buf[:0], row))
	}
}

// SetGreyDrive sets the drive of the four-grey refresh (see uc8179.GreyDrive). A drive
// that does not fit the packing is refused and changes nothing.
func (s *Show) SetGreyDrive(d uc8179.GreyDrive) error {
	t, err := uc8179.GreyTables(d)
	if err != nil {
		return err
	}
	s.greyTab = t
	return nil
}
