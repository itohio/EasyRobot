package demo

import "github.com/itohio/EasyRobot/drivers/panel"

// dwellMs is how long each scene stays after its refresh (ux/PANEL-DEMO.md).
var dwellMs = [Scenes]uint32{6000, 10000}

// Show runs the scenes in order and loops: each entry is one full refresh of
// the scene, then nothing redraws until its dwell ends. The five panel keys
// steer it (see act). All state is in the value; Step and Poll allocate
// nothing.
type Show struct {
	r       *Renderer
	rowFn   func(y int, dst []byte) // r.Row, made once
	now     func() uint32           // millisecond clock, may wrap
	refresh func(row func(y int, dst []byte)) error
	keys    *panel.Buttons

	// Partial does one whole-window partial update from the frame the old rows
	// draw to the frame the new rows draw (the panel driver's FastUpdater). It
	// is optional: without it the pause mark and the menu's row moves draw
	// nothing.
	Partial        func(oldRow, newRow func(y int, dst []byte)) error
	oldRow, newRow func(y int, dst []byte) // r.Row under oldView / newView, made once
	oldView        View
	newView        View
	shown          View // what the glass shows

	armed  [panel.ButtonCount]bool // false for a key down at boot, until it is let go once
	queue  [panel.ButtonCount]panel.Button
	queued [panel.ButtonCount]bool // a press of the key is in queue: one per key
	nq     int

	// Logging (PANEL-BTN-2), all optional: Log gets each line (the slice is
	// reused, copy it if kept), Report reads the chip for the keys line, ID is
	// the build id on it.
	Log      func(line []byte)
	Report   func() KeyReport
	ID       string
	pins     [panel.ButtonCount]panel.InPin
	raw      [panel.ButtonCount]bool // last level read, true = high
	buf      [256]byte
	lastKeys uint32
	keysOut  bool

	menu      bool   // the menu page is up
	menuSel   int    // its selected row
	menuFrom  int    // the scene he was on when he opened it
	menuSince uint32 // clock at the menu's last key

	scene   int
	since   uint32 // clock after the current scene's refresh, or the resume time less the dwell run so far
	elapsed uint32 // dwell already run when the show was paused
	paused  bool
	started bool
	Err     error // the last refresh's error, nil after an ok one
}

// NewShow returns a show over r. refresh does one full refresh with the rows
// row gives (the panel driver's full update); now is the millisecond clock;
// pins are the five keys, configured as inputs with pull-up (low is pressed).
// A key that is low now was held through the boot and is ignored until it has
// been let go once.
func NewShow(r *Renderer, now func() uint32, pins [panel.ButtonCount]panel.InPin, refresh func(row func(y int, dst []byte)) error) *Show {
	s := &Show{r: r, rowFn: r.Row, now: now, refresh: refresh, keys: panel.NewButtons(pins), pins: pins}
	s.oldRow = func(y int, dst []byte) { s.r.SetView(s.oldView); s.r.Row(y, dst) }
	s.newRow = func(y int, dst []byte) { s.r.SetView(s.newView); s.r.Row(y, dst) }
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
			return
		}
		if s.Log != nil {
			s.emit(AppendBtn(s.buf[:0], e.Button, e.Kind))
		}
		switch {
		case e.Kind == panel.Release:
			s.armed[e.Button] = true
		case !s.armed[e.Button]:
			if s.Log != nil {
				s.emit(AppendIgnored(s.buf[:0], e.Button, "boot-held"))
			}
		case !s.queued[e.Button]:
			s.queued[e.Button] = true
			s.queue[s.nq] = e.Button
			s.nq++
		}
	}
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
func (s *Show) pop() panel.Button {
	b := s.queue[0]
	copy(s.queue[:], s.queue[1:s.nq])
	s.nq--
	s.queued[b] = false
	return b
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
	if s.menu && s.now()-s.menuSince >= menuIdleMs {
		s.logAct("menu-close", s.menuFrom)
		s.closeMenu()
		refreshed = true
	}
	if !s.paused && !s.menu && s.now()-s.since >= dwellMs[s.scene] {
		s.enter((s.scene + 1) % Scenes)
		refreshed = true
	}
	return refreshed
}

// act applies one press and reports whether it updated the panel.
//
//	down    next scene, at once, with its full refresh; paused, one frame on
//	up      previous scene, the same way; paused, one frame back
//	confirm pause or resume: one partial update puts the pause mark on or off
//	exit    scene 1, running, with its refresh, from any state
//	menu    the menu page (see actMenu)
func (s *Show) act(b panel.Button) bool {
	if s.menu {
		return s.actMenu(b)
	}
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
		s.menu, s.menuFrom, s.menuSel = true, s.scene, s.scene
		s.show(View{Scene: SceneMenu, Row: s.menuSel})
		s.menuSince = s.now()
		return true
	}
	return false
}

// menuIdleMs is how long the menu page stays up with no key.
const menuIdleMs = 10000

// actMenu applies one press while the menu page is up: down and up move the
// selection (one partial update each), confirm opens the selected scene with
// its full refresh, a second menu press closes the page and returns to where
// he was (paused or running, with the mark), and exit goes to scene 1.
func (s *Show) actMenu(b panel.Button) bool {
	switch b {
	case panel.Down, panel.Up:
		if b == panel.Down {
			s.menuSel = (s.menuSel + 1) % Scenes
		} else {
			s.menuSel = (s.menuSel + Scenes - 1) % Scenes
		}
		s.logMove(s.menuSel)
		s.partial("menu", View{Scene: SceneMenu, Row: s.menuSel})
		s.menuSince = s.now()
	case panel.Confirm:
		s.logAct("menu-pick", s.menuSel)
		s.menu, s.paused = false, false
		s.enter(s.menuSel)
	case panel.Menu:
		s.logAct("menu-close", s.menuFrom)
		s.closeMenu()
	case panel.Exit:
		s.logAct("exit", SceneTitle)
		s.menu, s.paused = false, false
		s.enter(SceneTitle)
	}
	return true
}

// closeMenu returns to the scene he opened the menu from, in the state he left
// it, with a full refresh.
func (s *Show) closeMenu() {
	s.menu = false
	s.scene = s.menuFrom
	s.show(View{Scene: s.menuFrom, Paused: s.paused})
	if !s.paused { // paused, the dwell clock stays stopped
		s.since = s.now()
	}
}

// stepFrame steps the paused scene one frame (dir +1 forward, -1 back) and
// reports whether it redrew. Scenes 1 and 2 are static, so there is no frame
// to step and nothing happens; the animated scenes will fill this in.
func (s *Show) stepFrame(dir int) bool { return false }

// enter makes scene the scene on the glass, running: one full refresh of it,
// and the dwell clock starts when the refresh ends.
func (s *Show) enter(scene int) {
	s.scene = scene
	s.show(View{Scene: scene})
	s.since = s.now()
}

// show does one full refresh of the view v.
func (s *Show) show(v View) {
	s.r.SetView(v)
	if s.Log != nil {
		s.emit(AppendRefresh(s.buf[:0], v.Scene, s.now()))
	}
	s.Err = s.refresh(s.rowFn)
	s.shown = v
}

// partial does one whole-window partial update from what the glass shows to
// v, and logs it as what ("pause", "resume", "menu"). Without a Partial
// function the glass is left as it is.
func (s *Show) partial(what string, v View) {
	if s.Partial == nil {
		return
	}
	if s.Log != nil {
		s.emit(AppendPartial(s.buf[:0], what, s.now()))
	}
	s.oldView, s.newView = s.shown, v
	s.Err = s.Partial(s.oldRow, s.newRow)
	s.shown = v
}

func (s *Show) logAct(act string, scene int) {
	if s.Log != nil {
		s.emit(AppendAct(s.buf[:0], act, scene))
	}
}

func (s *Show) logMove(row int) {
	if s.Log != nil {
		s.emit(AppendMove(s.buf[:0], row))
	}
}
