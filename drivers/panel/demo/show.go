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
	if !s.paused && s.now()-s.since >= dwellMs[s.scene] {
		s.enter((s.scene + 1) % Scenes)
		refreshed = true
	}
	return refreshed
}

// act applies one press and reports whether it refreshed the panel.
//
//	down  next scene, at once, with its full refresh; paused, one frame on
//	up    previous scene, the same way; paused, one frame back
//	confirm pause or resume: paused, the dwell clock stops and the scene stays
//	exit  scene 1, running, with its refresh, from any state
//	menu  nothing yet (the menu page is a later slice)
func (s *Show) act(b panel.Button) bool {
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
			s.since = s.now() - s.elapsed
		} else {
			s.logAct("pause", s.scene)
			s.paused = true
			s.elapsed = s.now() - s.since
		}
	case panel.Exit:
		s.logAct("exit", SceneTitle)
		s.paused = false
		s.enter(SceneTitle)
		return true
	default:
		s.logAct("menu-ignored", s.scene)
	}
	return false
}

func (s *Show) logAct(act string, scene int) {
	if s.Log != nil {
		s.emit(AppendAct(s.buf[:0], act, scene))
	}
}

// stepFrame steps the paused scene one frame (dir +1 forward, -1 back) and
// reports whether it redrew. Scenes 1 and 2 are static, so there is no frame
// to step and nothing happens; the animated scenes will fill this in.
func (s *Show) stepFrame(dir int) bool { return false }

// enter makes scene the scene on the glass: one full refresh of it, and the
// dwell clock starts when the refresh ends.
func (s *Show) enter(scene int) {
	s.scene = scene
	s.r.SetScene(scene)
	if s.Log != nil {
		s.emit(AppendRefresh(s.buf[:0], scene, s.now()))
	}
	s.Err = s.refresh(s.rowFn)
	s.since = s.now()
}
