package demo

// dwellMs is how long each scene stays after its refresh (ux/PANEL-DEMO.md).
var dwellMs = [Scenes]uint32{6000, 10000}

// Show runs the scenes in order and loops: each entry is one full refresh of
// the scene, then nothing redraws until its dwell ends. All state is in the
// value; Step allocates nothing.
type Show struct {
	r       *Renderer
	rowFn   func(y int, dst []byte) // r.Row, made once
	now     func() uint32           // millisecond clock, may wrap
	refresh func(row func(y int, dst []byte)) error
	scene   int
	since   uint32 // clock after the current scene's refresh
	started bool
	Err     error // the last refresh's error, nil after an ok one
}

// NewShow returns a show over r. refresh does one full refresh with the rows
// row gives (the panel driver's full update); now is the millisecond clock.
func NewShow(r *Renderer, now func() uint32, refresh func(row func(y int, dst []byte)) error) *Show {
	return &Show{r: r, rowFn: r.Row, now: now, refresh: refresh}
}

// Scene is the scene on the glass (or being drawn).
func (s *Show) Scene() int { return s.scene }

// Step enters the first scene on its first call and the next scene (the first
// after the last) when the current one's dwell has run out, measured from the
// end of its refresh. It reports whether it refreshed the panel. A failed
// refresh is not retried: the scene counts as entered, Err holds the error,
// and the show moves on after the dwell.
func (s *Show) Step() bool {
	if s.started && s.now()-s.since < dwellMs[s.scene] {
		return false
	}
	if s.started {
		s.scene = (s.scene + 1) % Scenes
	}
	s.started = true
	s.r.SetScene(s.scene)
	s.Err = s.refresh(s.rowFn)
	s.since = s.now()
	return true
}
