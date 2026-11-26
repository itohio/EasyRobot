package panel

// FastUpdater does whole-window fast updates (the `pattern path` step: the
// 12-frame clearing drive, the 3-frame black drive, partial mode over the full
// 400×300 glass) from two row callbacks, with no framebuffer and no
// allocation. The controller stays powered between updates, so consecutive
// updates (a Life generation every 330 ms) cost only the planes and the
// refresh, about 297 ms each; the first one after a power-up from off, or
// after Reset, powers it up first.
type FastUpdater struct {
	// Mode is the drive tables: ModeDefault, the zero value, is the 12/3-frame
	// path the demo has always used.
	Mode    Mode
	powered bool
	// Grey holds the times of the last GreyRefresh.
	Grey GreyTimes
	// ramKnown is set when the controller's two planes agree everywhere but
	// in last, the box the previous update changed: only then may a later
	// update write less than the whole glass.
	ramKnown bool
	last     box
	a, b     [RowBytes]byte // two rows, to find what changed
	tab      [5][42]byte    // the mode's tables for the update on the bus
}

// box is a byte-column and row rectangle of the glass, inclusive; empty when
// c1 < c0.
type box struct{ c0, c1, y0, y1 int }

var (
	wholeBox = box{0, RowBytes - 1, 0, Height - 1}
	noBox    = box{RowBytes, -1, Height, -1}
)

func (b box) empty() bool { return b.c1 < b.c0 }

func (b box) join(o box) box {
	switch {
	case b.empty():
		return o
	case o.empty():
		return b
	}
	return box{min(b.c0, o.c0), max(b.c1, o.c1), min(b.y0, o.y0), max(b.y1, o.y1)}
}

// Reset says that the controller is no longer powered and set up: call it
// after anything that cuts the panel's power, a full refresh included (it
// powers up from off and ends in deep sleep). The next Update powers up.
func (u *FastUpdater) Reset() { u.powered, u.ramKnown = false, false }

// GreyTimes are the BUSY low times, in ms, of the two refreshes of the last
// GreyRefresh: the white clear and the four-grey drive.
type GreyTimes struct{ ClearMs, GreyMs int }

// GreyRefresh is Show.Grey's function for a demo that also uses fast updates:
// the four-grey refresh of Boot.GreyRefresh, preceded by a GC full refresh to
// white, with the updater reset first.
//
// The clear is needed because the grey tables only drive toward black, from
// white (VDH for d frames, then GND): started from whatever is on the glass the
// entry would ghost the scene before it, and a second refresh over the picture
// would dose every grey pixel twice. A failed clear stops the refresh: the greys
// are not driven onto a glass of unknown state. Both refreshes are full ones,
// which power the panel off, so the next fast update powers up again. The times
// of the last call are in u.Grey.
func (u *FastUpdater) GreyRefresh(b Boot, d *SSD1683) func(tables *[5][42]byte, planeOld, planeNew func(y int, dst []byte)) error {
	return func(tables *[5][42]byte, planeOld, planeNew func(y int, dst []byte)) error {
		u.Reset()
		u.Grey = GreyTimes{}
		clearMs, err := b.FullFrame(d, whiteRow)
		u.Grey.ClearMs = clearMs
		if err != nil {
			return err
		}
		greyMs, err := b.FourGrey(d, tables, planeOld, planeNew)
		u.Grey.GreyMs = greyMs
		return err
	}
}

// Update changes what the glass shows from the frame old to the frame new, for
// a glass that shows old exactly. old and new fill row y (RowBytes, bit 1
// white); each is called for y = 0 … 299 in order. When the controller is not
// powered it first powers up from off as for the other updates, sends the
// partial setup and turns the supplies on. It returns the refresh's BUSY low
// time in ms; a power-on or refresh that never pulls BUSY low is ErrBusy and
// leaves the controller marked unpowered, so the next Update starts over.
func (u *FastUpdater) Update(b Boot, d *SSD1683, old, new func(y int, dst []byte)) (refreshLowMs int, err error) {
	return u.update(b, d, old, new, u.modeTables())
}

// UpdateUI is Update for the interface: the menu's row moves and the pause
// mark. The tables are the step's (uiDUTables) with a longer black drive, VDH
// for uiBlackFrames frames instead of pathStepFrames, so that a pixel going from
// white to black lands black and not grey; the 12-frame clearing drive is kept.
// Life and Boids use Update.
func (u *FastUpdater) UpdateUI(b Boot, d *SSD1683, old, new func(y int, dst []byte)) (refreshLowMs int, err error) {
	return u.update(b, d, old, new, &uiDUTables)
}

func (u *FastUpdater) update(b Boot, d *SSD1683, old, new func(y int, dst []byte), tables *[5][42]byte) (refreshLowMs int, err error) {
	if err := u.powerUp(b, d); err != nil {
		return 0, err
	}
	setPTL(0, Width-1, 0, Height-1)
	refreshLowMs, err = d.fastStep(old, new, tables)
	u.ramKnown, u.last = err == nil, wholeBox // both planes written whole: what differs is anywhere
	if err != nil {
		u.powered = false
	}
	return refreshLowMs, err
}

// powerUp powers the controller up from off, sends the partial setup and
// turns the supplies on, unless it already is. The RAM is unknown after it.
func (u *FastUpdater) powerUp(b Boot, d *SSD1683) error {
	if u.powered {
		return nil
	}
	u.ramKnown = false
	b.powerUp(false)
	b.Restore()
	if err := d.waitHigh(resetTimeoutMs); err != nil {
		return err
	}
	d.setup(vcomIntervalPartial)
	d.command(cmdPowerOn)
	if _, err := d.waitPulse(resetTimeoutMs); err != nil {
		return err
	}
	u.powered = true
	return nil
}

// UpdateChanged is Update that writes only what changed: it compares the
// rows of old and new, and sends the byte columns and rows of the box that
// differs (the window 0x90 is that box) instead of both whole planes, so a
// 40×24 mark costs 240 bytes on the bus, not 30,000. The controller keeps the
// planes of the last update, which would drive those pixels again, so the
// window also covers the box the last update changed, where old and new are
// equal by now. The first update after a power-up, or after a failure or
// Update, writes the whole glass (the RAM is unknown) in the order Update
// sends it, as does one whose window comes out as the whole glass. Frames
// that do not differ send nothing and return 0. The rows of old and new are
// asked for twice inside the box, once outside it, and the call allocates
// nothing. Not tried on the glass: the window-only order (partial mode on, the
// window, then the two planes' window bytes) follows the datasheet and is
// checked here against a fake bus only.
func (u *FastUpdater) UpdateChanged(b Boot, d *SSD1683, old, new func(y int, dst []byte)) (refreshLowMs int, err error) {
	if err := u.powerUp(b, d); err != nil {
		return 0, err
	}
	changed := u.diff(old, new)
	if changed.empty() {
		return 0, nil
	}
	win := changed
	if u.ramKnown {
		win = changed.join(u.last)
	} else {
		win = wholeBox
	}
	if win == wholeBox {
		setPTL(0, Width-1, 0, Height-1)
		refreshLowMs, err = d.fastStep(old, new, u.modeTables())
	} else {
		setPTL(int16(win.c0*8), int16(win.c1*8+7), int16(win.y0), int16(win.y1))
		refreshLowMs, err = d.windowStep(old, new, win, u.modeTables())
	}
	u.ramKnown, u.last = err == nil, changed
	if err != nil {
		u.powered = false
	}
	return refreshLowMs, err
}

// diff is the box that holds every byte in which old and new differ.
func (u *FastUpdater) diff(old, new func(y int, dst []byte)) box {
	c := noBox
	for y := range Height {
		old(y, u.a[:])
		new(y, u.b[:])
		for i := range RowBytes {
			if u.a[i] != u.b[i] {
				c = c.join(box{i, i, y, y})
			}
		}
	}
	return c
}

// fastStep is one fast update on a powered controller: no reset, setup or
// power cycle. It writes the old plane (0x10) and the new plane (0x13) over the
// whole glass, turns partial mode on over fastPTL, sends the step tables
// (the mode's, or uiDUTables for UpdateUI), refreshes and turns partial mode off.
func (d *SSD1683) fastStep(old, new func(y int, dst []byte), tables *[5][42]byte) (refreshLowMs int, err error) {
	if err := d.waitHigh(resetTimeoutMs); err != nil {
		return 0, err
	}
	d.writeRAM(cmdDataOld, old)
	d.writeRAM(cmdDataNew, new)
	d.command(cmdPartialIn)
	d.command(cmdPartialWindow)
	d.data(fastPTL[:])
	d.writeTables(tables)
	d.command(cmdRefresh)
	refreshLowMs, err = d.waitPulse(refreshTimeoutMs)
	d.command(cmdPartialOut)
	return refreshLowMs, err
}

// windowStep is one fast update on a powered controller that writes only the
// window w: partial mode on, the window (fastPTL, set by the caller), the old
// plane's and the new plane's bytes of w, the step tables, refresh and
// partial mode off.
func (d *SSD1683) windowStep(old, new func(y int, dst []byte), w box, tables *[5][42]byte) (refreshLowMs int, err error) {
	if err := d.waitHigh(resetTimeoutMs); err != nil {
		return 0, err
	}
	d.command(cmdPartialIn)
	d.command(cmdPartialWindow)
	d.data(fastPTL[:])
	d.writeWindow(cmdDataOld, old, w)
	d.writeWindow(cmdDataNew, new, w)
	d.writeTables(tables)
	d.command(cmdRefresh)
	refreshLowMs, err = d.waitPulse(refreshTimeoutMs)
	d.command(cmdPartialOut)
	return refreshLowMs, err
}

// writeWindow sends the bytes of window w, row by row, into one RAM after cmd.
func (d *SSD1683) writeWindow(cmd byte, row func(y int, dst []byte), w box) {
	d.command(cmd)
	for y := w.y0; y <= w.y1; y++ {
		row(y, d.row[:])
		d.data(d.row[w.c0 : w.c1+1])
	}
}

// modeTables fills the updater's table buffer with the mode's tables and
// returns it (a pointer into the updater: the bus takes slices of it).
func (u *FastUpdater) modeTables() *[5][42]byte {
	u.Mode.fill(&u.tab)
	return &u.tab
}
