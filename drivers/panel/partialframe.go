package panel

// FastUpdater does whole-window fast updates (the `pattern path` step: the
// 12-frame clearing drive, the 3-frame black drive, partial mode over the full
// 400×300 glass) from two row callbacks, with no framebuffer and no
// allocation. The controller stays powered between updates, so consecutive
// updates (a Life generation every 330 ms) cost only the planes and the
// refresh, about 297 ms each; the first one after a power-up from off, or
// after Reset, powers it up first.
type FastUpdater struct {
	powered bool
	// Grey holds the times of the last GreyRefresh.
	Grey GreyTimes
}

// Reset says that the controller is no longer powered and set up: call it
// after anything that cuts the panel's power, a full refresh included (it
// powers up from off and ends in deep sleep). The next Update powers up.
func (u *FastUpdater) Reset() { u.powered = false }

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
	return u.update(b, d, old, new, &pathDUTables)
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
	if !u.powered {
		b.powerUp(false)
		b.Restore()
		if err := d.waitHigh(resetTimeoutMs); err != nil {
			return 0, err
		}
		d.setup(vcomIntervalPartial)
		d.command(cmdPowerOn)
		if _, err := d.waitPulse(resetTimeoutMs); err != nil {
			return 0, err
		}
		u.powered = true
	}
	setPTL(0, Width-1, 0, Height-1)
	refreshLowMs, err = d.fastStep(old, new, tables)
	if err != nil {
		u.powered = false
	}
	return refreshLowMs, err
}

// fastStep is one fast update on a powered controller: no reset, setup or
// power cycle. It writes the old plane (0x10) and the new plane (0x13) over the
// whole glass, turns partial mode on over fastPTL, sends the step tables
// (pathDUTables or uiDUTables), refreshes and turns partial mode off.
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
