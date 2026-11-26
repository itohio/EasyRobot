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
}

// Reset says that the controller is no longer powered and set up: call it
// after anything that cuts the panel's power, a full refresh included (it
// powers up from off and ends in deep sleep). The next Update powers up.
func (u *FastUpdater) Reset() { u.powered = false }

// Update changes what the glass shows from the frame old to the frame new, for
// a glass that shows old exactly. old and new fill row y (RowBytes, bit 1
// white); each is called for y = 0 … 299 in order. When the controller is not
// powered it first powers up from off as for the other updates, sends the
// partial setup and turns the supplies on. It returns the refresh's BUSY low
// time in ms; a power-on or refresh that never pulls BUSY low is ErrBusy and
// leaves the controller marked unpowered, so the next Update starts over.
func (u *FastUpdater) Update(b Boot, d *SSD1683, old, new func(y int, dst []byte)) (refreshLowMs int, err error) {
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
	refreshLowMs, err = d.fastStep(old, new)
	if err != nil {
		u.powered = false
	}
	return refreshLowMs, err
}

// fastStep is one fast update on a powered controller: no reset, setup or
// power cycle. It writes the old plane (0x10) and the new plane (0x13) over the
// whole glass, turns partial mode on over fastPTL, sends the step tables
// (pathDUTables), refreshes and turns partial mode off.
func (d *SSD1683) fastStep(old, new func(y int, dst []byte)) (refreshLowMs int, err error) {
	if err := d.waitHigh(resetTimeoutMs); err != nil {
		return 0, err
	}
	d.writeRAM(cmdDataOld, old)
	d.writeRAM(cmdDataNew, new)
	d.command(cmdPartialIn)
	d.command(cmdPartialWindow)
	d.data(fastPTL[:])
	d.writeTables(&pathDUTables)
	d.command(cmdRefresh)
	refreshLowMs, err = d.waitPulse(refreshTimeoutMs)
	d.command(cmdPartialOut)
	return refreshLowMs, err
}
