package panel

// PartialFrame changes what the glass shows, from the frame old to the frame
// new, with one whole-window partial update, for a glass that shows old
// exactly (a full update just drew it). The panel powers up from off as for
// the other updates, the controller gets the partial setup, old on 0x10 and
// new on 0x13 over the whole glass, partial mode over x 0–399, y 0–299, the
// vendor DU tables (20 frames, black solid), power on, the refresh, partial
// mode off, and power off (02), so nothing is left running. old and new fill
// row y (RowBytes, bit 1 white) and are called in order, 300 rows each. It
// returns the refresh's BUSY low time in ms; a power-on or refresh that never
// pulls BUSY low is ErrBusy.
func (b Boot) PartialFrame(d *SSD1683, old, new func(y int, dst []byte)) (refreshLowMs int, err error) {
	b.powerUp(false)
	b.Restore()
	return d.partialFrame(old, new)
}

// partialFrame is PartialFrame on a controller that has just been reset.
func (d *SSD1683) partialFrame(old, new func(y int, dst []byte)) (refreshLowMs int, err error) {
	if err := d.waitHigh(resetTimeoutMs); err != nil {
		return 0, err
	}
	d.setup(vcomIntervalPartial)
	d.writeRAM(cmdDataOld, old)
	d.writeRAM(cmdDataNew, new)
	d.command(cmdPartialIn)
	d.command(cmdPartialWindow)
	setPTL(0, Width-1, 0, Height-1)
	d.data(fastPTL[:])
	d.writeTables(&duTables)
	d.command(cmdPowerOn)
	if _, err := d.waitPulse(resetTimeoutMs); err != nil {
		return 0, err
	}
	d.command(cmdRefresh)
	refreshLowMs, err = d.waitPulse(refreshTimeoutMs)
	d.command(cmdPartialOut)
	d.command(cmdPowerOff)
	_, _ = d.waitPulse(resetTimeoutMs)
	return refreshLowMs, err
}
