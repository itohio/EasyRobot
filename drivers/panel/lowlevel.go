package panel

// The exported low-level seam of SSD1683, for code that talks to the
// controller from another package (the bring-up probes and the ladder, as they
// move out of this one). Each method is the unexported primitive of the same
// name, unchanged: the driver's own code keeps calling those.

// SendCommand sends one command byte (D/C low) and up to five parameters
// (D/C high), with CS held low around each write.
func (d *SSD1683) SendCommand(cmd byte, params ...byte) { d.command(cmd, params...) }

// SendData sends p with D/C high.
func (d *SSD1683) SendData(p []byte) { d.data(p) }

// WaitHigh polls BUSY every millisecond for at most timeoutMs until it reads
// high (idle); ErrBusy if it never does.
func (d *SSD1683) WaitHigh(timeoutMs int) error { return d.waitHigh(timeoutMs) }

// WaitLow polls BUSY every millisecond for at most timeoutMs until it reads
// low; ErrBusy if it never does.
func (d *SSD1683) WaitLow(timeoutMs int) error { return d.waitLow(timeoutMs) }

// WaitPulse polls BUSY every millisecond for at most timeoutMs, returning once
// it has read low and then high again, with the number of low reads; ErrBusy if
// BUSY never reads low or is still low at the end.
func (d *SSD1683) WaitPulse(timeoutMs int) (lowMs int, err error) { return d.waitPulse(timeoutMs) }
