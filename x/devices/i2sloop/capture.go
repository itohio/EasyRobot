package i2sloop

// Capture is the audio core's half of the test: it makes the signal block by block and, when asked, records the words sent and
// received for CaptureFrames frames, from the next block at once (a listening capture: the tone only) or from a marker it sends at the next
// block that starts a tone period (a latency capture). It allocates nothing and is for one core to call; the other core asks by
// counting up a request number and reads TX and RX when Block reports that number done.
type Capture struct {
	// TX and RX hold the words sent and received (interleaved), frame 0 being the marker frame, once Block has reported the request done.
	TX, RX [2 * CaptureFrames]uint32

	stim   Stimulus
	pos    int    // frames recorded of the running capture
	served uint32 // the request served last
}

// Block fills tx with the next block of the signal and, for the request number req (the counter of the other core; a number
// that differs from the last one served asks for a capture), records tx and the received block rx. latency says what the request
// asks for, and is read with it: true, the capture starts at the next block whose first frame is a tone period's start and that frame is
// the marker (the only marker the signal carries); false, it starts at the next block and the signal carries no marker. It returns
// req when this block completed the capture. rx and tx are one block each, of BlockFrames frames.
func (c *Capture) Block(req uint32, latency bool, rx, tx []uint32) (done uint32, ok bool) {
	on := c.pos > 0 || (req != c.served && (!latency || c.stim.AtMarker())) // a capture runs from its first block to its end
	if on && c.pos == 0 && latency {
		c.stim.Mark = true
	}
	c.stim.Fill(tx)
	if !on {
		return 0, false
	}
	copy(c.TX[2*c.pos:], tx)
	copy(c.RX[2*c.pos:], rx)
	if c.pos += len(rx) / 2; c.pos < CaptureFrames {
		return 0, false
	}
	c.pos, c.served = 0, req
	return req, true
}
