package main

// gapCounter counts the audio blocks a program did not get, from Block.Seq: Seq counts the blocks since Start, so a jump of more than one between two
// Takes is blocks skipped (x/devices/i2s.Block). An I2S receive overrun is silent otherwise.
type gapCounter struct {
	last   uint32
	seen   bool   // last is set
	Blocks uint32 // blocks taken
	Lost   uint32 // blocks skipped between two Takes
}

// see records the block with sequence number seq.
func (g *gapCounter) see(seq uint32) {
	if g.seen {
		g.Lost += seq - g.last - 1 // uint32 arithmetic: right across the wrap
	}
	g.last, g.seen = seq, true
	g.Blocks++
}
