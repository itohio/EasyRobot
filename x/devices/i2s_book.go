package devices

// i2sBook is the block bookkeeping of the RP2040 port, with no hardware in it so the host can test it: which block the DMA has finished, which the
// audio core takes next, what is dropped when the core is late or a channel is found running, and the counters that report it. The port (i2s_rp2040.go)
// embeds it in its shared state and wraps the register writes around these methods; the RAM loop (i2s_ram_rp2040.go) keeps done and taken in step
// by hand, because it may call nothing.
//
// Blocks are numbered by the DMA completion count from 0 at the restart: block n is in the half n&1 of the buffers, which is also its DMA channel,
// and every block is words long, an even number, so no recovery can change the word parity of either stream.
type i2sBook struct {
	words    uint32 // the block length in words (two per frame)
	done     uint32 // blocks the DMA has finished (the receive completions)
	taken    uint32 // the next block the audio core takes
	overruns uint32 // blocks the audio core was too late for
	drops    uint32 // block pairs dropped (late audio core, or a channel found running), with their transmit twins cleared
	resyncs  uint32 // recovery events
	busyHits uint32 // re-arms refused because the channel was still running
	busySeen uint32 // busyHits as take last handled it
	seq      uint32 // the number of the block take returned last
	rxCarry  [2]uint32
}

// restart is the start of a port: every count is zero, the first block is block 0.
func (k *i2sBook) restart(words uint32) {
	*k = i2sBook{words: words}
}

// complete is one finished receive block: it counts the block, and reports whether the DMA channels may be re-armed. A channel that is
// still running (busy) must not be written: its block would restart at an arbitrary word, and an odd word swaps the channels. That is a fault:
// it is counted, the re-arm is skipped, and take drops what is in flight.
func (k *i2sBook) complete(busy bool) (rearm bool) {
	if busy {
		k.busyHits++
	}
	k.done++
	return !busy
}

// take is what the audio core does to get its next block, given the completion count it just read. A refused re-arm and a late core both end in
// the drop path: the transmit twins that would be replayed are cleared (silence, never a stale repeat), the left-justified carry restarts, the blocks
// before the newest finished one are skipped (as whole blocks), and each is counted. It returns the half (0 or 1) of the block to process, whose
// number is k.seq.
func (k *i2sBook) take(done uint32, tx *[2][I2SMaxBlockFrames * 2]uint32) (half uint32) {
	if k.busyHits != k.busySeen {
		k.busySeen = k.busyHits
		clear(tx[0][:k.words])
		clear(tx[1][:k.words])
		k.drops++
		k.resyncs++
		k.rxCarry = [2]uint32{}
		k.taken, _ = i2sRecover(k.taken, done)
	}
	if done-k.taken > 1 { // fell behind
		missed := i2sDropMissed(tx, k.words, k.taken, done)
		k.overruns += missed
		k.drops += missed
		k.resyncs++
		k.taken, _ = i2sRecover(k.taken, done)
		k.rxCarry = [2]uint32{}
	}
	k.seq = k.taken
	half = k.taken & 1
	k.taken++
	return half
}

// The chip has one I2S port (PIO0 and DMA channels 0 to 3 are fixed), so the port values share one claim: inUse is the chip's flag and owns is the
// port value's own, true while it holds the claim. It is hardware-free so the host can test it.

// i2sAcquire takes the claim for a port value, and reports whether it holds it: true when it already does, or when nobody does (the claim is
// then taken), false when another port value holds it.
func i2sAcquire(inUse, owns *bool) bool {
	if *owns {
		return true
	}
	if *inUse {
		return false
	}
	*inUse, *owns = true, true
	return true
}

// i2sRelease gives the claim back if this port value holds it; it leaves another port value's claim alone, so a stale port cannot free the chip
// from under the port that has it now.
func i2sRelease(inUse, owns *bool) {
	if *owns {
		*inUse, *owns = false, false
	}
}

// i2sProgress is one sample of the transmit and receive DMA progress of a block's other half and of the data state machine's FIFO levels, in
// words. The registers cannot be read at one instant, so the DMA progress is read before and after the levels (pt0/pr0 and pt1/pr1): a word that
// crossed between the reads (a FIFO word moved by the DMA, which changes the level and the progress together) shows as a difference, and the
// sample is read again.
type i2sProgress struct {
	pt0, pr0 int32 // transmit and receive DMA words moved, read before the levels
	pt1, pr1 int32 // the same, read after
	txLevel  int32 // words in the transmit FIFO of the data state machine
	rxLevel  int32 // words in its receive FIFO
}

// i2sSampleTries bounds the re-reads of a sample that was not stable: the audio core cannot wait for a quiet bus, and a word crosses between the
// registers only once every 5 microseconds or so, so a few tries are enough.
const i2sSampleTries = 4

// stable reports whether no DMA word moved while the levels were read.
func (s *i2sProgress) stable() bool { return s.pt0 == s.pt1 && s.pr0 == s.pr1 }

// offset is the consumed-minus-produced word count: the words the state machine has taken from the transmit FIFO (the DMA has written pt of them
// into it, txLevel are still there) minus the words it has put into the receive FIFO (the DMA has taken pr of them out, rxLevel are still there).
// It is I2STXLead while the directions are in step, whatever the FIFO levels are (they cancel), which the DMA progress alone was not (it adds
// both levels).
func (s *i2sProgress) offset() int32 { return (s.pt0 - s.txLevel) - (s.pr0 + s.rxLevel) }

// i2sOddRun is how many blocks in a row must show an odd skew for it to count: one bad sample never does.
const i2sOddRun = 3

// i2sSkewRun is the rule that counts odd skews: run is how many blocks in a row showed an odd skew before this one, odd whether this one does.
// It returns the new run (saturating at i2sOddRun) and whether this block completes a run (the run just reached i2sOddRun: a run counts once,
// however long it lasts; an in-step block ends it).
func i2sSkewRun(run uint32, odd bool) (next uint32, counted bool) {
	if !odd {
		return 0, false
	}
	if run >= i2sOddRun {
		return i2sOddRun, false
	}
	run++
	return run, run == i2sOddRun
}

// i2sExtremes are the window extremes of the health sample: the most words the next receive channel had moved when a finished block was noticed,
// and the smallest and largest offset (int32 kept as bits, so the port can store them as plain words). The audio core is their only writer; it
// starts a new window when the request counter has moved (i2sNewWindow). Counters that only grow (blocks, drops, runs of odd skew...) are not
// here: nothing resets them, a reader takes differences.
type i2sExtremes struct {
	lateMax uint32
	offMin  uint32
	offMax  uint32
}

// i2sExtremesRestart is an empty window: no lateness seen, the extremes at the far ends so that the first sample sets both.
func i2sExtremesRestart() i2sExtremes {
	return i2sExtremes{lateMax: 0, offMin: 0x7FFFFFFF, offMax: 0x80000000}
}

// late records how many words the next receive channel had moved at the check.
func (e i2sExtremes) late(words uint32) i2sExtremes {
	if words > e.lateMax {
		e.lateMax = words
	}
	return e
}

// offset records one offset sample.
func (e i2sExtremes) offset(off int32) i2sExtremes {
	if off < int32(e.offMin) {
		e.offMin = uint32(off)
	}
	if off > int32(e.offMax) {
		e.offMax = uint32(off)
	}
	return e
}

// i2sNewWindow is the window request protocol: any core asks for a new window by incrementing req (a monotonic counter, never reset); the audio
// core keeps in seen the value it last acted on. It returns the value to keep and whether the extremes restart now. Any number of requests
// between two blocks make one restart; the counters wrap like uint32.
func i2sNewWindow(req, seen uint32) (nextSeen uint32, restart bool) {
	return req, req != seen
}
