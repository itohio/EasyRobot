package i2s

// book is the block bookkeeping of the RP2040 port, with no hardware in it so the host can test it: which block the DMA has finished, which
// the audio core takes next, whether it holds one, what is counted when the core is late or a channel is found running. The port (rp2040.go)
// keeps one in its state and wraps the register reads and writes around these methods; the RAM loop (ram_rp2040.go) keeps done and taken in
// step by hand, because it may call nothing.
//
// Blocks are numbered by the DMA completion count from 0 at the restart: block n is in the half n&1 of the buffers, which is also its DMA
// channel, and every block is words long, an even number, so no recovery can change the word parity of either stream. The book never
// writes a buffer: a half the DMA may be reading is not the CPU's to write, so a late core repeats a block, counted, instead of tearing one.
type book struct {
	words    uint32 // the block length in words (two per frame)
	done     uint32 // blocks the DMA has finished (the receive completions)
	taken    uint32 // the next block the audio core takes
	skips    uint32 // blocks the audio core was too late for
	drops    uint32 // blocks lost: skipped by a late core, or in flight when a channel was found running
	resyncs  uint32 // recovery events
	busyHits uint32 // re-arms refused because the channel was still running
	busySeen uint32 // busyHits as take last handled it
	late     uint32 // blocks released after the DMA had started on them again
	seq      uint32 // the number of the block take returned last
	held     bool   // a block is out
}

// restart is the start of a port: every count is zero, the first block is block 0, nothing is held.
func (k *book) restart(words uint32) {
	*k = book{words: words}
}

// complete is one finished receive block: it counts the block, and reports whether the DMA channels may be re-armed. A channel that is
// still running (busy) must not be written: its block would restart at an arbitrary word, and an odd word swaps the channels. That is a
// fault: it is counted, the re-arm is skipped, and take skips what is in flight.
func (k *book) complete(busy bool) (rearm bool) {
	if busy {
		k.busyHits++
	}
	k.done++
	return !busy
}

// take hands out the next block, given the completion count the caller just read (more than taken). A late core and a refused re-arm both
// end in the newest finished block: the blocks before it are skipped, as whole blocks, and counted. It returns the number of the block, whose
// half is seq&1. A block must be released before the next is taken.
//
//go:section .ramfuncs
//go:noinline
func (k *book) take(done uint32) (seq uint32, err error) {
	if k.held {
		return 0, ErrBlockHeld
	}
	if k.busyHits != k.busySeen {
		k.busySeen = k.busyHits
		k.drops++
		k.resyncs++
		if done-k.taken > 1 {
			k.taken = done - 1
		}
	}
	if done-k.taken > 1 { // fell behind
		missed := done - 1 - k.taken
		k.skips += missed
		k.drops += missed
		k.resyncs++
		k.taken = done - 1
	}
	k.seq = k.taken
	k.taken++
	k.held = true
	return k.seq, nil
}

// handOut is what Take does with the book once a block has finished: it numbers the next block (take: a late core gets the newest one, the
// blocks before it are skipped and counted) and slices its two halves out of the buffers. It reads nothing but the book and writes nothing
// at all: a block the core was too late for keeps the words its transmit half held, so the DMA plays them again (a repeat, counted in
// Stats.Skips or Stats.BusyHits), and never zeros, fades or rewrites a half that the DMA may be reading. A host test holds it to that.
//
//go:section .ramfuncs
//go:noinline
func handOut(k *book, rx, tx *[2][MaxBlockFrames * 2]uint32, done uint32) (Block, error) {
	if k == nil || rx == nil || tx == nil { // explicit, so the compiler adds no nil-check panic call (a call into flash)
		return Block{}, ErrNotHeld
	}
	seq, err := k.take(done)
	if err != nil {
		return Block{}, err
	}
	h := seq & 1
	n := min(k.words, uint32(len(rx[h]))) // Configure keeps words within the buffer; the clamp lets the compiler see it: no slice-bounds panic call
	return Block{RX: rx[h][:n], TX: tx[h][:n], Seq: seq}, nil
}

// release gives the block back. It is an error to release a block that is not held: never taken, released twice, or an old copy. done is
// the completion count now, and running whether the transmit channel of the block's half has started its next run: a block released after
// either had its receive words overwritten or its transmit words read before they were written, and is counted in late (the return value).
//
//go:section .ramfuncs
//go:noinline
func (k *book) release(seq, done uint32, txRunning bool) (late bool, err error) {
	if !k.held || seq != k.seq {
		return false, ErrNotHeld
	}
	k.held = false
	if done != seq+1 || txRunning {
		k.late++
		return true, nil
	}
	return false, nil
}

// i2sProgress is one sample of the transmit and receive DMA progress of a block's other half and of the data state machine's FIFO levels, in
// words. The registers cannot be read at one instant, so the DMA progress is read before and after the levels (pt0/pr0 and pt1/pr1): a word
// that crossed between the reads (a FIFO word moved by the DMA, which changes the level and the progress together) shows as a difference, and
// the sample is read again.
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

// offset is the consumed-minus-produced word count: the words the state machine has taken from the transmit FIFO (the DMA has written pt of
// them into it, txLevel are still there) minus the words it has put into the receive FIFO (the DMA has taken pr of them out, rxLevel are still
// there). It is the port's txLead while the directions are in step, whatever the FIFO levels are (they cancel).
func (s *i2sProgress) offset() int32 { return (s.pt0 - s.txLevel) - (s.pr0 + s.rxLevel) }

// txLead is the offset, in words, of a port whose two directions are in step. It is derived from the programs, not measured on a board:
//
// The data state machine pulls the next transmit word into its shift register as the last bit of the word before it leaves (autopull), and
// pushes a receive word as its last bit is shifted in, in the same BCK period and a few clocks after; so with Philips framing on both lines it
// has pulled one word more than it has pushed (1). A left-justified receive line starts with one empty word pushed by the preload (i2sRXPreload),
// which makes the machine push one more (-1); a left-justified transmit line pulls its first word one BCK early (i2sTXPreload), which makes it
// pull one fewer (-1). For the few clocks between a pull and the push next to it the offset reads one more, which is why an odd skew counts only
// once it persists (i2sSkewRun). Only the parity matters for skewOdd.
func txLead(rx, tx Format) int32 {
	lead := int32(1)
	if rx == LeftJustified {
		lead--
	}
	if tx == LeftJustified {
		lead--
	}
	return lead
}

// skewOdd reports an odd word skew against lead: frames are L,R word pairs, so with an odd skew the transmit stream pairs the right word of
// one frame with the left word of the next, and the channels swap or mix.
func skewOdd(off, lead int32) bool { return (off-lead)&1 != 0 }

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
	lagMax uint32
	offMin uint32
	offMax uint32
}

// i2sExtremesRestart is an empty window: no lag seen, the extremes at the far ends so that the first sample sets both.
func i2sExtremesRestart() i2sExtremes {
	return i2sExtremes{lagMax: 0, offMin: 0x7FFFFFFF, offMax: 0x80000000}
}

// lag records how many words the next receive channel had moved at the check.
func (e i2sExtremes) lag(words uint32) i2sExtremes {
	if words > e.lagMax {
		e.lagMax = words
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
