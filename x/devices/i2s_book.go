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
