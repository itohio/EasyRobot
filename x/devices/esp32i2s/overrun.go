package esp32i2s

// RingBlocks is the number of receive buffers TinyGo's I2S keeps (i2sBufferCount, machine_esp32xx_i2s.go:55). Each is one block of Words words.
// When all of them hold blocks the reader has not taken, the interrupt hands the DMA a scratch buffer and the block that completes is lost
// (nextRx, x:485-492): no count, no error.
const RingBlocks = 4

// blocksProduced is how many whole blocks the stream has made in elapsedNs at milliHz (a frame rate in millihertz, so a rate with a fraction
// keeps its fraction), from the time of Start. It splits the elapsed time into seconds and a remainder so that the product stays below 2^63
// for runs of days (a plain ns x mHz overflows after about 55 hours).
func blocksProduced(elapsedNs int64, milliHz uint64) uint64 {
	if elapsedNs <= 0 {
		return 0
	}
	const nsPerSecond = 1_000_000_000
	sec, rem := uint64(elapsedNs)/nsPerSecond, uint64(elapsedNs)%nsPerSecond
	milliFrames := sec*milliHz + rem*milliHz/nsPerSecond
	return milliFrames / 1000 / BlockFrames
}

// overrunsAtLeast is the number of blocks that must have been lost when the stream has made produced blocks and the reader has taken taken
// of them: the ring holds RingBlocks the reader has not taken, and every block beyond that was dropped. It is a lower bound, because the ring
// may hold fewer than RingBlocks at that moment (the reader has just taken one), so the count is within RingBlocks of the truth, below it, and that gap does not grow with a run that stays behind. A
// clock that runs slow against the stream (crystal error) makes produced fall short, never exceed, so it never counts a drop that did not
// happen; it is never negative.
func overrunsAtLeast(produced uint64, taken uint32) uint32 {
	if produced <= uint64(taken)+RingBlocks {
		return 0
	}
	return uint32(produced - uint64(taken) - RingBlocks)
}

// Overruns is the number of receive blocks TinyGo's ring dropped since Start because Take did not come for them in time, at least (the
// ring's own counters are TinyGo's, private, and not readable from here; this is derived on the read path from the clock). Each count is one
// block of BlockFrames frames, 1.33 ms at 48 kHz, missing from the stream the reader sees: the next block Take returns follows it in the
// data, not in time.
//
// Semantics:
//   - It is a lower bound (overrunsAtLeast), within RingBlocks of the blocks lost: after a stall the reader's drain of the queued blocks hides
//     up to that many. The count never falls while the stream runs.
//   - Take updates it, so it moves only when Take returns: a reader stuck in a long call shows the loss on its next Take.
//   - The clock is the stream's (Now) and the rate is the divider's actual SampleRate, so a rate error of 50 ppm (a crystal) over ten minutes
//     is about 22 blocks, a count of 0 to 22 that is not a loss; a loss in the hundreds is one.
//   - Start restarts it from 0. Stop leaves the last run's figure readable.
//
// Any goroutine may read it.
func (p *Port) Overruns() uint32 { return p.overruns.Load() }

// noteOverruns raises the count to the lower bound at now, with taken blocks taken. It never lowers it. Only Take calls it, so the count
// has one writer and the compare-and-store below does not race with another store.
func (p *Port) noteOverruns(now int64, taken uint32) {
	n := overrunsAtLeast(blocksProduced(now-p.t0, p.milliHz), taken)
	if n > p.overruns.Load() {
		p.overruns.Store(n)
	}
}
