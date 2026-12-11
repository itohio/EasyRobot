package i2s

// Stats are the port's health figures. The counters only grow from Start: nothing resets them, so a reader that wants a rate keeps the last
// value and takes the difference (uint32 arithmetic, so a wrap is harmless). NoticeLagMax, OffMin and OffMax are window extremes instead: they
// cover the blocks since the last NewWindow (or Start), and the audio core restarts them when it sees that NewWindow was called.
//
// Each figure says what it counts, where, and whether it can be heard. The ones that can be heard are Hazards' parts: on a healthy port
// Hazards() is 0 for as long as it runs.
type Stats struct {
	// Blocks: receive blocks the DMA has completed since Start (book.complete, called by service). A count, not a fault.
	Blocks uint32

	// Skips: whole blocks the audio core never took because it noticed a finished block more than one block late (book.take). The transmit
	// halves of the skipped blocks are not refilled, so the DMA plays what they held before: a repeated block. Audible: a repeat of up to
	// one block (1.3 ms) of old audio, a click. A hazard.
	Skips uint32

	// Drops: blocks lost, Skips plus the blocks given up when a re-arm was refused (book.take). Kept as a total for the old reports;
	// Hazards counts its parts, not Drops.
	Drops uint32

	// Resyncs: recovery events (book.take): the audio core jumped forward after a refused re-arm or after falling behind. Not itself a fault.
	Resyncs uint32

	// BusyHits: block re-arms refused because the DMA channel was still running (book.complete, from rearm). A running channel is never
	// rewritten (that would restart its block at an arbitrary word); the half it had keeps playing, so a block repeats. Audible: as Skips.
	// A hazard.
	BusyHits uint32

	// LateReleases: blocks released after the DMA had started on their halves again (book.release, called by Release): the receive half
	// the caller was reading was already being overwritten, or the transmit half it was writing was already being played. Audible: a torn
	// block, a click. A hazard.
	LateReleases uint32

	// RXBad: blocks in which a received word has bits set in the 8 bits under the 24-bit sample (RP2040.health, firstLowByteWord). They
	// are zero on the wire, so such a word was not read as the converter sent it. The bits themselves are below -144 dBFS; a wrong bit
	// higher up would be a click, and this count cannot see it. A reason to look at the line, not part of Hazards.
	RXBad uint32
	// RXBadWord and RXBadIndex are the first such word of the latest block that had any (0 until one does) and its index in that block
	// (even: left, odd: right): a rail value such as 0x7fffff80 is the ADC clipping, a word whose top bits are wrong is a misread.
	RXBadWord  uint32
	RXBadIndex uint32

	// TXStall: blocks in which the data state machine ran out of transmit words (RP2040.health, PIO FDEBUG TXSTALL): an underrun, the
	// DAC was fed late and a sample was held or the channels shifted. Audible: a click or a channel swap. A hazard.
	TXStall uint32

	// RXStall: blocks in which the receive FIFO was full when the state machine had a word (health, PIO FDEBUG RXSTALL): an overrun, a
	// captured word was held up. Audible as TXStall. A hazard.
	RXStall uint32

	// SkewOdd: runs of 3 blocks in a row sampled with an odd transmit/receive word skew (health, i2sSkewRun): the channels swap or mix.
	// A run counts once; one bad sample never counts. Audible: left and right swapped. Not part of Hazards (a framing fault, not a
	// handover fault) but must be 0 as well.
	SkewOdd uint32

	// NoticeLagMax: window maximum of how many words (of 2 x block frames; one word is half a frame time, 10.2 us at 48,828 Hz) the next
	// receive DMA channel had already moved when Take noticed that a block had finished (health, e.lag). It is how late the polling core
	// is, and it must stay well under a block (128 words) or a re-arm can come after the chain fired. Not an error and not audible:
	// 1 to 5 words is 10 to 51 us of the 1.31 ms before that channel finishes.
	NoticeLagMax uint32

	OffMin int32  // window: words the state machine has taken from the transmit FIFO minus words it has pushed into the receive FIFO, smallest, sampled once per block (0x7FFFFFFF before the first sample of the window)
	OffMax int32  // window: and largest: both are Lead while the two directions stay in step, whatever the FIFO levels (0x80000000 before the first sample)
	Lead   int32  // the offset of a port in step (derived from the formats, not measured)
	Words  uint32 // the block length in words
	Seq    uint32 // the sequence number of the last block taken (it counts every block since Start: a jump of more than one is a skip)
}

// Hazards counts every event in which the DMA or the state machines handled audio the CPU had not handed over, or played or captured
// something other than the stream: Skips (a block repeated), BusyHits (a block repeated, the re-arm refused), LateReleases (a half played
// or overwritten while the CPU still held it), TXStall (an underrun) and RXStall (an overrun). The parts can overlap (one late block can
// be a skip and an underrun), so it is a count of events, not of blocks; the check is that it is 0. Drops, Resyncs and SkewOdd are not
// counted in it (Drops repeats its parts; SkewOdd is framing, read it separately).
func (s Stats) Hazards() uint32 {
	return s.Skips + s.BusyHits + s.LateReleases + s.TXStall + s.RXStall
}
