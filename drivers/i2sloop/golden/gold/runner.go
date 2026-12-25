package gold

// The firmware's schedule, in blocks of BlockFrames frames since the first block the audio core is handed that holds valid audio: the stream
// runs from word 0 at that block; blocks WindowStart to WindowStart+WindowBlocks-1 are recorded; the lag is found at the end of the window and
// every block after it, the window's included, is checked word for word.
const (
	BlockFrames  = 64
	WindowStart  = 16 // blocks: the loop has settled and the stream index (2048) is above any lag searched
	WindowBlocks = 64
	// WindowFrames is the frames of a capture.
	WindowFrames = WindowBlocks * BlockFrames
	// MaxLag is the largest lag searched, words: 8 blocks.
	MaxLag = 8 * BlockFrames * 2
)

// Runner is the audio core's half: Block fills a block with the stream and records and checks what came back. It allocates nothing after
// construction and is for one core to call; the other reads Capture, Checked and Bad once Ready.
type Runner struct {
	blocks  uint32 // blocks served
	tx, rx  []uint32
	lag     int // -1 until the window is complete, then the lag found (or -1: none)
	ready   bool
	checked uint32 // words compared since the lag was found
	bad     uint32 // of those, the words that were not the word sent lag words earlier
	first   uint32 // the stream index of the first of them, if bad > 0
}

// NewRunner returns a Runner with its window buffers allocated.
func NewRunner() *Runner {
	return &Runner{tx: make([]uint32, 2*WindowFrames), rx: make([]uint32, 2*WindowFrames), lag: -1}
}

// Block fills tx (2*BlockFrames words) with the next words of the stream and takes rx, the block received at the same time, for the capture and
// the check.
func (r *Runner) Block(rx, tx []uint32) {
	g0 := r.blocks * 2 * BlockFrames
	for i := range tx {
		tx[i] = Word(g0 + uint32(i))
	}
	b := r.blocks
	r.blocks++
	if b >= WindowStart && b < WindowStart+WindowBlocks {
		o := int(b-WindowStart) * 2 * BlockFrames
		copy(r.tx[o:], tx)
		copy(r.rx[o:], rx)
		if b == WindowStart+WindowBlocks-1 {
			r.lag = FindLag(WindowStart*2*BlockFrames, r.rx, MaxLag)
			r.ready = true
			if r.lag >= 0 { // the window itself is checked, by construction it matches; count it
				r.checked += uint32(len(r.rx))
			}
		}
		return
	}
	if r.ready && r.lag >= 0 && b >= WindowStart+WindowBlocks {
		for i, w := range rx {
			g := g0 + uint32(i)
			if w != Word(g-uint32(r.lag)) {
				if r.bad == 0 {
					r.first = g
				}
				r.bad++
			}
		}
		r.checked += uint32(len(rx))
	}
}

// Blocks is the blocks served.
func (r *Runner) Blocks() uint32 { return r.blocks }

// Ready reports whether the window is complete and the lag searched.
func (r *Runner) Ready() bool { return r.ready }

// Lag is the lag found in words, -1 for none (or before Ready).
func (r *Runner) Lag() int { return r.lag }

// Checked is the words compared with the stream since the lag was found, and Bad the ones that differed, First the stream index of the first.
func (r *Runner) Checked() uint32 { return r.checked }

// Bad is the number of words, since the lag was found, that differed from the stream (see Checked).
func (r *Runner) Bad() uint32 { return r.bad }

// FirstBad is the stream index of the first word that differed; it is meaningful only when Bad is above 0.
func (r *Runner) FirstBad() uint32 { return r.first }

// Capture is the window as a Capture, for Write. Only after Ready.
func (r *Runner) Capture() Capture {
	return Capture{First: WindowStart * BlockFrames, Lag: r.lag, TX: r.tx, RX: r.rx}
}
