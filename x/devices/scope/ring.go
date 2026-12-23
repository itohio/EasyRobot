// Package scope is what an audio program shows of its signal. The audio core keeps a decimated copy of what it sends in a Ring (Feed);
// the display core reads it without a lock (Copy), finds where to start the trace so that it stands still (Trigger), picks a gain that
// fits it (Gain); the caller draws it with tinygui's draw.Plot. Only Ring.Feed runs on the audio core and is RAM-resident; the rest is display-core code.
package scope

import _ "unsafe" // TinyGo honours //go:section only in a package that imports unsafe

const (
	// Decimate is the frames between ring samples: at 48 kHz, 12 kHz.
	Decimate = 4
	// Size is the ring's length, a power of two, samples of 16 bits.
	Size = 1024
	// Snapshot is the samples the reader copies: the newest ones. The older Size-Snapshot samples cannot be overwritten while the copy is
	// taken, if the writer is less than that many samples (21 ms at 12 kHz) ahead of the reader's start.
	Snapshot = 768
)

// Ring is a static buffer, sized at compile time and never allocated: a zero Ring is empty and ready. One core calls Feed, the other
// calls Copy; neither blocks the other and there is no lock: the writer stores the samples first and the count after, so a reader that
// loads the count sees only complete samples.
type Ring struct {
	ring [Size]int16
	n    counter // the samples written, ever
}

// Feed takes a block of sent words (left and right interleaved, a sample in the top 16 bits of the word's 24-bit value) and keeps every
// Decimate-th left sample, 16 bits. The block's frame count must be a multiple of Decimate, so the phase is the same every block. It runs
// on the audio core, so it is RAM-resident and calls nothing in flash: the nil test is explicit so that the compiler emits no nil-check
// panic call, the loop counter is unsigned so that its test is the bounds test, and the ring is indexed modulo its power-of-two size.
//
//go:section .ramfuncs
//go:noinline
func (r *Ring) Feed(tx []uint32) {
	if r == nil {
		return
	}
	n := r.n.Load()
	for i := uint(0); i < uint(len(tx)); i += 2 * Decimate {
		r.ring[n%Size] = int16(int32(tx[i]) >> 16)
		n++
	}
	r.n.Store(n) // after the samples: a reader sees only complete ones
}

// Copy copies the newest Snapshot samples, oldest first, into dst, right-aligned (the newest is dst[Snapshot-1]), and returns how many
// samples the ring holds (fewer than Snapshot right after the start; dst is left alone before them).
func (r *Ring) Copy(dst *[Snapshot]int16) int {
	n := r.n.Load()
	have := min(int(n), Snapshot)
	for i := 0; i < have; i++ {
		dst[Snapshot-have+i] = r.ring[(n-uint32(have)+uint32(i))%Size]
	}
	return have
}
