package scope

import "testing"

// block returns a block of frames whose left words carry v, v+1, ... in the top 16 bits (one value per frame, so the ring keeps every
// Decimate-th) and whose right words are noise the ring must ignore.
func block(first, frames int) []uint32 {
	tx := make([]uint32, 2*frames)
	for f := 0; f < frames; f++ {
		tx[2*f] = uint32(int32(int16(first+f))) << 16
		tx[2*f+1] = 0xDEADBEEF
	}
	return tx
}

// after writes that wrap the ring about five times (20032 frames, 5008 samples), the reader gets the last Snapshot samples, in order: the
// values are the frame numbers, so every Decimate-th is kept and the snapshot rises by Decimate a sample, ending at the newest frame kept.
func TestRampComesBackInOrderAcrossTheWrap(t *testing.T) {
	var r Ring
	const frames = 64
	const total = 313 * frames // 20032 frames, 5008 samples
	for first := 0; first < total; first += frames {
		r.Feed(block(first, frames))
	}
	var got [Snapshot]int16
	r.Copy(&got)
	for i := 1; i < Snapshot; i++ {
		if got[i]-got[i-1] != Decimate {
			t.Fatalf("snapshot[%d]=%d after snapshot[%d]=%d: not %d apart, so not the last %d samples in order", i, got[i], i-1, got[i-1], Decimate, Snapshot)
		}
	}
	if want := int16(total - Decimate); got[Snapshot-1] != want {
		t.Fatalf("newest sample %d, want %d", got[Snapshot-1], want)
	}
}

// before the ring holds Snapshot samples, Copy says how many it has and puts them at the end; the right channel is never kept.
func TestCopyBeforeFullAndLeftChannelOnly(t *testing.T) {
	var r Ring
	var empty [Snapshot]int16
	if have := r.Copy(&empty); have != 0 {
		t.Fatalf("empty ring has %d", have)
	}
	r.Feed(block(100, 8*Decimate))
	var got [Snapshot]int16
	if have := r.Copy(&got); have != 8 {
		t.Fatalf("have %d, want 8", have)
	}
	for i := 0; i < 8; i++ {
		if want := int16(100 + i*Decimate); got[Snapshot-8+i] != want {
			t.Fatalf("sample %d: %d, want %d", i, got[Snapshot-8+i], want)
		}
	}
	for i := 0; i < Snapshot-8; i++ {
		if got[i] != 0 {
			t.Fatalf("dst[%d] = %d: Copy wrote before the samples it has", i, got[i])
		}
	}
}

// a nil ring is ignored on the audio core: no panic call.
func TestNilRingFeedReturns(t *testing.T) {
	var r *Ring
	r.Feed(block(0, 64))
}
