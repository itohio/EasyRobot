package i2s

import (
	"errors"
	"slices"
	"testing"
)

// fillHalves puts a distinct non-zero pattern in every word of both transmit halves and both receive halves, the words a DMA would be
// reading or writing.
func fillHalves(rx, tx *[2][MaxBlockFrames * 2]uint32) {
	for h := range rx {
		for i := range rx[h] {
			rx[h][i] = 0xC0000000 | uint32(h)<<16 | uint32(i)
			tx[h][i] = 0xA0000000 | uint32(h)<<16 | uint32(i)
		}
	}
}

// A block the core was too late for repeats: its transmit half keeps the words it held, so the DMA plays them again. The hand-out never
// writes a buffer (not the half it gives out, not the halves of the blocks it skips, not a half that is in flight), whether the core is one
// block late, several, or a re-arm was refused. A take that zeroed or faded the dropped halves (the first version of this port zeroed the
// half being played) changes a word here and fails.
func TestAMissedBlockRepeatsAndHandOutNeverWritesABuffer(t *testing.T) {
	const words = 16
	for _, c := range []struct {
		name     string
		done     uint32 // blocks the DMA has finished when the core takes
		busy     bool   // one of the re-arms was refused
		wantSeq  uint32
		wantSkip uint32
	}{
		{"on time", 1, false, 0, 0},
		{"one block late", 2, false, 1, 1}, // two finished, none taken: block 0 is skipped, block 1 is the newest
		{"three blocks late", 4, false, 3, 3},
		{"a refused re-arm", 3, true, 2, 0}, // not a skip: the block in flight is given up (a drop), the newest is taken
	} {
		var rx, tx [2][MaxBlockFrames * 2]uint32
		fillHalves(&rx, &tx)
		rx0, tx0 := rx, tx
		var k book
		k.restart(words)
		for n := uint32(0); n < c.done; n++ {
			k.complete(c.busy && n == c.done-2) // the re-arm of the block before the last was refused
		}
		blk, err := handOut(&k, &rx, &tx, c.done)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		if blk.Seq != c.wantSeq || len(blk.RX) != words || len(blk.TX) != words {
			t.Errorf("%s: block %d of %d/%d words, want block %d of %d words", c.name, blk.Seq, len(blk.RX), len(blk.TX), c.wantSeq, words)
		}
		if h := blk.Seq & 1; &blk.RX[0] != &rx[h][0] || &blk.TX[0] != &tx[h][0] {
			t.Errorf("%s: the block is not the halves of block %d", c.name, blk.Seq)
		}
		if k.skips != c.wantSkip {
			t.Errorf("%s: %d blocks skipped, want %d", c.name, k.skips, c.wantSkip)
		}
		if c.busy && (k.drops == 0 || k.busyHits == 0) {
			t.Errorf("%s: the refused re-arm is not counted (drops %d, busy %d)", c.name, k.drops, k.busyHits)
		}
		for h := range rx {
			if !slices.Equal(rx[h][:], rx0[h][:]) || !slices.Equal(tx[h][:], tx0[h][:]) {
				t.Errorf("%s: the hand-out wrote half %d: a half the DMA may be reading was changed", c.name, h)
			}
		}
		// what the DMA plays for a block nobody refilled is what the half held: not silence
		for h := range tx {
			if tx[h][0] == 0 || tx[h][words-1] == 0 {
				t.Errorf("%s: transmit half %d was zeroed", c.name, h)
			}
		}
	}
}

// A block taken twice without a release is refused and changes nothing, including no buffer.
func TestHandOutOfAHeldBlockChangesNothing(t *testing.T) {
	var rx, tx [2][MaxBlockFrames * 2]uint32
	fillHalves(&rx, &tx)
	rx0, tx0 := rx, tx
	var k book
	k.restart(8)
	k.complete(false)
	k.complete(false)
	if _, err := handOut(&k, &rx, &tx, 2); err != nil {
		t.Fatal(err)
	}
	before := k
	if _, err := handOut(&k, &rx, &tx, 2); !errors.Is(err, ErrBlockHeld) {
		t.Fatalf("second take: %v, want ErrBlockHeld", err)
	}
	if k != before || rx != rx0 || tx != tx0 {
		t.Error("a refused take changed the book or a buffer")
	}
}
