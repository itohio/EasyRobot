package qnet

import (
	"testing"
	"unsafe"
)

// layerSizeBudget is the largest size of a Layer, in bytes, for which the
// YOLOX-nano camera build still boots on the UnitV. Its graph has 1,204
// layers, which the loader puts in a slice, in a 4.4 MB heap (K210, precise
// collector that never moves objects). Measured on the board, same program
// otherwise and the loader as it was (it grew the slice by appending): a Layer
// of 392 bytes boots (4,427,136 bytes free at the start, 2.27 MB live after
// setup); one of 416 ends in "fatal error: out of memory" during setup. Adding a field to Layer must be paid for by
// removing padding or another field, or this budget raised on a board run.
//
// What failed at 416 was the last growth of the loader's layer slice (TinyGo
// doubles a slice's capacity: 2,048 elements, 851,968 bytes) for want of one
// contiguous free range, not of free bytes: 3.08 MB were free in all and 760,352
// bytes in the largest range. The loader now allocates the slice once, sized by
// the operator count (tfl newConverter): 473,144 bytes at 392, found in a
// 3,744,736-byte range, and the boot's live set is 329,664 bytes lower. Each
// byte added to Layer now costs 1,207 bytes of heap; the free memory at the
// next large request was 792,896 bytes (before a collection), so a few hundred
// bytes of Layer probably fit, an estimate that no board run at a larger size
// has checked. The budget stays at 392 until one does.
const layerSizeBudget = 392

func TestLayerStaysWithinTheBoardsBudget(t *testing.T) {
	if got := unsafe.Sizeof(Layer{}); got > layerSizeBudget {
		t.Errorf("Layer is %d bytes, budget %d: a thousand of them no longer fit the K210's heap while a model loads", got, layerSizeBudget)
	}
}
