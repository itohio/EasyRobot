package qnet

import (
	"testing"
	"unsafe"
)

// layerSizeBudget is the largest size of a Layer, in bytes, for which the
// YOLOX-nano camera build still boots on the UnitV. Its graph has 1,204
// layers, which the loader appends one by one to a slice, in a 4.4 MB heap
// (K210, precise collector that never moves objects). Measured on the board,
// same program otherwise: a Layer of 392 bytes boots (4,427,136 bytes free at
// the start, 2.27 MB live after setup); one of 416 ends in "fatal error: out
// of memory" during setup. Adding a field to Layer must be paid for by
// removing padding or another field, or this budget raised on a board run.
const layerSizeBudget = 392

func TestLayerStaysWithinTheBoardsBudget(t *testing.T) {
	if got := unsafe.Sizeof(Layer{}); got > layerSizeBudget {
		t.Errorf("Layer is %d bytes, budget %d: a thousand of them no longer fit the K210's heap while a model loads", got, layerSizeBudget)
	}
}
