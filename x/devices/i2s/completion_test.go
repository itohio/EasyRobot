package i2s

import (
	"slices"
	"testing"

	"github.com/itohio/EasyRobot/x/devices/dma"
)

// registerPort puts the port's completion handler on the receive channels the way Start does in interrupt mode, on a dispatcher of the test's
// own, and returns the bits the handler passed on to the re-arm, in order.
func registerPort(d *dma.Dispatcher) *[]uint32 {
	var served []uint32
	h := completionHandler(func(bits uint32) { served = append(served, bits) })
	for b := dma.Channel(0); b < 2; b++ {
		d.Set(dma.Channel(i2sRXChan)+b, h)
	}
	return &served
}

// Through the DMA device's dispatch, the port's handler sees each completed receive block's channel bit, in channel order, once; the
// transmit channels' completions (and anyone else's) never reach it.
func TestInterruptModeHandlerSeesTheReceiveCompletionsInOrder(t *testing.T) {
	var d dma.Dispatcher
	served := registerPort(&d)
	d.Dispatch(1<<3 | 1<<2) // both halves finished before the interrupt ran: lower channel first
	d.Dispatch(1 << 3)
	d.Dispatch(1 << 2)
	d.Dispatch(1<<0 | 1<<1 | 1<<9 | 1<<11) // the transmit channels and others: nothing registered, nothing served
	d.Dispatch(0)
	want := []uint32{1 << 2, 1 << 3, 1 << 3, 1 << 2}
	if !slices.Equal(*served, want) {
		t.Errorf("re-arm bits %v, want %v", *served, want)
	}
}

// The bit the handler hands to service is the one the polled path would derive from the raw status for that channel: one receive channel's
// bit of INTR, the two receive channels of the port and no others.
func TestCompletionHandlerPassesOnlyTheReceiveChannelsBit(t *testing.T) {
	var got []uint32
	h := completionHandler(func(bits uint32) { got = append(got, bits) })
	for c := dma.Channel(0); c < dma.Channels; c++ {
		h(c)
	}
	h(dma.None)
	if want := []uint32{1 << i2sRXChan, 1 << (i2sRXChan + 1)}; !slices.Equal(got, want) {
		t.Errorf("channels 0..11 and None gave bits %v, want %v", got, want)
	}
	if i2sRXMask != 0b1100 || i2sDMAMask != 0b1111 {
		t.Errorf("masks %#b %#b", i2sRXMask, i2sDMAMask)
	}
}
