package dma

// The interrupt side of the controller, the part that is arithmetic. The registers it is applied to are in irq_rp2040.go.

// Handler is a channel's interrupt handler: called from the DMA interrupt, with the channel whose completion it is, once per completion the
// controller reported. It runs in interrupt context: it must not block or allocate.
type Handler func(Channel)

// intBit is the INTE0/INTS0/INTR bit of a channel.
func intBit(c Channel) uint32 { return 1 << c }

// withEnabled is the enable word with channel c's bit set and every other bit as it was: the value of a read-modify-write of INTE0.
func withEnabled(inte uint32, c Channel) uint32 { return inte | intBit(c) }

// withDisabled is the enable word with channel c's bit cleared and every other bit as it was.
func withDisabled(inte uint32, c Channel) uint32 { return inte &^ intBit(c) }

// Dispatcher is the table the interrupt dispatches through: one handler per channel, nil for none. The chip's interrupt has one (irq_rp2040.go);
// a host test makes its own to drive a device's handlers the way the interrupt does. The zero value has no handlers.
type Dispatcher struct {
	handlers [Channels]Handler
	count    int // handlers set
}

// Set installs h for c (nil removes it) and reports the number of handlers before.
func (d *Dispatcher) Set(c Channel, h Handler) (before int) {
	before = d.count
	if d.handlers[c] != nil {
		d.count--
	}
	d.handlers[c] = h
	if h != nil {
		d.count++
	}
	return before
}

// Dispatch calls the handler of every channel whose bit is set in ints, lowest channel first. A bit with no handler (a channel whose
// handler was removed while its interrupt was pending) is dropped.
func (d *Dispatcher) Dispatch(ints uint32) {
	for c := Channel(0); c < Channels && ints != 0; c++ {
		if ints&intBit(c) == 0 {
			continue
		}
		ints &^= intBit(c)
		if h := d.handlers[c]; h != nil {
			h(c)
		}
	}
}
