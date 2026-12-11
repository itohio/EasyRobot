//go:build rp2040

package dma

import (
	"device/rp"
	"fmt"
	"runtime/interrupt"

	"github.com/itohio/EasyRobot/x/devices"
)

// This file owns the controller's interrupt: the enable word INTE0 and the chip-wide DMA_IRQ_0. A device that wants the interrupt of a
// channel it claimed calls EnableInterrupt with a handler, and DisableInterrupt when it is done; it writes neither INTE0 nor the vector.
//
// INTE0 is changed by read-modify-write, one channel's bit at a time, so the other channels' enables (another device's, or a later one's)
// are not touched. DMA_IRQ_0 is registered with the first handler and disabled when the last one is removed. The interrupt acknowledges
// every channel it finds pending (INTS0 written back) and then calls the handlers, so a handler only does its device's work. The interrupt
// runs on the core that enabled it (the NVIC is per core); EnableInterrupt and DisableInterrupt are for one core, at start-up and stop.

var irq dispatcher

func irqHandler(interrupt.Interrupt) {
	ints := rp.DMA.INTS0.Get()
	rp.DMA.INTS0.Set(ints) // write 1 to clear
	irq.dispatch(ints)
}

// EnableInterrupt makes the completion of channel c (which the caller claimed from Chip) call h from the DMA interrupt. Only c's bit of INTE0
// is set. A channel has one handler: a second enable replaces it.
func EnableInterrupt(c Channel, h Handler) error {
	if !Chip.Claimed(c) {
		return fmt.Errorf("dma: interrupt of channel %d, which is not claimed: %w", c, devices.ErrInvalidState)
	}
	if h == nil {
		return fmt.Errorf("dma: interrupt of channel %d with no handler: %w", c, devices.ErrInvalidValue)
	}
	before := irq.set(c, h)
	rp.DMA.INTE0.Set(withEnabled(rp.DMA.INTE0.Get(), c))
	if before == 0 {
		interrupt.New(rp.IRQ_DMA_IRQ_0, irqHandler).Enable()
	}
	return nil
}

// DisableInterrupt stops channel c's interrupt: when it was the last handler the vector is disabled first (so that a late interrupt finds
// nothing), then c's bit of INTE0 is cleared and the handler removed. Other channels' bits and handlers stay. A channel with no handler is
// not an error.
func DisableInterrupt(c Channel) {
	if !c.Valid() || irq.handlers[c] == nil {
		return
	}
	if irq.count == 1 {
		interrupt.New(rp.IRQ_DMA_IRQ_0, irqHandler).Disable()
	}
	rp.DMA.INTE0.Set(withDisabled(rp.DMA.INTE0.Get(), c))
	irq.set(c, nil)
}
