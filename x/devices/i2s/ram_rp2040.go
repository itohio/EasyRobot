//go:build rp2040

package i2s

import (
	"runtime/volatile"
	"unsafe"
)

// While core 0 erases or programs the flash, no core may fetch from it (the RP2040 turns XIP off). Stopping the I2S for that would restart
// the clocks the converters lock to (a DAC's PLL, an ADC's synchronisation) and can leave them locked wrong, so the port keeps streaming: the
// audio core calls ServeInRAM, which runs from RAM and keeps the DMA ping-pong going with the received audio passed through until core 0
// releases it. Everything it touches is in RAM: its own code and the RAM functions it calls, and the buffers and registers.

const (
	dmaBase     = 0x50000000
	dmaIntrAddr = dmaBase + 0x400 // DMA INTR: the raw completion bits
)

// Park hand-shake between the cores: 0 running, 1 core 0 asks the audio core to park, 2 the audio core is in RAM (stored by ServeInRAM
// itself: from then on it fetches nothing from flash).

// RequestPark asks the audio core to park in RAM (core 0). It then waits for Parked.
func (p *RP2040) RequestPark() { volatile.StoreUint32(&p.park, 1) }

// ParkRequested is what the audio core polls between blocks: true when core 0 wants it in RAM.
func (p *RP2040) ParkRequested() bool { return volatile.LoadUint32(&p.park) == 1 }

// Parked reports that the audio core is in RAM and fetches nothing from flash (core 0).
func (p *RP2040) Parked() bool { return volatile.LoadUint32(&p.park) == 2 }

// Unpark releases the audio core: ServeInRAM returns and Take resumes without a resync or a break in the stream (core 0; also withdraws a
// request that was never served).
func (p *RP2040) Unpark() { volatile.StoreUint32(&p.park, 0) }

// rearm re-arms the receive channel of block half b and the transmit channel of the same half for their next turn, unless one of them is
// still running: writing a running channel restarts its block at an arbitrary word (an odd one swaps the channels), so a running channel is
// a fault, left alone, and rearm reports it (busy). The one place the DMA is re-armed: the interrupt, the polled service and the RAM loop all
// call it, so it is in RAM and calls only i2sBusy, also in RAM.
//
//go:section .ramfuncs
//go:noinline
func rearm(p *RP2040, b, words uint32) (ok bool) {
	b &= 1 // the index is provably in range: no bounds-check panic call, which would be a call into flash
	rx := uintptr(dmaBase) + uintptr(i2sRXChan+b)*0x40
	tx := uintptr(dmaBase) + uintptr(i2sTXChan+b)*0x40
	if i2sBusy(volatile.LoadUint32((*uint32)(unsafe.Pointer(rx+0x10)))) || i2sBusy(volatile.LoadUint32((*uint32)(unsafe.Pointer(tx+0x10)))) {
		return false
	}
	volatile.StoreUint32((*uint32)(unsafe.Pointer(rx+0x04)), uint32(uintptr(unsafe.Pointer(&p.rx[b][0])))) // write address
	volatile.StoreUint32((*uint32)(unsafe.Pointer(rx+0x08)), words)                                        // transfer count
	volatile.StoreUint32((*uint32)(unsafe.Pointer(tx+0x00)), uint32(uintptr(unsafe.Pointer(&p.tx[b][0])))) // read address
	volatile.StoreUint32((*uint32)(unsafe.Pointer(tx+0x08)), words)
	return true
}

// ServeInRAM parks the audio core in RAM and keeps the port streaming. It stores 2 in the park word (the acknowledgement core 0 waits for)
// and returns when core 0 calls Unpark. While it runs, each finished receive block is passed through dry (i2sPassBlock: copied frame for
// frame into its transmit half, at gain gainQ14: Q14, PassUnity (1<<14) being unity and 1<<15 +6 dB, saturating at the 24-bit limits), the DMA channels are re-armed exactly as the interrupt does, and
// the block counters advance and count as consumed, so Take resumes without a resync. The caller holds no block: with one out ServeInRAM
// returns false at once and parks nothing.
//
// Every instruction, constant and buffer it touches is in RAM: it calls only rearm and i2sPassBlock, also in RAM.
//
//go:section .ramfuncs
//go:noinline
func (p *RP2040) ServeInRAM(gainQ14 int32) (parked bool) {
	if p == nil || p.held { // the nil test is explicit, so the compiler adds no nil-check panic call (a call into flash)
		return false
	}
	words := volatile.LoadUint32(&p.words)
	volatile.StoreUint32(&p.park, 2)
	for volatile.LoadUint32(&p.park) == 2 {
		ints := volatile.LoadUint32((*uint32)(unsafe.Pointer(uintptr(dmaIntrAddr)))) & (1<<i2sRXChan | 1<<(i2sRXChan+1))
		if ints == 0 {
			continue
		}
		volatile.StoreUint32((*uint32)(unsafe.Pointer(uintptr(dmaIntrAddr))), ints) // write 1 to clear
		for b := uint32(0); b < 2; b++ {
			if ints&(1<<(i2sRXChan+b)) == 0 {
				continue
			}
			if !rearm(p, b, words) { // a running channel is a fault, counted; Take drops what is in flight
				volatile.StoreUint32(&p.busyHits, volatile.LoadUint32(&p.busyHits)+1)
			}
			i2sPassBlock(&p.rx[b], &p.tx[b], words, gainQ14)
			n := volatile.LoadUint32(&p.done) + 1
			volatile.StoreUint32(&p.done, n)
			volatile.StoreUint32(&p.taken, n)
		}
	}
	return true
}
