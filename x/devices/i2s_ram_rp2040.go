//go:build rp2040

package devices

import (
	"runtime/volatile"
	"unsafe"
)

// While core 0 erases or programs the flash, no core may fetch from it (the RP2040 turns XIP off). Stopping the I2S for that would restart
// the clocks the converters lock to (the PCM5102A's PLL, the PCM1802's synchronisation) and can leave them locked wrong, so the port keeps
// streaming: the audio core calls I2SServeInRAM, which runs from RAM and keeps the DMA ping-pong going with silence until it is released.

const (
	dmaBase     = 0x50000000
	dmaIntrAddr = dmaBase + 0x400 // DMA INTR: the raw completion bits
)

// I2SParkWord is the hand-shake between the cores: 0 running, 1 core 0 asks the audio core to park, 2 the audio core is in RAM (stored by
// I2SServeInRAM itself, the acknowledgement core 0 waits for). Core 0 writes 0 to release it. Access it with volatile loads and stores.
var I2SParkWord uint32

// I2SServeInRAM parks the audio core in RAM and keeps the port streaming. It stores 2 in I2SParkWord (the acknowledgement core 0 waits for:
// from then on this core fetches nothing from flash) and returns when I2SParkWord is no longer 2. While it runs, each finished receive block is
// dropped as a whole and its transmit twin is cleared (silence), the DMA channels are re-armed exactly as Next does, and the block
// counters advance and count as consumed, so Next resumes without a resync. It calls nothing: every instruction, constant and
// buffer it touches is in RAM (scripts/check-ramfuncs.sh checks the map).
//
//go:section .ramfuncs
//go:noinline
func I2SServeInRAM() {
	st := &i2sState
	words := volatile.LoadUint32(&st.words)
	volatile.StoreUint32(&I2SParkWord, 2)
	for volatile.LoadUint32(&I2SParkWord) == 2 {
		ints := volatile.LoadUint32((*uint32)(unsafe.Pointer(uintptr(dmaIntrAddr)))) & (1<<i2sRXChan | 1<<(i2sRXChan+1))
		if ints == 0 {
			continue
		}
		volatile.StoreUint32((*uint32)(unsafe.Pointer(uintptr(dmaIntrAddr))), ints) // write 1 to clear
		for b := uint32(0); b < 2; b++ {
			if ints&(1<<(i2sRXChan+b)) == 0 {
				continue
			}
			rx := uintptr(dmaBase) + uintptr(i2sRXChan+b)*0x40
			tx := uintptr(dmaBase) + uintptr(i2sTXChan+b)*0x40
			volatile.StoreUint32((*uint32)(unsafe.Pointer(rx+0x04)), uint32(uintptr(unsafe.Pointer(&st.rx[b][0])))) // write address
			volatile.StoreUint32((*uint32)(unsafe.Pointer(rx+0x08)), words)                                         // transfer count
			volatile.StoreUint32((*uint32)(unsafe.Pointer(tx+0x00)), uint32(uintptr(unsafe.Pointer(&st.tx[b][0])))) // read address
			volatile.StoreUint32((*uint32)(unsafe.Pointer(tx+0x08)), words)
			twin := &st.tx[b]
			for i := 0; i < len(twin); i++ { // the whole buffer, silence; volatile stores (no memset call) on a fixed length (no bounds check: its failure path is a call into flash)
				volatile.StoreUint32(&twin[i], 0)
			}
			n := volatile.LoadUint32(&st.done) + 1
			volatile.StoreUint32(&st.done, n)
			volatile.StoreUint32(&st.taken, n)
		}
	}
}

// Resume tells the port the audio core is back from I2SServeInRAM: the left-justified realignment restarts, since the words it carried
// belong to a block that is no longer the one before the next.
func (p *RP2040I2S) Resume() { p.rxCarry = [2]uint32{} }
