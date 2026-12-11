//go:build rp2040

package main

import (
	"device/arm"
	"device/rp"
	"unsafe"
)

// startCore1 runs fn on the RP2040's second core with the bootrom's FIFO handshake (RP2040 datasheet 2.8.2); TinyGo's own
// scheduler cannot pin a goroutine to a core, and the audio loop must have one to itself. fn must not allocate, block, sleep,
// print or touch the heap: only core 0 runs the runtime, and its garbage collector does not scan core 1's stack. Call it from
// core 0, once, after everything fn uses is set up.
func startCore1(fn func()) {
	core1Run = fn
	top := uint32(uintptr(unsafe.Pointer(&core1Stack[0]))) + core1StackWords*4
	seq := [...]uint32{0, 0, 1,
		uint32(uintptr(unsafe.Pointer(&isrVector))),
		top,
		uint32(exportedFuncPtr(core1Entry)),
	}
	for i := 0; i < len(seq); {
		cmd := seq[i]
		if cmd == 0 { // the bootrom wants an empty FIFO and an event first
			for rp.SIO.FIFO_ST.HasBits(rp.SIO_FIFO_ST_VLD) {
				rp.SIO.FIFO_RD.Get()
			}
			arm.Asm("sev")
		}
		for !rp.SIO.FIFO_ST.HasBits(rp.SIO_FIFO_ST_RDY) {
		}
		rp.SIO.FIFO_WR.Set(cmd)
		arm.Asm("sev")
		for !rp.SIO.FIFO_ST.HasBits(rp.SIO_FIFO_ST_VLD) {
			arm.Asm("wfe")
		}
		if rp.SIO.FIFO_RD.Get() != cmd {
			i = 0 // the bootrom did not echo: start the sequence again
			continue
		}
		i++
	}
}

const core1StackWords = 1024 // 4 KB: the loop is a call to Next, a table fill and two copies

var (
	core1Stack [core1StackWords]uint32
	core1Run   func()
)

//go:extern __isr_vector
var isrVector [0]uint32

//go:linkname exportedFuncPtr runtime.exportedFuncPtr
func exportedFuncPtr(fn func()) uintptr

//export i2sloop_core1_main
func core1Entry() {
	rp.SIO.FIFO_ST.Set(rp.SIO_FIFO_ST_ROE | rp.SIO_FIFO_ST_WOF) // the sticky flags the handshake left, as the runtime clears them
	core1Run()
	for {
		arm.Asm("wfe")
	}
}
