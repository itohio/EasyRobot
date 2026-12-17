//go:build rp2040

// Command dmacopy is the smallest program that drives a DMA channel itself: it copies a buffer of 256 words from one place in RAM to another
// with the DMA controller, waits until the channel is done, checks the copy word for word, and prints one line a second on the USB serial
// port. It is the example of the article "DMA in TinyGo" (RP2040).
//
// It touches no pin and no other peripheral. It depends on the DMA device (x/devices/dma) and on nothing under it: the channel comes from the
// device's allocator, the control word from its NewConfig, and the registers are its methods, so this file names no register.
//
// The copy:
//
//	claim    dma.Chip.Claim hands out the lowest free channel.
//	set up   Channel.Setup loads read address, write address, count and control word without starting the channel.
//	start    Channel.Trigger writes the control word that starts it.
//	wait     poll the BUSY bit of the control word, for at most spinLimit reads.
//	check    the channel's count must be 0 and the destination must equal the source.
//	release  dma.Chip.Release gives the channel back.
//
// Serial, 115200 baud (any), one line a second:
//
//	dmacopy: 256 words ok, count=0, busy=false
//
// or, when the copy is wrong, FAIL with the first word that differs, or with the count the channel left, or with busy=true:
//
//	dmacopy: FAIL first differing word 17 (-1: none), count=0, busy=false
//
// The buffers are package variables: the garbage collector cannot see the addresses the DMA holds, and a package variable never moves and is
// never freed. A buffer that the function allocated could be collected, or live on the stack of a function that returns, while the channel
// still moves data to or from it.
//
// Build: tinygo build -target=waveshare-rp2040-zero -o dmacopy.uf2 ./drivers/dmacopy
package main

import (
	"machine"
	"strconv"
	"time"
	"unsafe"

	"github.com/itohio/EasyRobot/x/devices/dma"
)

// treqPermanent is the data request that is always asserted: a channel paced by it is not paced, it moves a word every clock the bus allows
// (RP2040 datasheet 2.5.3, TREQ_SEL 0x3f).
const treqPermanent = 63

// spinLimit bounds the wait for the channel. The copy is 256 words at one word a clock, about 1.3 us at 196.8 MHz; the limit is far above
// that and below a second, so a channel that never finishes is reported and does not hang the program.
const spinLimit = 1 << 20

// src and dst are package variables (see the package comment). dst is cleared before each copy so that a copy that did nothing cannot pass.
var src, dst [Words]uint32

// copyOnce copies src to dst with one DMA channel and returns what the check found: the first differing word (-1 when none), the channel's
// remaining count, and whether the channel was still busy when the wait ended.
func copyOnce() (word int, count uint32, busy bool, err error) {
	c, err := dma.Chip.Claim()
	if err != nil {
		return 0, 0, false, err
	}
	defer dma.Chip.Release(c)

	dst = [Words]uint32{}
	// The channel chains to itself: its own index means no chaining.
	cfg := dma.NewConfig(treqPermanent, c, true, true)
	c.Setup(uint32(uintptr(unsafe.Pointer(&src[0]))), uint32(uintptr(unsafe.Pointer(&dst[0]))), Words, cfg)
	c.Trigger(cfg)
	for i := 0; i < spinLimit && dma.Busy(c.Control()); i++ {
	}
	return firstMismatch(&src, &dst), c.Count(), dma.Busy(c.Control()), nil
}

func say(s string) { machine.Serial.Write([]byte(s + "\n")) }

func main() {
	time.Sleep(2 * time.Second) // let the USB serial port enumerate
	dma.Unreset()
	fill(&src)
	for {
		word, count, busy, err := copyOnce()
		switch {
		case err != nil:
			say("dmacopy: FAIL " + err.Error())
		case word >= 0 || count != 0 || busy:
			say("dmacopy: FAIL first differing word " + strconv.Itoa(word) + " (-1: none), count=" + strconv.Itoa(int(count)) + ", busy=" + strconv.FormatBool(busy))
		default:
			say("dmacopy: " + strconv.Itoa(Words) + " words ok, count=0, busy=false")
		}
		time.Sleep(time.Second)
	}
}
