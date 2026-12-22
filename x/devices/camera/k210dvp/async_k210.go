//go:build k210

package k210dvp

import (
	"device/kendryte"
	"runtime/interrupt"
	"runtime/volatile"
	"time"

	"github.com/itohio/EasyRobot/x/devices/camera"
	"github.com/itohio/EasyRobot/x/devices/camera/sensor"
)

// waitTimeout is how long Wait waits for a started frame to complete: a
// sensor frame takes about 33 ms, so a second means the sensor has stopped.
const waitTimeout = time.Second

// dvpPriority is the PLIC priority of the DVP interrupt (any above the
// threshold, 0; this program has no other interrupt competing).
const dvpPriority = 1

var (
	// armed is 1 from Start until the frame start interrupt has started the
	// conversion. It is written by both the interrupt handler and Start.
	armed    volatile.Register8
	dvpIRQ   interrupt.Interrupt
	irqReady bool
)

var _ camera.Overlapped = (*Camera)(nil)

// Start arms the capture of the next whole frame into buf (the same buffer
// rules as Capture: FrameSize(cfg) bytes, 8-byte aligned, in cached SRAM)
// and returns. The DVP's frame start interrupt then starts the conversion,
// so the frame is written without the CPU: Wait collects it. The frame is
// the first one that starts after Start; a frame in progress is skipped.
// JPEG is not supported (ErrFormat).
func (c *Camera) Start(buf []byte) error {
	if c.pending {
		return camera.ErrBusy
	}
	if c.cfg.Format == sensor.JPEG {
		return camera.ErrFormat
	}
	n, err := c.setBuffer(buf)
	if err != nil {
		return err
	}
	if !irqReady {
		dvpIRQ = interrupt.New(kendryte.IRQ_DVP, dvpISR)
		dvpIRQ.SetPriority(dvpPriority)
		dvpIRQ.Enable()
		irqReady = true
	}
	clearSTS(kendryte.DVP_STS_FRAME_START | kendryte.DVP_STS_FRAME_FINISH)
	armed.Set(1)
	kendryte.DVP.DVP_CFG.SetBits(kendryte.DVP_DVP_CFG_START_INT_ENABLE)
	c.pending, c.pendData, c.pendN = true, uncached(buf[:n]), n
	return nil
}

// Wait returns the frame Start armed, waiting for it if it is not complete.
func (c *Camera) Wait() (camera.Frame, error) {
	if !c.pending {
		return camera.Frame{}, camera.ErrNotStarted
	}
	const finish = kendryte.DVP_STS_FRAME_FINISH
	end := time.Now().Add(waitTimeout)
	for kendryte.DVP.STS.Get()&finish == 0 {
		if time.Now().After(end) {
			c.abandon()
			return camera.Frame{}, camera.ErrTimeout
		}
	}
	clearSTS(finish)
	c.pending = false
	return c.frame(c.pendData, c.pendN), nil
}

// abandon disarms a pending capture.
func (c *Camera) abandon() {
	kendryte.DVP.DVP_CFG.ClearBits(kendryte.DVP_DVP_CFG_START_INT_ENABLE)
	armed.Set(0)
	c.pending = false
}

// clearSTS clears status bits: each one's write-enable is the next bit.
func clearSTS(bits uint32) { kendryte.DVP.STS.Set(bits | bits<<1) }

// dvpISR starts the conversion at the frame start Start armed: the same two
// steps as dvpCaptureOne (conversion on, then both latched flags cleared so
// that a FINISH from before the conversion cannot end it early), done by the
// interrupt so that the CPU can be elsewhere.
func dvpISR(interrupt.Interrupt) {
	const start, finish = kendryte.DVP_STS_FRAME_START, kendryte.DVP_STS_FRAME_FINISH
	if kendryte.DVP.STS.Get()&start == 0 {
		return
	}
	clearSTS(start)
	if armed.Get() == 0 {
		return
	}
	armed.Set(0)
	kendryte.DVP.STS.Set(kendryte.DVP_STS_DVP_EN | kendryte.DVP_STS_DVP_EN_WE)
	clearSTS(start | finish)
	kendryte.DVP.DVP_CFG.ClearBits(kendryte.DVP_DVP_CFG_START_INT_ENABLE)
}
