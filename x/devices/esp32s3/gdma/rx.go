package gdma

import (
	"unsafe"

	"github.com/itohio/EasyRobot/x/devices"
)

// rxBlock is one channel's RX register block (IN_CONF0_CHn at DMA + n*0xC0; offsets as in TinyGo's device/esp DMA_Type for channel 0).
type rxBlock struct {
	conf0, conf1, intRaw, intSt, intEna, intClr reg32 // 0x00-0x14
	fifoStatus, pop, link, state, sucEOFDesc    reg32 // 0x18-0x28
	errEOFDesc, dscr, dscrBF0, dscrBF1, wight   reg32 // 0x2C-0x3C
	_, pri, periSel                             reg32 // 0x40-0x48
}

// controller is the chip-wide part of the GDMA: its clock gate and reset in SYSTEM, and MISC_CONF.
type controller struct {
	clkEn1, rstEn1, misc *reg32
}

const (
	// intAll is every bit of a channel's interrupt registers; writing it to INT_CLR clears them all.
	intAll = 0xFFFFFFFF

	inRst          = 1 << 0 // IN_CONF0.IN_RST: resets the channel
	inDscrBurstEn  = 1 << 2 // IN_CONF0.INDSCR_BURST_EN
	inDataBurstEn  = 1 << 3 // IN_CONF0.IN_DATA_BURST_EN
	bursts         = inDscrBurstEn | inDataBurstEn
	inCheckOwner   = 1 << 12 // IN_CONF1.IN_CHECK_OWNER
	inExtMemBkSize = 3 << 13 // IN_CONF1.IN_EXT_MEM_BK_SIZE, bits 14:13
	linkAddrMask   = 0xFFFFF // IN_LINK.INLINK_ADDR: the descriptor address, low 20 bits
	linkStop       = 1 << 21 // IN_LINK.INLINK_STOP
	linkStart      = 1 << 22 // IN_LINK.INLINK_START
	// periSelNone is PERI_SEL's reset value, 0x3F: no peripheral. It is not 0, which selects SPI2 (ESP-IDF components/soc/esp32s3/register/soc/gdma_reg.h,
	// GDMA_IN_PERI_SEL_CH0 default 6'h3f: "0: SPI2. 1: SPI3. 2: UHCI0. 3: I2S0. 4: I2S1. 5: LCD_CAM ..."; hal/gdma_channel.h SOC_GDMA_TRIG_PERIPH_SPI2 (0)).
	periSelNone   = 0x3F
	dmaClkEn      = 1 << 6 // SYSTEM.PERIP_CLK_EN1.DMA_CLK_EN
	dmaRst        = 1 << 6 // SYSTEM.PERIP_RST_EN1.DMA_RST
	miscClkEn     = 1 << 4 // DMA.MISC_CONF.CLK_EN
	channelStride = 0xC0   // distance between one channel's register block and the next
)

// RX is one channel's receive half, a view of its registers. Its methods are concrete and do not allocate. Make one with Allocator.RX (esp32s3 only).
type RX struct {
	b   *rxBlock
	ctl *controller
}

func newRX(b *rxBlock, ctl *controller) RX { return RX{b, ctl} }

// Attach prepares the channel for peripheral p, once, before the first Start: it turns the controller's clock on and releases its reset
// (the reset is only ever released here, never asserted: that would stop a channel another driver is running), resets the channel, masks its
// interrupts (this package owns the enable bits and wires none yet: callers poll Status), clears the descriptor-owner check and selects p.
func (r RX) Attach(p Peripheral) {
	r.ctl.clkEn1.SetBits(dmaClkEn)
	r.ctl.rstEn1.ClearBits(dmaRst)
	r.ctl.misc.SetBits(miscClkEn)

	b := r.b
	b.intClr.Set(intAll)
	b.intEna.Set(0)
	b.conf0.Set(0)
	b.conf0.SetBits(inRst)
	b.conf0.ClearBits(inRst)
	b.conf0.SetBits(bursts)
	b.conf1.ClearBits(inCheckOwner)
	b.periSel.Set(uint32(p))
}

// Start arms the channel for one transfer into the descriptors d (BuildChain made them): it resets the channel, sets the bursts for m, clears
// the status, then points the link at d[0] and starts it. It fails (devices.ErrInvalidValue) for an empty d.
func (r RX) Start(d []Desc, m Mem) error {
	if len(d) == 0 {
		return devices.ErrInvalidValue
	}
	b := r.b
	b.conf0.SetBits(inRst)
	b.conf0.ClearBits(inRst)
	if m == MemExternal {
		b.conf0.ClearBits(bursts)
		b.conf1.ClearBits(inExtMemBkSize)
	} else {
		b.conf0.SetBits(bursts)
	}
	b.intClr.Set(intAll)
	b.link.Set(uint32(uintptr(unsafe.Pointer(&d[0])))&linkAddrMask | linkStart)
	return nil
}

// Status is the channel's raw interrupt status.
func (r RX) Status() Status { return Status(r.b.intRaw.Get()) }

// EOFDesc is the address of the descriptor that ended the transfer (IN_SUC_EOF_DES_ADDR); meaningful when Status().EOF().
func (r RX) EOFDesc() uint32 { return r.b.sucEOFDesc.Get() }

// Stop stops the channel's descriptor link.
func (r RX) Stop() { r.b.link.SetBits(linkStop) }

// Detach stops the link and deselects the peripheral (PERI_SEL back to its reset value), for a channel that is free again.
func (r RX) Detach() {
	r.b.link.SetBits(linkStop)
	r.b.periSel.Set(periSelNone)
}
