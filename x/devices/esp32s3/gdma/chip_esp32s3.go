//go:build esp32s3

package gdma

import (
	"device/esp"
	"unsafe"
)

// The positions rx.go names are the chip's: a build with a different register layout stops here.
const (
	_ = uint(esp.DMA_IN_CONF0_CH_IN_RST - inRst)
	_ = uint(inRst - esp.DMA_IN_CONF0_CH_IN_RST)
	_ = uint(esp.DMA_IN_CONF0_CH_INDSCR_BURST_EN - inDscrBurstEn)
	_ = uint(inDscrBurstEn - esp.DMA_IN_CONF0_CH_INDSCR_BURST_EN)
	_ = uint(esp.DMA_IN_CONF0_CH_IN_DATA_BURST_EN - inDataBurstEn)
	_ = uint(inDataBurstEn - esp.DMA_IN_CONF0_CH_IN_DATA_BURST_EN)
	_ = uint(esp.DMA_IN_CONF1_CH_IN_CHECK_OWNER - inCheckOwner)
	_ = uint(inCheckOwner - esp.DMA_IN_CONF1_CH_IN_CHECK_OWNER)
	_ = uint(esp.DMA_IN_CONF1_CH_IN_EXT_MEM_BK_SIZE_Msk - inExtMemBkSize)
	_ = uint(inExtMemBkSize - esp.DMA_IN_CONF1_CH_IN_EXT_MEM_BK_SIZE_Msk)
	_ = uint(esp.DMA_IN_LINK_CH_INLINK_ADDR_Msk - linkAddrMask)
	_ = uint(linkAddrMask - esp.DMA_IN_LINK_CH_INLINK_ADDR_Msk)
	_ = uint(esp.DMA_IN_LINK_CH_INLINK_STOP - linkStop)
	_ = uint(linkStop - esp.DMA_IN_LINK_CH_INLINK_STOP)
	_ = uint(esp.DMA_IN_LINK_CH_INLINK_START - linkStart)
	_ = uint(linkStart - esp.DMA_IN_LINK_CH_INLINK_START)
	_ = uint(esp.SYSTEM_PERIP_CLK_EN1_DMA_CLK_EN - dmaClkEn)
	_ = uint(dmaClkEn - esp.SYSTEM_PERIP_CLK_EN1_DMA_CLK_EN)
	_ = uint(esp.SYSTEM_PERIP_RST_EN1_DMA_RST - dmaRst)
	_ = uint(dmaRst - esp.SYSTEM_PERIP_RST_EN1_DMA_RST)
	_ = uint(esp.DMA_MISC_CONF_CLK_EN - miscClkEn)
	_ = uint(miscClkEn - esp.DMA_MISC_CONF_CLK_EN)
)

var chipCtl = controller{
	clkEn1: (*reg32)(&esp.SYSTEM.PERIP_CLK_EN1),
	rstEn1: (*reg32)(&esp.SYSTEM.PERIP_RST_EN1),
	misc:   (*reg32)(&esp.DMA.MISC_CONF),
}

// RX is the receive half of channel c, which the program has claimed from a: a view of an unclaimed channel is refused (devices.ErrInvalidState), as are an
// invalid channel and TinyGoI2S (devices.ErrInvalidValue: channel 0 is TinyGo's I2S's, whatever is claimed). The view is only for the program that
// holds the claim to hand to the device that uses the channel.
func (a *Allocator) RX(c Channel) (RX, error) {
	if err := a.checkRX(c); err != nil {
		return RX{}, err
	}
	b := (*rxBlock)(unsafe.Add(unsafe.Pointer(&esp.DMA.IN_CONF0_CH0), uintptr(c)*channelStride))
	return newRX(b, &chipCtl), nil
}
