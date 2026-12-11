//go:build rp2040

package i2s

import (
	"device/rp"
	"fmt"

	"github.com/itohio/EasyRobot/x/devices"
)

// SetSystemClock re-programs the system PLL (12 MHz crystal, reference divider 1) and switches the system clock to it. It is how a program
// gets a system clock from which an integer divider makes its sample rate: at TinyGo's 200 MHz no integer divider makes 48 kHz, PLLFor finds
// a clock that does. Call it first in main, before anything else runs on the second core and before Configure; Configure then plans against
// the new clock (SysHz).
//
// While the PLL locks, the system clock is the 12 MHz crystal for a few tens of microseconds. The USB clock has its own PLL and stays. Other
// peripherals that derive a rate from machine.CPUFrequency (I2C, UART) keep the value TinyGo computed for 200 MHz and are off by the same
// ratio as the new clock: 1.6 % at 196.8 MHz.
func SetSystemClock(pll PLL) error {
	if pll.FB < 16 || pll.FB > 320 || pll.Post1 < 1 || pll.Post1 > 7 || pll.Post2 < 1 || pll.Post2 > pll.Post1 {
		return fmt.Errorf("i2s: PLL %+v is outside the chip's divider ranges: %w", pll, devices.ErrInvalidValue)
	}
	if v := pll.VCOHz(); v < pllVCOMin || v > pllVCOMax || pll.SysHz() > MaxSysHz {
		return fmt.Errorf("i2s: PLL %+v gives VCO %d Hz, system %d Hz: %w", pll, pll.VCOHz(), pll.SysHz(), devices.ErrInvalidValue)
	}
	// Leave the PLL: clk_sys runs from clk_ref (the crystal) while it is re-programmed.
	rp.CLOCKS.CLK_SYS_CTRL.ClearBits(rp.CLOCKS_CLK_SYS_CTRL_SRC_Msk)
	for !rp.CLOCKS.CLK_SYS_SELECTED.HasBits(1 << rp.CLOCKS_CLK_SYS_CTRL_SRC_CLK_REF) {
	}

	rp.RESETS.RESET.SetBits(rp.RESETS_RESET_PLL_SYS)
	rp.RESETS.RESET.ClearBits(rp.RESETS_RESET_PLL_SYS)
	for !rp.RESETS.RESET_DONE.HasBits(rp.RESETS_RESET_PLL_SYS) {
	}
	rp.PLL_SYS.CS.Set(1) // reference divider 1
	rp.PLL_SYS.FBDIV_INT.Set(pll.FB)
	rp.PLL_SYS.PWR.ClearBits(rp.PLL_SYS_PWR_PD | rp.PLL_SYS_PWR_VCOPD) // power the PLL and its VCO
	for !rp.PLL_SYS.CS.HasBits(rp.PLL_SYS_CS_LOCK) {
	}
	rp.PLL_SYS.PRIM.Set(pll.Post1<<rp.PLL_SYS_PRIM_POSTDIV1_Pos | pll.Post2<<rp.PLL_SYS_PRIM_POSTDIV2_Pos)
	rp.PLL_SYS.PWR.ClearBits(rp.PLL_SYS_PWR_POSTDIVPD)

	// Back to the PLL through the auxiliary mux (PLL_SYS is its source 0).
	rp.CLOCKS.CLK_SYS_CTRL.ReplaceBits(rp.CLOCKS_CLK_SYS_CTRL_AUXSRC_CLKSRC_PLL_SYS<<rp.CLOCKS_CLK_SYS_CTRL_AUXSRC_Pos, rp.CLOCKS_CLK_SYS_CTRL_AUXSRC_Msk, 0)
	rp.CLOCKS.CLK_SYS_CTRL.SetBits(rp.CLOCKS_CLK_SYS_CTRL_SRC_CLKSRC_CLK_SYS_AUX << rp.CLOCKS_CLK_SYS_CTRL_SRC_Pos)
	for !rp.CLOCKS.CLK_SYS_SELECTED.HasBits(1 << rp.CLOCKS_CLK_SYS_CTRL_SRC_CLKSRC_CLK_SYS_AUX) {
	}
	sysClockHz = pll.SysHz()
	return nil
}
