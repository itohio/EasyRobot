//go:build rp2040

package i2s

import (
	"device/rp"
)

// SetSystemClock makes the system clock what the plan says, once, from the program (the clock setup), before the port is opened: the
// port itself never changes it, Configure only checks it (Clock.CheckSystemClock). A plan with a PLL (RowC to RowE) re-programs the system
// PLL (12 MHz crystal, reference divider 1) and switches the system clock to it; one without (RowB) keeps TinyGo's clock, and the call
// only checks that it is the plan's. Call it before the second core runs anything and before configuring I2C, SPI, UART or PWM.
//
// While the PLL locks, the system clock is the 12 MHz crystal for a few tens of microseconds. The USB clock has its own PLL and stays. The
// peripherals that derive a rate from machine.CPUFrequency (I2C, SPI, UART, PWM) keep the value TinyGo computed for 200 MHz and are off by
// the same ratio as the new clock (1.6 % at 196.8 MHz): hand their Configure the frequency Clock.TinyGoFreq returns (or TinyGoPeriod for a
// PWM period). Not tested on the board.
func SetSystemClock(c Clock) error {
	if err := c.Validate(); err != nil {
		return err
	}
	if !c.HasPLL() {
		return c.CheckSystemClock(sysHz())
	}
	pll := c.PLL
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
