//go:build rp2040

package sysfreq

import "device/rp"

// Hz is the system clock the chip runs at now, read from the clock registers (reads only) and decoded by Decode: the real clock, not a value
// a program recorded. It returns an error when the registers hold a clock Decode does not know.
func Hz() (uint32, error) {
	return Decode(Regs{
		RefCtrl: rp.CLOCKS.CLK_REF_CTRL.Get(),
		RefDiv:  rp.CLOCKS.CLK_REF_DIV.Get(),
		SysCtrl: rp.CLOCKS.CLK_SYS_CTRL.Get(),
		SysDiv:  rp.CLOCKS.CLK_SYS_DIV.Get(),
		PLLCS:   rp.PLL_SYS.CS.Get(),
		PLLFB:   rp.PLL_SYS.FBDIV_INT.Get(),
		PLLP:    rp.PLL_SYS.PRIM.Get(),
	})
}
