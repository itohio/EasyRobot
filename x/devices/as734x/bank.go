package as734x

// The AS7343 reaches two register banks through one address space. REG_BANK (bit 4 of CFG0, 0xBF,
// regBankMask) picks the bank, and CFG0 itself is visible in both. REG_BANK = 0, the power-on value,
// reaches the registers from 0x80 up; REG_BANK = 1 reaches those below 0x80, the ID at 0x5A among
// them. Source: AS7343 datasheet DS001046 v6-00 (ams OSRAM, 2023-06-07), section 10 "Register
// Description" and section 10.2.8 "CFG0 Register (Address 0xBF)", Figure 53, bit 4 REG_BANK.
// (The datasheet gives the bank-1 range as 0x58-0x66 in section 10 and as 0x20-0x7F in Figure 53;
// the driver sends every register below bank0Limit to bank 1.)
//
// d.bank is the bank the chip is in. selectBank is the only place that changes REG_BANK, so the
// two cannot differ.

// setRegisterBank makes the bank that holds reg the current one.
func (d *Device) setRegisterBank(reg byte) error {
	if reg >= bank0Limit {
		return d.setBankAS7343(0)
	}
	return d.setBankAS7343(1)
}

// setBankAS7343 makes bank the current one, when the device is an AS7343 and not in it already.
func (d *Device) setBankAS7343(bank uint8) error {
	if d.variant != VariantAS7343 {
		return nil
	}
	if d.bank == bank {
		return nil
	}
	return d.selectBank(bank)
}

// selectBank writes REG_BANK in CFG0 (the other bits are kept) and records the bank. It does not
// look at the variant: variant detection needs bank 1 before the variant is known.
func (d *Device) selectBank(bank uint8) error {
	cfg0, err := d.readRegRaw(regCfg0AS7343)
	if err != nil {
		return err
	}
	if bank == 1 {
		cfg0 |= regBankMask
	} else {
		cfg0 &^= regBankMask
	}
	if err := d.writeRegRaw(regCfg0AS7343, cfg0); err != nil {
		return err
	}
	d.bank = bank
	return nil
}
