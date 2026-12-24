package devices

// validate7BitAddr reports whether addr is a 7-bit I2C address, 0x00..0x7F. I2C.Tx takes a uint16, so a bus
// that talks 7-bit addresses must refuse a wider one instead of cutting it down to another device's address.
// Reserved addresses (0x00-0x07, 0x78-0x7F) are 7-bit and pass: what they mean is the bus's business.
func validate7BitAddr(addr uint16) error {
	if addr > 0x7F {
		return ErrInvalidValue
	}
	return nil
}
