package devices

// I2CTx is the one thing of an I2C bus that a register-level driver needs: a combined write-then-read transaction.
// A driver that only calls Tx takes this, so it accepts any I2C and also a bare machine.I2C, without ReadRegister
// and WriteRegister. I2C satisfies it.
type I2CTx interface {
	// Tx performs a generic I2C transaction; see I2C.Tx.
	Tx(addr uint16, w, r []byte) error
}

var _ I2CTx = I2C(nil)
