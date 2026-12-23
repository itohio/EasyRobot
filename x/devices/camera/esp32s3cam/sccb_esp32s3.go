//go:build esp32s3

package esp32s3cam

import "machine"

// sccbBus is the SCCB master on a machine.I2C. Its buffers live in the
// struct; machine.I2C on the ESP32-S3 still allocates per transfer (TinyGo
// 0.43), so SCCB access (controls, Identify) allocates. Capture doesn't.
type sccbBus struct {
	i2c *machine.I2C
	w   [3]byte
	r   [1]byte
}

func (b *sccbBus) read(dev uint8, n int) (uint8, error) {
	if err := b.i2c.Tx(uint16(dev), b.w[:n], nil); err != nil {
		return 0, err
	}
	err := b.i2c.Tx(uint16(dev), nil, b.r[:])
	return b.r[0], err
}

func (b *sccbBus) ReadReg8(dev, reg uint8) (uint8, error) {
	b.w[0] = reg
	return b.read(dev, 1)
}

func (b *sccbBus) WriteReg8(dev, reg, val uint8) error {
	b.w[0], b.w[1] = reg, val
	return b.i2c.Tx(uint16(dev), b.w[:2], nil)
}

func (b *sccbBus) ReadReg16(dev uint8, reg uint16) (uint8, error) {
	b.w[0], b.w[1] = uint8(reg>>8), uint8(reg)
	return b.read(dev, 2)
}

func (b *sccbBus) WriteReg16(dev uint8, reg uint16, val uint8) error {
	b.w[0], b.w[1], b.w[2] = uint8(reg>>8), uint8(reg), val
	return b.i2c.Tx(uint16(dev), b.w[:3], nil)
}
