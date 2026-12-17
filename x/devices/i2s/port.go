package i2s

// Port is what a program does with an I2S peripheral once its pins and chips are declared, whichever chip the peripheral is on. It is the
// RP2040 port (RP2040 in this package, PIO and DMA) and the ESP port to come (a wrapper over TinyGo's machine.I2S on the ESP32-S3 and C6);
// the types in it, Config and Block, are this package's. A caller written against Port names no chip, no DMA and no clock.
//
// The order is Configure, Start, then Take and Release in pairs, then Stop. Take hands out one Block at a time (ErrBlockHeld if one is
// still held) and Release gives it back (ErrNotHeld if it is not held). SampleRate is the rate the port actually makes, which Configure
// has set from Config.SampleRate within Config.MaxErrorPPM.
type Port interface {
	Configure(cfg Config) error
	Start() error
	Take() (Block, error)
	Release(b Block) error
	Stop() error
	SampleRate() float64
}

// PassThrough configures and starts p, then for blocks blocks takes a Block, copies the words received into the words to send and releases
// it, and stops the stream: the pass-through every example is. It stops at the first error and returns it; once Start has succeeded it
// calls Stop on every way out, and when the error was an earlier one Stop's own is dropped. It allocates nothing.
func PassThrough(p Port, cfg Config, blocks int) error {
	if err := p.Configure(cfg); err != nil {
		return err
	}
	if err := p.Start(); err != nil {
		return err
	}
	for range blocks {
		b, err := p.Take()
		if err != nil {
			_ = p.Stop()
			return err
		}
		copy(b.TX, b.RX)
		if err = p.Release(b); err != nil {
			_ = p.Stop()
			return err
		}
	}
	return p.Stop()
}
