//go:build tinygo

package i2slpf

import "runtime/volatile"

// counter is a word one core stores and the other loads (the scope's write count). On the RP2040 an aligned 32-bit load or store is already
// atomic, and volatile makes the compiler emit it in place; sync/atomic would be a call into flash (__atomic_load_4) from the audio core.
type counter struct{ v volatile.Register32 }

func (c *counter) Load() uint32   { return c.v.Get() }
func (c *counter) Store(v uint32) { c.v.Set(v) }
