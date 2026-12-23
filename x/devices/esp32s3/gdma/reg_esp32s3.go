//go:build esp32s3

package gdma

import "runtime/volatile"

// reg32 is one 32-bit register: volatile.Register32 on the chip.
type reg32 = volatile.Register32

// store32 and load32 access a descriptor word the controller reads or writes, so the compiler neither reorders nor drops them.
func store32(p *uint32, v uint32) { volatile.StoreUint32(p, v) }
func load32(p *uint32) uint32     { return volatile.LoadUint32(p) }
