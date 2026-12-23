//go:build esp32s3

package esp32s3cam

import "runtime/volatile"

// store32 and load32 access descriptor words the GDMA reads and writes, so the compiler neither reorders nor drops them.
func store32(p *uint32, v uint32) { volatile.StoreUint32(p, v) }
func load32(p *uint32) uint32     { return volatile.LoadUint32(p) }
