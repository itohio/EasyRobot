//go:build !esp32s3

package esp32s3cam

// On the host there is no DMA: plain accesses, so the chain logic runs in tests.
func store32(p *uint32, v uint32) { *p = v }
func load32(p *uint32) uint32     { return *p }
