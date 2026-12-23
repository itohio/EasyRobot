//go:build !esp32s3

package gdma

// reg32 is a register on a host: a word that records each write when log is set, so a test can check the ORDER of a register sequence.
type reg32 struct {
	v    uint32
	name string
	log  *[]Write
}

// Write is one recorded register write.
type Write struct {
	Reg string
	Op  string // "set", "setbits" or "clearbits"
	Val uint32
}

func (r *reg32) rec(op string, v uint32) {
	if r.log != nil {
		*r.log = append(*r.log, Write{r.name, op, v})
	}
}

func (r *reg32) Get() uint32        { return r.v }
func (r *reg32) Set(v uint32)       { r.v = v; r.rec("set", v) }
func (r *reg32) SetBits(m uint32)   { r.v |= m; r.rec("setbits", m) }
func (r *reg32) ClearBits(m uint32) { r.v &^= m; r.rec("clearbits", m) }

// On a host there is no DMA: plain accesses, so the chain logic runs in tests.
func store32(p *uint32, v uint32) { *p = v }
func load32(p *uint32) uint32     { return *p }
