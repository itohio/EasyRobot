package gdma

// Desc is a GDMA linked-list descriptor, 12 bytes: DW0 = size[11:0] | length[23:12] | suc_eof[30] | owner[31]; the buffer address; the next
// descriptor's address (0 ends the list). The controller reads and writes them, so a caller keeps its table in DMA-capable internal SRAM, word
// aligned.
type Desc struct{ DW0, Buf, Next uint32 }

const (
	// DescBytes is the size of a Desc.
	DescBytes = 12
	// MaxNode is the largest buffer one descriptor can describe: its size and length fields are 12 bits.
	MaxNode = 4095
)

// BuildChain points the descriptors of d at buf[:n] in pieces of node bytes (the last one shorter), owner = DMA, and returns how many it used.
// node must be a positive multiple of 4 and at most MaxNode, n positive and within buf, and d long enough; otherwise it fails
// (devices.ErrInvalidValue) and writes nothing.
func BuildChain(d []Desc, buf []byte, n, node int) (int, error) {
	return 0, nil
}

// Received sums the lengths the controller wrote into d[:used], up to the descriptor at address eof (IN_SUC_EOF_DES_ADDR) or, when eof is none
// of them, all of them.
func Received(d []Desc, used int, eof uint32) int { return 0 }

// EOFIndex is the index of the descriptor at address eof in a table of used descriptors at address base, or -1 when eof is none of them.
func EOFIndex(eof, base uint32, used int) int { return 0 }

// Length is the byte count the controller wrote into a descriptor.
func (d Desc) Length() int { return 0 }
