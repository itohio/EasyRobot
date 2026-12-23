package gdma

import (
	"unsafe"

	"github.com/itohio/EasyRobot/x/devices"
)

// Desc is a GDMA linked-list descriptor, 12 bytes: DW0 = size[11:0] | length[23:12] | suc_eof[30] | owner[31]; the buffer address; the next
// descriptor's address (0 ends the list). The controller reads and writes them, so a caller keeps its table in DMA-capable internal SRAM, word
// aligned.
type Desc struct{ DW0, Buf, Next uint32 }

const (
	// DescBytes is the size of a Desc.
	DescBytes = 12
	// MaxNode is the largest buffer one descriptor can describe: its size and length fields are 12 bits.
	MaxNode = 4095

	ownerDMA   = 1 << 31 // DW0.owner: the descriptor belongs to the controller
	lengthPos  = 12      // DW0.length, bits 23:12: the bytes the controller wrote
	lengthMask = 0xFFF
)

// BuildChain points the descriptors of d at buf[:n] in pieces of node bytes (the last one shorter), owner = DMA, and returns how many it used.
// node must be a positive multiple of 4 and at most MaxNode, n positive and within buf, and d long enough; otherwise it fails
// (devices.ErrInvalidValue) and writes nothing.
func BuildChain(d []Desc, buf []byte, n, node int) (int, error) {
	if node <= 0 || node > MaxNode || node%4 != 0 || n <= 0 || n > len(buf) {
		return 0, devices.ErrInvalidValue
	}
	used := (n + node - 1) / node
	if used > len(d) {
		return 0, devices.ErrInvalidValue
	}
	base := uintptr(unsafe.Pointer(unsafe.SliceData(buf)))
	for i := 0; i < used; i++ {
		next := uint32(0)
		if i+1 < used {
			next = uint32(uintptr(unsafe.Pointer(&d[i+1])))
		}
		size := node
		if i == used-1 {
			size = n - i*node
		}
		store32(&d[i].DW0, ownerDMA|uint32(size))
		store32(&d[i].Buf, uint32(base+uintptr(i*node)))
		store32(&d[i].Next, next)
	}
	return used, nil
}

// Received sums the lengths the controller wrote into d[:used], up to the descriptor at address eof (IN_SUC_EOF_DES_ADDR) or, when eof is none
// of them, all of them.
func Received(d []Desc, used int, eof uint32) int {
	last := used - 1
	if used > 0 {
		if i := EOFIndex(eof, uint32(uintptr(unsafe.Pointer(&d[0]))), used); i >= 0 {
			last = i
		}
	}
	total := 0
	for i := 0; i <= last; i++ {
		total += Desc{DW0: load32(&d[i].DW0)}.Length()
	}
	return total
}

// EOFIndex is the index of the descriptor at address eof in a table of used descriptors at address base, or -1 when eof is none of them.
func EOFIndex(eof, base uint32, used int) int {
	if eof < base || (eof-base)%DescBytes != 0 {
		return -1
	}
	i := int((eof - base) / DescBytes)
	if i >= used {
		return -1
	}
	return i
}

// Length is the byte count the controller wrote into a descriptor.
func (d Desc) Length() int { return int(d.DW0>>lengthPos) & lengthMask }
