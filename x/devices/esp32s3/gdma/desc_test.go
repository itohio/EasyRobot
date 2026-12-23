package gdma

import (
	"errors"
	"testing"
	"unsafe"

	"github.com/itohio/EasyRobot/x/devices"
)

const node = 4032 // the camera's node size: a multiple of 4 and of the 32-byte cache line

func addr(p unsafe.Pointer) uint32 { return uint32(uintptr(p)) }

func TestBuildChainLinksNodesOverTheBuffer(t *testing.T) {
	d := make([]Desc, 8)
	n := 2*node + 100
	buf := make([]byte, n)
	used, err := BuildChain(d, buf, n, node)
	if err != nil || used != 3 {
		t.Fatalf("used %d, %v, want 3 nodes", used, err)
	}
	base := addr(unsafe.Pointer(&buf[0]))
	for i, want := range []int{node, node, 100} {
		if got := int(d[i].DW0 & 0xFFF); got != want {
			t.Errorf("node %d size %d, want %d", i, got, want)
		}
		if d[i].DW0>>31 != 1 {
			t.Errorf("node %d is not owned by the DMA", i)
		}
		if d[i].Buf != base+uint32(i*node) {
			t.Errorf("node %d points at %#x, want %#x", i, d[i].Buf, base+uint32(i*node))
		}
	}
	if d[0].Next != addr(unsafe.Pointer(&d[1])) || d[1].Next != addr(unsafe.Pointer(&d[2])) || d[2].Next != 0 {
		t.Errorf("links %#x %#x %#x: want each to the next node and the last to 0", d[0].Next, d[1].Next, d[2].Next)
	}
}

func TestBuildChainRefusesWhatDoesNotFit(t *testing.T) {
	buf := make([]byte, 8192)
	for name, c := range map[string]struct {
		d       int
		n, node int
	}{
		"node over 12 bits":   {4, 8192, MaxNode + 1},
		"node not a word":     {4, 8192, 4030},
		"node zero":           {4, 8192, 0},
		"n zero":              {4, 0, node},
		"n beyond the buffer": {4, 8193, node},
		"table too short":     {1, 8192, node},
	} {
		d := make([]Desc, c.d)
		if used, err := BuildChain(d, buf, c.n, c.node); !errors.Is(err, devices.ErrInvalidValue) || used != 0 {
			t.Errorf("%s: %d, %v, want 0 and ErrInvalidValue", name, used, err)
		}
		if d[0] != (Desc{}) {
			t.Errorf("%s: wrote %v into the table", name, d[0])
		}
	}
}

// Received sums the lengths the DMA wrote, up to the EOF descriptor; with no EOF every used node counts.
func TestReceivedSumsUpToTheEOFDescriptor(t *testing.T) {
	d := make([]Desc, 4)
	d[0].DW0, d[1].DW0, d[2].DW0 = 4000<<12, 4000<<12, 500<<12
	base := addr(unsafe.Pointer(&d[0]))
	if got := Received(d, 3, base+DescBytes); got != 8000 {
		t.Errorf("EOF at node 1: %d, want 8000", got)
	}
	if got := Received(d, 3, 0); got != 8500 {
		t.Errorf("no EOF: %d, want all three, 8500", got)
	}
	if got := Received(d, 3, base+1); got != 8500 {
		t.Errorf("unaligned EOF address: %d, want it ignored, 8500", got)
	}
	if got := Received(d, 2, base+2*DescBytes); got != 8000 {
		t.Errorf("EOF address past the used nodes: %d, want it ignored, 8000", got)
	}
}

func TestEOFIndex(t *testing.T) {
	const base = 0x3FC90000
	for _, tt := range []struct {
		eof  uint32
		used int
		want int
	}{
		{base, 3, 0}, {base + DescBytes, 3, 1}, {base + 2*DescBytes, 3, 2},
		{base + 3*DescBytes, 3, -1}, // past the used nodes
		{base - DescBytes, 3, -1},   // below the table
		{base + 1, 3, -1},           // not on a descriptor boundary
		{0, 3, -1},                  // no EOF
	} {
		if got := EOFIndex(tt.eof, base, tt.used); got != tt.want {
			t.Errorf("EOFIndex(%#x, base, %d) = %d, want %d", tt.eof, tt.used, got, tt.want)
		}
	}
}

func TestDescLength(t *testing.T) {
	if got := (Desc{DW0: 1<<31 | 4032<<12 | 4032}).Length(); got != 4032 {
		t.Errorf("Length %d, want 4032 (bits 23:12)", got)
	}
	if got := (Desc{DW0: 1<<31 | 1<<30 | 0xFFF}).Length(); got != 0 {
		t.Errorf("Length %d, want 0: size and flag bits are not the length", got)
	}
}
