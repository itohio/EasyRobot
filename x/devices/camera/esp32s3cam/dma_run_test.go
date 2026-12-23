package esp32s3cam

import (
	"errors"
	"reflect"
	"testing"
	"unsafe"
)

type fakeCache struct {
	log     *[]string
	wbErr   error
	lens    []int
	invalid []int
}

func (f *fakeCache) WritebackInvalidate(b []byte) error {
	*f.log = append(*f.log, "writeback")
	f.lens = append(f.lens, len(b))
	return f.wbErr
}

func (f *fakeCache) Invalidate(b []byte) error {
	*f.log = append(*f.log, "invalidate")
	f.invalid = append(f.invalid, len(b))
	return nil
}

// descBase is the address the table sits at, as received sees it (the 32-bit truncation the hardware register holds).
func descBase(d *[maxNodes]dmaDesc) uint32 { return uint32(uintptr(unsafe.Pointer(&d[0]))) }

func TestBuildChainLinksNodesOverTheBuffer(t *testing.T) {
	var d [maxNodes]dmaDesc
	n := 2*nodeBytes + 100
	buf := make([]byte, n)
	used := buildChain(&d, buf, n)
	if used != 3 {
		t.Fatalf("used %d nodes, want 3", used)
	}
	base := uint32(uintptr(unsafe.Pointer(&buf[0])))
	for i, want := range []int{nodeBytes, nodeBytes, 100} {
		if got := int(d[i].dw0 & 0xFFF); got != want {
			t.Errorf("node %d size %d, want %d", i, got, want)
		}
		if d[i].dw0>>31 != 1 {
			t.Errorf("node %d is not owned by the DMA", i)
		}
		if d[i].buf != base+uint32(i*nodeBytes) {
			t.Errorf("node %d points at %#x, want %#x", i, d[i].buf, base+uint32(i*nodeBytes))
		}
	}
	if d[0].next != uint32(uintptr(unsafe.Pointer(&d[1]))) || d[1].next != uint32(uintptr(unsafe.Pointer(&d[2]))) || d[2].next != 0 {
		t.Errorf("links %#x %#x %#x: want each to the next node and the last to 0", d[0].next, d[1].next, d[2].next)
	}
}

// received sums the lengths the DMA wrote, up to the EOF descriptor; with no EOF every used node counts.
func TestReceivedSumsUpToTheEOFDescriptor(t *testing.T) {
	var d [maxNodes]dmaDesc
	d[0].dw0, d[1].dw0, d[2].dw0 = 4000<<12, 4000<<12, 500<<12
	base := descBase(&d)
	if got := received(&d, 3, base+descSize); got != 8000 {
		t.Errorf("EOF at node 1: %d, want 8000", got)
	}
	if got := received(&d, 3, 0); got != 8500 {
		t.Errorf("no EOF: %d, want all three, 8500", got)
	}
	if got := received(&d, 3, base+1); got != 8500 {
		t.Errorf("unaligned EOF address: %d, want it ignored, 8500", got)
	}
	if got := received(&d, 2, base+2*descSize); got != 8000 {
		t.Errorf("EOF address past the used nodes: %d, want it ignored, 8000", got)
	}
}

func TestExtLenRoundsJPEGDownAndRawUp(t *testing.T) {
	for _, tt := range []struct {
		jpeg bool
		n, w int
	}{{true, 1000, 992}, {true, 1024, 1024}, {false, 1000, 1024}, {false, 1024, 1024}, {false, 1, 32}} {
		if got := extLen(tt.jpeg, tt.n); got != tt.w {
			t.Errorf("extLen(%v, %d) = %d, want %d", tt.jpeg, tt.n, got, tt.w)
		}
	}
}

// PSRAM coherence: write back and invalidate before the DMA starts, invalidate the received part (rounded up to a cache line) after it, also when
// the capture came back short.
func TestDMARunOrdersTheCacheMaintenanceAroundTheDMA(t *testing.T) {
	var log []string
	f := &fakeCache{log: &log}
	var d [maxNodes]dmaDesc
	buf := make([]byte, 4096)
	got, raw, err := dmaRun(f, &d, buf, 4096, func(used int) (int, uint32) {
		log = append(log, "dma")
		if used != 2 {
			t.Errorf("arm got %d nodes, want 2 (4096 bytes in %d-byte nodes)", used, nodeBytes)
		}
		return 1000, dmaSucEOF
	})
	if err != nil || got != 1000 || raw != dmaSucEOF {
		t.Fatalf("got %d, %#x, %v", got, raw, err)
	}
	if want := []string{"writeback", "dma", "invalidate"}; !reflect.DeepEqual(log, want) {
		t.Fatalf("order %v, want %v", log, want)
	}
	if f.lens[0] != 4096 || f.invalid[0] != 1024 {
		t.Errorf("writeback of %d bytes and invalidate of %d, want 4096 and 1000 rounded up to 1024", f.lens[0], f.invalid[0])
	}
}

func TestDMARunDoesNotStartTheDMAWhenTheWritebackFails(t *testing.T) {
	var log []string
	f := &fakeCache{log: &log, wbErr: errors.New("not managed")}
	var d [maxNodes]dmaDesc
	_, _, err := dmaRun(f, &d, make([]byte, 64), 64, func(int) (int, uint32) { log = append(log, "dma"); return 0, 0 })
	if err == nil || !reflect.DeepEqual(log, []string{"writeback"}) {
		t.Fatalf("err %v, order %v: want an error and no DMA", err, log)
	}
}

func TestDMARunWithoutCacheSyncTouchesNoCache(t *testing.T) {
	var d [maxNodes]dmaDesc
	got, _, err := dmaRun(nil, &d, make([]byte, 64), 64, func(int) (int, uint32) { return 64, dmaSucEOF })
	if err != nil || got != 64 {
		t.Fatalf("%d, %v", got, err)
	}
}
