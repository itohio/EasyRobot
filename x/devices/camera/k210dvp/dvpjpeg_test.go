package k210dvp

import (
	"encoding/binary"
	"errors"
	"math/rand/v2"
	"testing"
	"unsafe"

	"github.com/itohio/EasyRobot/x/devices/camera"
)

// dvpLayout lays a byte stream out as the K210 DVP stores it: each 32-bit
// word holds four stream bytes in reverse order. The result is 4-byte
// aligned.
func dvpLayout(stream []byte) []byte {
	w := make([]uint32, (len(stream)+3)/4)
	b := unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(w))), 4*len(w))
	for i := 0; i+4 <= len(stream); i += 4 {
		binary.NativeEndian.PutUint32(b[i:], binary.LittleEndian.Uint32([]byte{stream[i+3], stream[i+2], stream[i+1], stream[i]}))
	}
	return b
}

// TestDVPJPEG: the stream comes back in order, cut right after FF D9 at
// every byte offset within a word (also when FF and D9 straddle words);
// frames without either marker are ErrIncomplete.
func TestDVPJPEG(t *testing.T) {
	jpeg := []byte{0xFF, 0xD8, 0xFF, 0xDB, 1, 2, 0xFF, 0x00, 3, 4, 5, 0xFF, 0xD9}
	for pad := range 4 {
		stream := append(append([]byte{}, jpeg[:2]...), make([]byte, pad)...)
		stream = append(stream, jpeg[2:]...)
		want := len(stream)
		stream = append(stream, make([]byte, 64-len(stream))...)
		b := dvpLayout(stream)
		n, err := dvpJPEG(b)
		if err != nil || n != want || string(b[:n]) != string(stream[:want]) {
			t.Errorf("pad %d: n %d err %v bytes % x, want % x", pad, n, err, b[:n], stream[:want])
		}
	}
	for name, stream := range map[string][]byte{
		"no FF D9":           append([]byte{0xFF, 0xD8, 1, 2}, make([]byte, 60)...),
		"no FF D8":           append([]byte{0, 0, 0xFF, 0xD9}, make([]byte, 60)...),
		"FF but not D8":      append([]byte{0xFF, 0xD7, 0xFF, 0xD9}, make([]byte, 60)...),
		"D8 without FF":      append([]byte{0x00, 0xD8, 0xFF, 0xD9}, make([]byte, 60)...),
		"lone D9s, no FF D9": append([]byte{0xFF, 0xD8, 0xD9, 1, 0xD9, 0xD9, 0, 0xD9}, make([]byte, 56)...),
	} {
		if _, err := dvpJPEG(dvpLayout(stream)); !errors.Is(err, camera.ErrIncomplete) {
			t.Errorf("%s: err %v, want ErrIncomplete", name, err)
		}
	}
	// The frame ends at the first
	// FF D9, and an EOI in the buffer's last word is found.
	for name, c := range map[string]struct {
		stream []byte
		n      int
	}{
		"two EOIs":           {append([]byte{0xFF, 0xD8, 7, 0xFF, 0xD9, 0, 0xFF, 0xD9}, make([]byte, 56)...), 5},
		"EOI in last word":   {append(append([]byte{0xFF, 0xD8}, make([]byte, 58)...), 0, 0xD9, 0xFF, 0xD9), 64},
		"lone D9 before EOI": {append([]byte{0xFF, 0xD8, 0xD9, 1, 0xFF, 0xD9}, make([]byte, 58)...), 6},
	} {
		b := dvpLayout(c.stream)
		if n, err := dvpJPEG(b); err != nil || n != c.n || string(b[:n]) != string(c.stream[:c.n]) {
			t.Errorf("%s: n %d err %v, want %d", name, n, err, c.n)
		}
	}
}

// TestDVPJPEGStaleTail: the capture buffer is reused. A frame cut short
// (no FF D9) written over a longer previous frame must come back
// ErrIncomplete from captureJPEG (the path Capture takes): the previous
// frame's bytes after it must not complete it (they can hold "D9 FF" pairs
// that read as FF D9 once reversed again). Frame and cut lengths are
// random, so a partial clear fails too.
func TestDVPJPEGStaleTail(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	frame := func(n int, eoi bool) []byte {
		s := make([]byte, n)
		for i := range s {
			s[i] = byte(r.IntN(256))
		}
		s[0], s[1] = 0xFF, 0xD8
		for i := 2; i+1 < n; i++ { // no stray EOI inside the frame
			if s[i] == 0xFF && s[i+1] == 0xD9 {
				s[i+1] = 0x00
			}
		}
		if eoi {
			s[n-2], s[n-1] = 0xFF, 0xD9
		}
		return s
	}
	words := make([]uint64, 64*1024/8) // 8-byte aligned, as the DVP buffer
	buf := unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(words))), 64*1024)
	dvp := func(stream []byte) func() error { // the DVP writes only this frame's lines
		return func() error { copy(buf, dvpLayout(stream)); return nil }
	}
	for k := range 200 {
		long := 4 * (1000 + r.IntN(15000)) // up to 64,000 B
		f := frame(long, true)
		if n, err := captureJPEG(buf, dvp(f)); err != nil || n != long {
			t.Fatalf("frame %d: complete %d-byte frame: n %d err %v", k, long, n, err)
		}
		cut := 4 * (1 + r.IntN(long/4-1)) // shorter, no EOI
		if n, err := captureJPEG(buf, dvp(frame(cut, false))); !errors.Is(err, camera.ErrIncomplete) {
			t.Fatalf("frame %d: %d-byte cut frame over a %d-byte one: n %d err %v, want ErrIncomplete", k, cut, long, n, err)
		}
	}
}
