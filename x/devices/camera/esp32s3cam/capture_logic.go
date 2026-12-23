package esp32s3cam

import (
	"time"
	"unsafe"

	"github.com/itohio/EasyRobot/x/devices/camera"
	"github.com/itohio/EasyRobot/x/devices/camera/sensor"
)

// Host-independent capture decisions shared by the backends (no build tag,
// tested on the host).

// frameResult turns what the DMA delivered into the frame data or an error.
// buf is the capture buffer, got the bytes received, ended whether the frame
// ended (VSYNC/EOF) before the buffer or the deadline ran out.
//   - JPEG: a complete JPEG (SOI … SOS … EOI) inside the received bytes is
//     the frame, even if the sensor's padding after the EOI overran the
//     buffer. Otherwise a full buffer means the JPEG is larger than it
//     (ErrBufSize), nothing received before the deadline means no frame
//     came (ErrTimeout), and anything else, including a frame that ended
//     with nothing in it, is a cut frame without its FF D8 or FF D9 marker
//     (ErrIncomplete, the shared contract; the K210 does the same).
//   - Raw: the frame ended with exactly frameLen bytes, else ErrTimeout.
func frameResult(jpeg bool, buf []byte, got, frameLen int, ended bool) ([]byte, error) {
	if jpeg {
		if data, ok := jpegSpan(buf[:got]); ok {
			return data, nil
		}
		switch {
		case !ended && got == len(buf):
			return nil, camera.ErrBufSize
		case !ended && got == 0:
			return nil, camera.ErrTimeout
		}
		return nil, camera.ErrIncomplete
	}
	if !ended || got != frameLen {
		return nil, camera.ErrTimeout
	}
	return buf[:frameLen], nil
}

// modeErr maps the sensor driver's "mode not supported" sentinel (driverErr,
// e.g. ov3660.ErrMode) to the shared ErrFormat (contract m8); other errors
// pass through. Each backend passes its own driver's sentinel, so a
// firmware build links only the drivers it uses. The ESP32-S3 backend asks
// ov3660.Supported first instead: an interface comparison links TinyGo's
// reflectlite there (~9 KB).
func modeErr(err, driverErr error) error {
	if err != nil && err == driverErr {
		return camera.ErrFormat
	}
	return err
}

// GDMA descriptor chain arithmetic (ESP32-S3 backend; pure, host-tested).
// A descriptor's first word is size[11:0] | length[23:12] | suc_eof[30] |
// owner[31]; descriptors are 12 bytes (dw0, buffer, next).
const (
	nodeBytes = 4032 // descriptor buffer: ≤ 4095, multiple of 4 and of the 32 B cache line
	descSize  = 12
)

// chainNodes is the number of descriptors covering n bytes.
func chainNodes(n int) int { return (n + nodeBytes - 1) / nodeBytes }

// nodeSize is the buffer size of descriptor i of a chain covering n bytes.
func nodeSize(n, i int) int {
	if i == chainNodes(n)-1 {
		return n - i*nodeBytes
	}
	return nodeBytes
}

// descWord is a fresh descriptor's first word: owned by the DMA, size bytes
// of buffer, nothing received yet.
func descWord(size int) uint32 { return 1<<31 | uint32(size) }

// descLength is the byte count the DMA wrote into a descriptor.
func descLength(dw0 uint32) int { return int(dw0>>12) & 0xFFF }

// eofIndex is the index of the descriptor at eofAddr (IN_SUC_EOF_DES_ADDR) in
// a table of used descriptors at base, or -1 if eofAddr is none of them.
func eofIndex(eofAddr, base uint32, used int) int {
	if eofAddr < base || (eofAddr-base)%descSize != 0 {
		return -1
	}
	i := int((eofAddr - base) / descSize)
	if i >= used {
		return -1
	}
	return i
}

// jpegBufSize is the JPEG buffer to use for a w×h frame: w·h/4 bytes (OV3660
// JPEGs at quality ≥ 10 stayed under 0.18 B/pixel at 2048×1536, E7
// evidence), rounded up to whole descriptors, at least one, at most limit.
// Computed in uint32: w·h of any uint16 pair fits (65535² < 2³²), where the
// target's 32-bit int would overflow (review C3-2).
func jpegBufSize(w, h uint16, limit int) int {
	n := int((uint32(w)*uint32(h)/4 + nodeBytes - 1) / nodeBytes * nodeBytes)
	return min(max(n, nodeBytes), limit)
}

// GDMA RX channel status bits (IN_INT_RAW, ESP32-S3), as in ESP-IDF's
// soc/esp32s3/include/soc/gdma_reg.h and TinyGo's SVD. TRM v1.8 documents
// bits 0–5 only and marks the FIFO-fault bits 6–9 reserved; on the board they
// stayed clear on 80 good back-to-back frames (ER-ESP32CAM-E7 review fixes).
const (
	dmaSucEOF    = 1 << 1
	dmaDscrErr   = 1 << 3
	dmaDscrEmpty = 1 << 4
	dmaFIFOFault = 1<<6 | 1<<7 | 1<<8 | 1<<9 // INFIFO_OVF_L1, UDF_L1, OVF_L3, UDF_L3
)

// dmaDone reports a status that ends the wait for a frame: EOF, a
// descriptor problem, or a FIFO fault (the FIFO watermark bit does not).
func dmaDone(raw uint32) bool {
	return raw&(dmaSucEOF|dmaDscrErr|dmaDscrEmpty|dmaFIFOFault) != 0
}

// dmaOutcome turns the final GDMA status into whether the frame ended and
// whether data was lost: any FIFO overflow or underflow is ErrOverflow, even
// with an EOF (such a frame can still look like a JPEG).
func dmaOutcome(raw uint32) (ended bool, err error) {
	ended = raw&dmaSucEOF != 0
	if raw&dmaFIFOFault != 0 {
		return ended, camera.ErrOverflow
	}
	return ended, nil
}

// maxManualExposure bounds the exposure captureTimeout allows for: the
// OV3660 caps a manual exposure at 65,531 lines, ≈ 3.77 s at 2048×1536.
const maxManualExposure = 4 * time.Second

// captureTimeout is how long Capture waits for a frame under controls c: 2 s,
// plus three exposures when the exposure is manual (at most
// maxManualExposure each), because a long manual exposure stretches the
// frame and Capture may first wait out the frame in progress.
func captureTimeout(c sensor.Controls) time.Duration {
	d := 2 * time.Second
	if !c.AutoExposure {
		d += 3 * min(time.Duration(c.ExposureUS)*time.Microsecond, maxManualExposure)
	}
	return d
}

// waitDMA polls the GDMA status until dmaDone says the frame ended or expired reports the deadline, and returns the last status read (0 if
// expired at once). yield is called between two polls that found nothing; Capture passes runtime.Gosched, so that on TinyGo's cooperative
// scheduler (runtime/scheduler_cooperative.go: Gosched pushes the current task back on the run queue and pauses it) another goroutine, the USB
// writer or a servo, can run while the DMA does its work. The sensor-edge waits are not this loop and stay tight: arming latency matters there.
func waitDMA(poll func() uint32, yield func(), expired func() bool) uint32 {
	raw := uint32(0)
	for !expired() {
		if raw = poll(); dmaDone(raw) {
			break
		}
		yield()
	}
	return raw
}

const (
	maxNodes  = 384 // 1.5 MB: a PSRAM JPEG buffer (internal SRAM holds at most ~400 KB)
	cacheLine = 32  // D-cache line; PSRAM buffers and chain lengths are multiples of it
)

// dmaDesc is a GDMA linked-list descriptor: dw0 = size[11:0] |
// length[23:12] | suc_eof[30] | owner[31]; buffer address; next descriptor.
type dmaDesc struct{ dw0, buf, next uint32 }

// buildChain points the descriptors at buf[:n] in nodeBytes pieces and
// returns how many it used.
func buildChain(d *[maxNodes]dmaDesc, buf []byte, n int) int {
	used := chainNodes(n)
	base := uintptr(unsafe.Pointer(unsafe.SliceData(buf)))
	for i := 0; i < used; i++ {
		next := uint32(0)
		if i+1 < used {
			next = uint32(uintptr(unsafe.Pointer(&d[i+1])))
		}
		store32(&d[i].dw0, descWord(nodeSize(n, i)))
		store32(&d[i].buf, uint32(base+uintptr(i*nodeBytes)))
		store32(&d[i].next, next)
	}
	return used
}

// received sums the descriptor lengths up to the EOF descriptor (or all of
// them when there is none).
func received(d *[maxNodes]dmaDesc, used int, eofDesc uint32) int {
	last := eofIndex(eofDesc, uint32(uintptr(unsafe.Pointer(&d[0]))), used)
	if last < 0 {
		last = used - 1
	}
	total := 0
	for i := 0; i <= last; i++ {
		total += descLength(load32(&d[i].dw0))
	}
	return total
}

// extLen rounds a PSRAM capture length to whole cache lines, so that invalidating what was received never drops a line the CPU wrote outside it:
// a JPEG buffer (its length is only a limit) rounds down, a raw frame (exactly n bytes arrive) rounds up.
func extLen(jpeg bool, n int) int {
	if jpeg {
		return n &^ (cacheLine - 1)
	}
	return (n + cacheLine - 1) &^ (cacheLine - 1)
}

// dmaRun is the order of one capture into buf[:n]: build the descriptor chain, for PSRAM (ext != nil) write back and invalidate the range before
// the DMA starts, run the DMA through arm, and invalidate the received part, rounded up to a cache line, after it. The invalidation runs also when
// the capture failed, so the cache never holds stale lines of the buffer. arm gets the number of descriptors used. A failed write-back is
// camera.ErrBufAlign (the memory is not managed by the cache adapter).
func dmaRun(ext CacheSync, d *[maxNodes]dmaDesc, buf []byte, n int, arm func(used int) (got int, raw uint32)) (int, uint32, error) {
	if ext != nil {
		if ext.WritebackInvalidate(buf[:n:n]) != nil {
			return 0, 0, camera.ErrBufAlign
		}
	}
	got, raw := arm(buildChain(d, buf, n))
	if ext != nil {
		m := (got + cacheLine - 1) &^ (cacheLine - 1)
		if err := ext.Invalidate(buf[:m:m]); err != nil {
			return got, raw, err
		}
	}
	return got, raw, nil
}

// CacheSync is the D-cache maintenance Capture needs for buffers in PSRAM:
// the GDMA writes PSRAM behind the cache. x/devices/esp32s3/psram.Device
// implements it. Both methods take cache-line (32 B) aligned slices and
// fail for memory they do not manage. It is an interface, called once per
// frame, so that PSRAM stays optional and this package does not import the
// psram package; the backend itself is still chosen by build tag.
type CacheSync interface {
	WritebackInvalidate([]byte) error
	Invalidate([]byte) error
}
