package esp32s3cam

import (
	"time"

	"github.com/itohio/EasyRobot/x/devices/camera"
	"github.com/itohio/EasyRobot/x/devices/camera/sensor"
	"github.com/itohio/EasyRobot/x/devices/esp32s3/gdma"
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

// nodeBytes is the buffer of one GDMA descriptor the camera uses: at most gdma.MaxNode, a multiple of 4 and of the 32-byte cache line, and one
// less than LCD_CAM's CAM_REC_DATA_BYTELEN (an LCD_CAM fact, set in the camera's prepare).
const nodeBytes = 4032

// jpegBufSize is the JPEG buffer to use for a w×h frame: w·h/4 bytes (OV3660
// JPEGs at quality ≥ 10 stayed under 0.18 B/pixel at 2048×1536, E7
// evidence), rounded up to whole descriptors, at least one, at most limit.
// Computed in uint32: w·h of any uint16 pair fits (65535² < 2³²), where the
// target's 32-bit int would overflow (review C3-2).
func jpegBufSize(w, h uint16, limit int) int {
	n := int((uint32(w)*uint32(h)/4 + nodeBytes - 1) / nodeBytes * nodeBytes)
	return min(max(n, nodeBytes), limit)
}

// dmaOutcome turns the final GDMA status into whether the frame ended and
// whether data was lost: any FIFO overflow or underflow is ErrOverflow, even
// with an EOF (such a frame can still look like a JPEG).
func dmaOutcome(st gdma.Status) (ended bool, err error) {
	ended = st.EOF()
	if st.FIFOFault() {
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

const (
	maxNodes  = 384 // 1.5 MB: a PSRAM JPEG buffer (internal SRAM holds at most ~400 KB)
	cacheLine = 32  // D-cache line; PSRAM buffers and chain lengths are multiples of it

	// MaxJPEG is the largest buffer Capture uses for JPEG: maxNodes descriptors of nodeBytes (1,548,288 B), reachable with a PSRAM buffer (Deps.Mem).
	// Internal SRAM buffers are limited by the free heap (~400 KB in all; M3/M45 evidence: 290-322 KB next to FatFs).
	MaxJPEG = maxNodes * nodeBytes

	// dmaLow and dmaHigh bound the DMA-capable internal SRAM on the data bus (SOC_DMA_LOW ... SOC_DMA_HIGH).
	dmaLow  = 0x3FC88000
	dmaHigh = 0x3FD00000

	defaultXCLK = 20_000_000
)

// JPEGBufSize is the JPEG buffer to pass to Capture for cfg's resolution: W*H/4 bytes rounded up to whole descriptors, at most MaxJPEG. That
// holds OV3660 JPEGs at quality >= 10 (<= 0.18 B/pixel at 2048x1536, E7 evidence); a busier scene at a low quality number can still exceed it
// (ErrBufSize: raise the quality number). Sizes above ~300 KB need a PSRAM buffer.
func JPEGBufSize(cfg camera.Config) int { return jpegBufSize(cfg.W, cfg.H, MaxJPEG) }

func xclkHz(cfg camera.Config) uint32 {
	if cfg.XCLK == 0 {
		return defaultXCLK
	}
	return cfg.XCLK
}

// extLen rounds a PSRAM capture length to whole cache lines, so that invalidating what was received never drops a line the CPU wrote outside it:
// a JPEG buffer (its length is only a limit) rounds down, a raw frame (exactly n bytes arrive) rounds up.
func extLen(jpeg bool, n int) int {
	if jpeg {
		return n &^ (cacheLine - 1)
	}
	return (n + cacheLine - 1) &^ (cacheLine - 1)
}

// waitDMA polls the channel's status until it says the frame ended (Done) or the deadline passed, and returns the last status read (0 if the
// deadline had passed at once). yield is called between two polls that found nothing; Capture passes runtime.Gosched, so that on TinyGo's
// cooperative scheduler (runtime/scheduler_cooperative.go: Gosched pushes the current task back on the run queue and pauses it) another goroutine,
// the USB writer or a servo, can run while the DMA does its work. now is time.Now, passed so that a test has a clock; neither is a closure, so the
// loop allocates nothing. The VSYNC waits are waitLevel's: the wait for the pulse yields, the wait for its end is tight (arming latency starts there).
func waitDMA(rx RXChannel, yield func(), now func() time.Time, deadline time.Time) gdma.Status {
	var st gdma.Status
	for now().Before(deadline) {
		if st = rx.Status(); st.Done() {
			break
		}
		yield()
	}
	return st
}

// waitLevel polls p until it reads level, or the deadline passes (false). yield, if not nil, is called between two polls that found the
// wrong level: on TinyGo's cooperative scheduler a loop that never yields stops every other goroutine for as long as it waits, and the wait for
// a VSYNC pulse is up to one frame period (350 ms at 2048x1536), long enough to starve an I2S reader that must take a block every 1.3 ms
// (ER-S3-BOARD-1: the audio block rate fell from 750/s to 548/s with the camera streaming). p is generic, so that the pin is not boxed and the
// loop allocates nothing; now is time.Now, passed so that a test has a clock.
func waitLevel[P interface{ Get() bool }](p P, level bool, yield func(), now func() time.Time, deadline time.Time) bool {
	for p.Get() != level {
		if !now().Before(deadline) {
			return false
		}
		if yield != nil {
			yield()
		}
	}
	return true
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
