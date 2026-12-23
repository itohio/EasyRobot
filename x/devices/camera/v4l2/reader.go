package v4l2

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"strings"
	"syscall"
	"time"
	"unsafe"

	"github.com/itohio/EasyRobot/x/devices"
)

// ErrUnavailable is wrapped by every error that means the capture cannot run: the device is missing or busy, is
// not a streaming capture board, offers neither MJPEG nor JPEG, or the host is not Linux. It matches
// devices.ErrInvalidState under errors.Is too.
var ErrUnavailable error = unavailableError{}

type unavailableError struct{}

func (unavailableError) Error() string { return "v4l2: capture unavailable" }

func (unavailableError) Is(target error) bool { return target == devices.ErrInvalidState }

// Sink receives the frames. Frame is called once per delivered frame, from the reader's goroutine: jpeg is the
// driver's buffer, valid only during the call (the reader hands the buffer back to the driver when Frame
// returns), so a sink that keeps the frame copies it. width and height are the size the board granted at
// negotiation; at is the capture time in Unix nanoseconds (the driver's own buffer time when it gives one).
// Frame returns false to refuse the frame (it is counted as dropped); it must not block for long, because the
// driver has only Config.Buffers buffers to fill meanwhile.
type Sink interface {
	Frame(jpeg []byte, width, height int, at int64) bool
}

// Config is how a capture asks the board for its stream. Zero fields take the
// defaults.
type Config struct {
	// Width and Height are the size asked for (default 720x576, analog SD); the
	// board's listed size closest in area is used.
	Width, Height int
	// MaxFPS caps the rate: the fastest listed interval up to it (default 30).
	MaxFPS int
	// Buffers is the number of mmap buffers requested (default 4).
	Buffers int
	// PollEvery bounds how long a stop waits for the reader (default 250 ms).
	PollEvery time.Duration
	Log       *slog.Logger
}

func (c *Config) defaults() {
	if c.Width <= 0 || c.Height <= 0 {
		c.Width, c.Height = 720, 576
	}
	if c.MaxFPS <= 0 {
		c.MaxFPS = 30
	}
	if c.Buffers <= 0 {
		c.Buffers = 4
	}
	if c.PollEvery <= 0 {
		c.PollEvery = 250 * time.Millisecond
	}
	if c.Log == nil {
		c.Log = slog.New(slog.DiscardHandler)
	}
}

// kernel is the part of the OS the reader uses; the real one is over
// golang.org/x/sys/unix (kernel_linux.go), tests use an in-memory driver.
type kernel interface {
	Open(path string) (fd int, err error)
	Close(fd int) error
	Ioctl(fd int, req uintptr, arg unsafe.Pointer) error
	Mmap(fd int, offset int64, length int) ([]byte, error)
	Munmap(b []byte) error
	// Poll waits up to timeout for a dequeueable buffer; an error means the
	// device is gone.
	Poll(fd int, timeout time.Duration) (ready bool, err error)
}

type board struct {
	card    string
	formats []formatInfo
}

type formatInfo struct {
	pix  uint32
	desc string
}

func (f formatInfo) String() string {
	if f.desc == "" {
		return pixName(f.pix)
	}
	return pixName(f.pix) + " (" + f.desc + ")"
}

// choice is what the reader asked the board for.
type choice struct {
	pix           uint32
	width, height uint32
	interval      fract // zero: not set
}

// run opens path, negotiates MJPEG (or JPEG), streams until ctx ends or the
// device fails, and hands each buffer's JPEG, unaltered, to sink. It always
// stops the stream, unmaps the buffers and closes the device before returning.
func run(ctx context.Context, k kernel, path string, cfg Config, sink Sink) error {
	cfg.defaults()
	fd, err := k.Open(path)
	if err != nil {
		return openError(path, "open", err)
	}
	defer k.Close(fd)

	b, err := probe(k, fd, path)
	if err != nil {
		return err
	}
	ch, err := negotiate(k, fd, path, b, cfg)
	if err != nil {
		return err
	}
	bufs, err := mapBuffers(k, fd, path, cfg.Buffers)
	if err != nil {
		return err
	}
	defer func() {
		for _, m := range bufs {
			k.Munmap(m)
		}
	}()
	var qb buffer
	for i := range bufs {
		if err := queue(k, fd, &qb, uint32(i)); err != nil {
			return openError(path, "queue a buffer", err)
		}
	}
	typ := int32(bufTypeVideoCapture)
	if err := k.Ioctl(fd, vidiocStreamon, unsafe.Pointer(&typ)); err != nil {
		return openError(path, "start streaming", err)
	}
	defer k.Ioctl(fd, vidiocStreamoff, unsafe.Pointer(&typ))

	fps := 0.0
	if ch.interval.Num > 0 {
		fps = float64(ch.interval.Den) / float64(ch.interval.Num)
	}
	cfg.Log.Info("v4l2 capture start", "device", path, "card", b.card, "format", pixName(ch.pix),
		"width", ch.width, "height", ch.height, "fps", fps, "formats", joinFormats(b.formats))
	frames, dropped, err := stream(ctx, k, fd, path, cfg, bufs, ch, sink)
	cfg.Log.Info("v4l2 capture stop", "device", path, "frames", frames, "dropped", dropped)
	return err
}

// openError turns an errno during setup into the capture's unavailable error.
func openError(path, what string, err error) error {
	switch {
	case errors.Is(err, fs.ErrNotExist):
		return fmt.Errorf("%w: capture device %s not found", ErrUnavailable, path)
	case errors.Is(err, syscall.EBUSY):
		return fmt.Errorf("%w: %s is busy (another process holds the device)", ErrUnavailable, path)
	}
	return fmt.Errorf("%w: %s %s: %w", ErrUnavailable, what, path, err)
}

// probe reads the board's name and capabilities, then the formats it lists.
func probe(k kernel, fd int, path string) (board, error) {
	var c capability
	if err := k.Ioctl(fd, vidiocQuerycap, unsafe.Pointer(&c)); err != nil {
		return board{}, openError(path, "query capabilities of", err)
	}
	caps := c.Capabilities
	if caps&capDeviceCaps != 0 {
		caps = c.DeviceCaps
	}
	b := board{card: cString(c.Card[:])}
	if b.card == "" {
		b.card = path
	}
	if caps&capVideoCapture == 0 || caps&capStreaming == 0 {
		return b, fmt.Errorf("%w: %s (%s) is not a streaming capture device", ErrUnavailable, b.card, path)
	}
	for i := uint32(0); i < 256; i++ {
		d := fmtDesc{Index: i, Type: bufTypeVideoCapture}
		if err := k.Ioctl(fd, vidiocEnumFmt, unsafe.Pointer(&d)); err != nil {
			if errors.Is(err, syscall.EINVAL) {
				break
			}
			return b, openError(path, "list the formats of", err)
		}
		b.formats = append(b.formats, formatInfo{pix: d.PixelFormat, desc: cString(d.Description[:])})
	}
	return b, nil
}

// negotiate picks MJPG (else JPEG), the listed size closest to the request and
// the fastest listed rate up to MaxFPS, and sets them. A board with neither
// format is refused, naming what it lists; nothing is transcoded.
func negotiate(k kernel, fd int, path string, b board, cfg Config) (choice, error) {
	ch := choice{}
	for _, want := range []uint32{pixMJPEG, pixJPEG} {
		for _, f := range b.formats {
			if f.pix == want {
				ch.pix = want
			}
		}
		if ch.pix != 0 {
			break
		}
	}
	if ch.pix == 0 {
		return ch, fmt.Errorf("%w: %s (%s) offers %s; the rig needs MJPEG or JPEG, nothing is transcoded",
			ErrUnavailable, b.card, path, joinFormats(b.formats))
	}
	w, h := pickSize(k, fd, ch.pix, uint32(cfg.Width), uint32(cfg.Height))
	f := format{Type: bufTypeVideoCapture, Pix: pixFormat{Width: w, Height: h, PixelFormat: ch.pix, Field: fieldAny}}
	if err := k.Ioctl(fd, vidiocSFmt, unsafe.Pointer(&f)); err != nil {
		return ch, openError(path, "set the format of", err)
	}
	if f.Pix.PixelFormat != ch.pix {
		return ch, fmt.Errorf("%w: %s changed the format to %s", ErrUnavailable, b.card, pixName(f.Pix.PixelFormat))
	}
	ch.width, ch.height = f.Pix.Width, f.Pix.Height
	if iv, ok := pickInterval(k, fd, ch, cfg.MaxFPS); ok {
		p := streamParm{Type: bufTypeVideoCapture}
		p.Capture.TimePerFrame = iv
		if err := k.Ioctl(fd, vidiocSParm, unsafe.Pointer(&p)); err == nil {
			ch.interval = p.Capture.TimePerFrame
			if ch.interval.Num == 0 {
				ch.interval = iv
			}
		}
	}
	return ch, nil
}

// pickSize returns the size the board lists for pix that is closest in area to
// the request (a stepwise range is clamped to it); the request itself when the
// board lists none.
func pickSize(k kernel, fd int, pix, wantW, wantH uint32) (uint32, uint32) {
	bestW, bestH, bestDiff := wantW, wantH, int64(-1)
	want := int64(wantW) * int64(wantH)
	for i := uint32(0); i < 256; i++ {
		e := frmSizeEnum{Index: i, PixelFormat: pix}
		if err := k.Ioctl(fd, vidiocEnumFramesizes, unsafe.Pointer(&e)); err != nil {
			break
		}
		var w, h uint32
		if e.Type == frmSizeDiscrete {
			w, h = e.Union[0], e.Union[1]
		} else { // stepwise or continuous: {minW, maxW, stepW, minH, maxH, stepH}
			w = clampStep(wantW, e.Union[0], e.Union[1], e.Union[2])
			h = clampStep(wantH, e.Union[3], e.Union[4], e.Union[5])
		}
		diff := abs64(int64(w)*int64(h) - want)
		if bestDiff < 0 || diff < bestDiff {
			bestW, bestH, bestDiff = w, h, diff
		}
		if e.Type != frmSizeDiscrete {
			break // one range describes them all
		}
	}
	return bestW, bestH
}

func clampStep(v, lo, hi, step uint32) uint32 {
	v = min(max(v, lo), hi)
	if step > 1 {
		v = lo + (v-lo)/step*step
	}
	return v
}

func abs64(v int64) int64 {
	if v < 0 {
		return -v
	}
	return v
}

// pickInterval returns the fastest listed frame interval up to maxFPS at the
// chosen size (the slowest listed when all are faster).
func pickInterval(k kernel, fd int, ch choice, maxFPS int) (fract, bool) {
	var best fract
	bestFPS, found := 0.0, false
	slowest, slowestFPS := fract{}, 0.0
	limit := float64(maxFPS) + 0.01
	for i := uint32(0); i < 256; i++ {
		e := frmIvalEnum{Index: i, PixelFormat: ch.pix, Width: ch.width, Height: ch.height}
		if err := k.Ioctl(fd, vidiocEnumFrameintervs, unsafe.Pointer(&e)); err != nil {
			break
		}
		cands := []fract{{e.Union[0], e.Union[1]}}
		if e.Type != frmIvalDiscrete { // stepwise {min, max, step}: ask for maxFPS, clamped
			target := fract{1, uint32(maxFPS)}
			lo, hi := fract{e.Union[0], e.Union[1]}, fract{e.Union[2], e.Union[3]}
			switch {
			case lo.Den > 0 && float64(lo.Num)/float64(lo.Den) >= 1/float64(maxFPS):
				target = lo
			case hi.Den > 0 && float64(hi.Num)/float64(hi.Den) < 1/float64(maxFPS):
				target = hi
			}
			cands = []fract{target}
		}
		for _, c := range cands {
			if c.Num == 0 || c.Den == 0 {
				continue
			}
			fps := float64(c.Den) / float64(c.Num)
			if fps <= limit && fps > bestFPS {
				best, bestFPS, found = c, fps, true
			}
			if slowestFPS == 0 || fps < slowestFPS {
				slowest, slowestFPS = c, fps
			}
		}
		if e.Type != frmIvalDiscrete {
			break
		}
	}
	if !found && slowestFPS > 0 {
		return slowest, true
	}
	return best, found
}

// mapBuffers asks for MMAP buffers and maps each; the driver may grant fewer.
func mapBuffers(k kernel, fd int, path string, want int) ([][]byte, error) {
	r := requestBuffers{Count: uint32(want), Type: bufTypeVideoCapture, Memory: memoryMMAP}
	if err := k.Ioctl(fd, vidiocReqbufs, unsafe.Pointer(&r)); err != nil {
		return nil, openError(path, "request buffers of", err)
	}
	if r.Count < 2 {
		return nil, fmt.Errorf("%w: %s granted %d buffers, need at least 2", ErrUnavailable, path, r.Count)
	}
	var bufs [][]byte
	unmap := func() {
		for _, m := range bufs {
			k.Munmap(m)
		}
	}
	for i := range r.Count {
		b := buffer{Index: i, Type: bufTypeVideoCapture, Memory: memoryMMAP}
		if err := k.Ioctl(fd, vidiocQuerybuf, unsafe.Pointer(&b)); err != nil {
			unmap()
			return nil, openError(path, "query a buffer of", err)
		}
		m, err := k.Mmap(fd, int64(uint32(b.M)), int(b.Length))
		if err != nil {
			unmap()
			return nil, openError(path, "map a buffer of", err)
		}
		bufs = append(bufs, m)
	}
	return bufs, nil
}

// queue hands buffer index back to the driver. scratch is the caller's argument struct, reused so that the frame
// loop does not allocate one per call.
func queue(k kernel, fd int, scratch *buffer, index uint32) error {
	*scratch = buffer{Index: index, Type: bufTypeVideoCapture, Memory: memoryMMAP}
	return k.Ioctl(fd, vidiocQbuf, unsafe.Pointer(scratch))
}

// stream dequeues buffers until ctx ends or the device fails. Each good buffer is handed to the sink as it is in
// the driver's memory (the bytes unaltered, nothing copied here) and then queued back. A buffer with the ERROR
// flag or no data is dropped, and so is a frame the sink refuses; the JPEG is never repaired. The loop allocates
// nothing: the ioctl argument structs are made once, before it.
func stream(ctx context.Context, k kernel, fd int, path string, cfg Config, bufs [][]byte, ch choice, sink Sink) (frames, dropped uint64, err error) {
	b, next, qb := new(buffer), new(buffer), new(buffer)
	width, height := int(ch.width), int(ch.height)
	for {
		if err := ctx.Err(); err != nil {
			return frames, dropped, err
		}
		ready, err := k.Poll(fd, cfg.PollEvery)
		if err != nil {
			return frames, dropped, fmt.Errorf("v4l2 %s: %w", path, err)
		}
		if !ready {
			continue
		}
		*b = buffer{Type: bufTypeVideoCapture, Memory: memoryMMAP}
		if err := k.Ioctl(fd, vidiocDqbuf, unsafe.Pointer(b)); err != nil {
			if errors.Is(err, syscall.EAGAIN) {
				continue
			}
			return frames, dropped, fmt.Errorf("v4l2 %s: dequeue: %w", path, err)
		}
		// A reader that fell behind finds more buffers filled. The kernel hands
		// them out oldest first: keep the newest and give each older one straight
		// back to the driver, uncopied, counted as dropped.
		for {
			if int(b.Index) >= len(bufs) {
				return frames, dropped, fmt.Errorf("v4l2 %s: the driver returned buffer %d of %d", path, b.Index, len(bufs))
			}
			*next = buffer{Type: bufTypeVideoCapture, Memory: memoryMMAP}
			if err := k.Ioctl(fd, vidiocDqbuf, unsafe.Pointer(next)); err != nil {
				if errors.Is(err, syscall.EAGAIN) {
					break
				}
				return frames, dropped, fmt.Errorf("v4l2 %s: dequeue: %w", path, err)
			}
			if err := queue(k, fd, qb, b.Index); err != nil {
				return frames, dropped, fmt.Errorf("v4l2 %s: queue: %w", path, err)
			}
			dropped++
			b, next = next, b
		}
		// One clock pair, before any processing: the frame's stamp is the time the
		// driver captured its buffer when the driver says so (stampOf).
		wall, mono := clockNow()
		at, kernelStamp := stampOf(b.Timestamp, wall, mono)
		data := bufs[b.Index][:min(int(b.BytesUsed), len(bufs[b.Index]))]
		accepted := b.Flags&bufFlagError == 0 && len(data) > 0 && sink.Frame(data, width, height, at)
		if err := queue(k, fd, qb, b.Index); err != nil { // the sink is done with the buffer: give it back
			return frames, dropped, fmt.Errorf("v4l2 %s: queue: %w", path, err)
		}
		if !accepted {
			dropped++
			continue
		}
		if frames == 0 {
			source := "fallback (the wall clock when the reader had the buffer)"
			if kernelStamp {
				source = "kernel (the buffer's own capture time)"
			}
			cfg.Log.Info("v4l2 frames are stamped from", "device", path, "stamp", source)
		}
		frames++
	}
}

func joinFormats(fs []formatInfo) string {
	if len(fs) == 0 {
		return "no formats"
	}
	s := make([]string, len(fs))
	for i, f := range fs {
		s[i] = f.String()
	}
	return strings.Join(s, ", ")
}

func pixName(pix uint32) string {
	b := []byte{byte(pix), byte(pix >> 8), byte(pix >> 16), byte(pix >> 24)}
	for i, c := range b {
		if c < 0x20 || c > 0x7e {
			b[i] = '?'
		}
	}
	return string(b)
}

func cString(b []byte) string {
	if i := strings.IndexByte(string(b), 0); i >= 0 {
		b = b[:i]
	}
	return strings.TrimSpace(string(b))
}
