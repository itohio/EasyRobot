package v4l2

import (
	"bytes"
	"context"
	"errors"
	"image"
	"image/color"
	"image/jpeg"
	"log/slog"
	"runtime"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"
	"unsafe"

	"github.com/itohio/EasyRobot/x/devices"
)

// fakeBuf is one buffer the fake driver hands out at the next DQBUF.
type fakeBuf struct {
	data  []byte
	flags uint32
	ts    timeval // the buffer's kernel time
	err   error   // DQBUF fails with it instead
}

type fakeFormat struct {
	pix  uint32
	desc string
}

// fakeKernel is an in-memory V4L2 driver: it decodes the same structs by ioctl
// number and serves buffers the test makes, so no camera is needed.
type fakeKernel struct {
	mu sync.Mutex

	card    string
	formats []fakeFormat
	sizes   map[uint32][][2]uint32 // by fourcc, discrete
	ivals   map[[3]uint32][]fract  // by fourcc, width, height
	openErr error
	failOn  map[uintptr]error

	in      chan fakeBuf
	pending *fakeBuf
	mapped  [][]byte
	queued  []uint32

	fmtSet pixFormat
	parm   fract
	// sfmtGrants, when set, is the size S_FMT leaves in the format instead of the one asked for (a driver rounds).
	sfmtGrants *[2]uint32
	// poisonLen, when set, limits how much of a requeued buffer is overwritten (the whole buffer by default); a
	// timing test sets it so that the fake's own work stays out of what it measures.
	poisonLen int
	streaming bool
	streamOff bool
	closed    bool
	unmapped  int
}

func newFake(formats ...fakeFormat) *fakeKernel {
	return &fakeKernel{
		card: "Fake UVC dongle", formats: formats, in: make(chan fakeBuf),
		sizes: map[uint32][][2]uint32{}, ivals: map[[3]uint32][]fract{}, failOn: map[uintptr]error{},
	}
}

var (
	fmtYUYV = fakeFormat{fourcc('Y', 'U', 'Y', 'V'), "YUYV 4:2:2"}
	fmtNV12 = fakeFormat{fourcc('N', 'V', '1', '2'), "Y/UV 4:2:0"}
	fmtMJPG = fakeFormat{pixMJPEG, "Motion-JPEG"}
	fmtJPEG = fakeFormat{pixJPEG, "JFIF JPEG"}
)

const fakeBufSize = 1 << 20 // room for the latency tests' 50-100 KB frames

func (f *fakeKernel) Open(string) (int, error) {
	if f.openErr != nil {
		return -1, f.openErr
	}
	return 3, nil
}

func (f *fakeKernel) Close(int) error {
	f.mu.Lock()
	f.closed = true
	f.mu.Unlock()
	return nil
}

func (f *fakeKernel) Ioctl(_ int, req uintptr, arg unsafe.Pointer) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.failOn[req]; err != nil {
		return err
	}
	switch req {
	case vidiocQuerycap:
		c := (*capability)(arg)
		copy(c.Card[:], f.card)
		c.Capabilities = capDeviceCaps | capVideoCapture | capStreaming
		c.DeviceCaps = capVideoCapture | capStreaming
	case vidiocEnumFmt:
		d := (*fmtDesc)(arg)
		if int(d.Index) >= len(f.formats) {
			return syscall.EINVAL
		}
		d.PixelFormat = f.formats[d.Index].pix
		copy(d.Description[:], f.formats[d.Index].desc)
	case vidiocEnumFramesizes:
		e := (*frmSizeEnum)(arg)
		list := f.sizes[e.PixelFormat]
		if int(e.Index) >= len(list) {
			return syscall.EINVAL
		}
		e.Type, e.Union[0], e.Union[1] = frmSizeDiscrete, list[e.Index][0], list[e.Index][1]
	case vidiocEnumFrameintervs:
		e := (*frmIvalEnum)(arg)
		list := f.ivals[[3]uint32{e.PixelFormat, e.Width, e.Height}]
		if int(e.Index) >= len(list) {
			return syscall.EINVAL
		}
		e.Type, e.Union[0], e.Union[1] = frmIvalDiscrete, list[e.Index].Num, list[e.Index].Den
	case vidiocSFmt:
		f.fmtSet = (*format)(arg).Pix
		if f.sfmtGrants != nil {
			(*format)(arg).Pix.Width, (*format)(arg).Pix.Height = f.sfmtGrants[0], f.sfmtGrants[1]
		}
	case vidiocSParm:
		f.parm = (*streamParm)(arg).Capture.TimePerFrame
	case vidiocReqbufs:
		r := (*requestBuffers)(arg)
		f.mapped = make([][]byte, r.Count)
		for i := range f.mapped {
			f.mapped[i] = make([]byte, fakeBufSize)
		}
	case vidiocQuerybuf:
		b := (*buffer)(arg)
		b.Length, b.M = fakeBufSize, uint64(b.Index)*fakeBufSize
	case vidiocQbuf:
		b := (*buffer)(arg)
		poison := f.mapped[b.Index] // the driver may reuse the buffer at once
		if f.poisonLen > 0 {
			poison = poison[:min(f.poisonLen, len(poison))]
		}
		for i := range poison {
			poison[i] = 0xAA
		}
		f.queued = append(f.queued, b.Index)
	case vidiocDqbuf:
		b := (*buffer)(arg)
		if f.pending == nil || len(f.queued) == 0 {
			return syscall.EAGAIN
		}
		p := f.pending
		f.pending = nil
		if p.err != nil {
			return p.err
		}
		idx := f.queued[0]
		f.queued = f.queued[1:]
		copy(f.mapped[idx], p.data)
		b.Index, b.BytesUsed, b.Flags, b.Timestamp = idx, uint32(len(p.data)), p.flags, p.ts
	case vidiocStreamon:
		f.streaming = true
	case vidiocStreamoff:
		f.streamOff = true
	default:
		return syscall.ENOTTY
	}
	return nil
}

func (f *fakeKernel) Mmap(_ int, offset int64, length int) ([]byte, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.mapped[offset/fakeBufSize][:length], nil
}

func (f *fakeKernel) Munmap([]byte) error {
	f.mu.Lock()
	f.unmapped++
	f.mu.Unlock()
	return nil
}

func (f *fakeKernel) Poll(_ int, timeout time.Duration) (bool, error) {
	f.mu.Lock()
	have := f.pending != nil
	f.mu.Unlock()
	if have {
		return true, nil
	}
	select {
	case b := <-f.in:
		f.mu.Lock()
		f.pending = &b
		f.mu.Unlock()
		return true, nil
	case <-time.After(timeout):
		return false, nil
	}
}

func (f *fakeKernel) state(read func()) {
	f.mu.Lock()
	defer f.mu.Unlock()
	read()
}

func (f *fakeKernel) waitStreaming(t *testing.T) {
	t.Helper()
	for deadline := time.Now().Add(3 * time.Second); time.Now().Before(deadline); time.Sleep(time.Millisecond) {
		on := false
		f.state(func() { on = f.streaming })
		if on {
			return
		}
	}
	t.Fatal("the reader never started streaming")
}

// logBuf is a goroutine-safe log sink.
type logBuf struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (l *logBuf) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.b.Write(p)
}

func (l *logBuf) String() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.b.String()
}

// gotFrame is what a testSink received: the sink copies the data, which is valid only during the call.
type gotFrame struct {
	data []byte
	w, h int
	at   int64
	n    int // 1-based number of the call
}

// testSink is a Sink that copies each frame and hands it to the test. reject, when set, decides which
// frames it refuses (returns false for).
type testSink struct {
	mu     sync.Mutex
	calls  int
	reject func(call int, jpeg []byte) bool
	C      chan gotFrame
}

func newTestSink() *testSink { return &testSink{C: make(chan gotFrame, 16)} }

func (s *testSink) Frame(jpeg []byte, w, h int, at int64) bool {
	s.mu.Lock()
	s.calls++
	n := s.calls
	reject := s.reject
	s.mu.Unlock()
	if reject != nil && reject(n, jpeg) {
		return false
	}
	s.C <- gotFrame{data: append([]byte(nil), jpeg...), w: w, h: h, at: at, n: n}
	return true
}

// session is one reader run on a fake kernel.
type session struct {
	fk     *fakeKernel
	sink   *testSink
	cancel context.CancelFunc
	done   chan error
	log    *logBuf
}

func startReader(t *testing.T, fk *fakeKernel) *session {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	s := &session{fk: fk, sink: newTestSink(), cancel: cancel, done: make(chan error, 1), log: &logBuf{}}
	cfg := Config{Log: slog.New(slog.NewTextHandler(s.log, nil))}
	go func() { s.done <- run(ctx, fk, "/dev/v4l/by-path/fake", cfg, s.sink) }()
	return s
}

func (s *session) wait(t *testing.T) error {
	t.Helper()
	select {
	case err := <-s.done:
		return err
	case <-time.After(3 * time.Second):
		t.Fatal("the reader did not return")
		return nil
	}
}

// frame sends data as the next dequeued buffer and returns what the sink received.
func (s *session) frame(t *testing.T, b fakeBuf) gotFrame {
	t.Helper()
	select {
	case s.fk.in <- b:
	case <-time.After(3 * time.Second):
		t.Fatal("the reader did not poll")
	}
	select {
	case f := <-s.sink.C:
		return f
	case <-time.After(3 * time.Second):
		t.Fatal("no frame was delivered")
		return gotFrame{}
	}
}

// jpegOf makes a small complete JPEG; seed makes frames differ.
func jpegOf(t *testing.T, seed int) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, 64, 48))
	for y := range 48 {
		for x := range 64 {
			img.Set(x, y, color.RGBA{uint8(x*4 + seed), uint8(y*5 + seed*3), uint8(seed * 40), 255})
		}
	}
	var b bytes.Buffer
	if err := jpeg.Encode(&b, img, &jpeg.Options{Quality: 80}); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func discrete(f *fakeKernel, pix uint32, sizes ...[2]uint32) {
	f.sizes[pix] = sizes
}

func TestReaderChoosesMJPEGSizeAndRate(t *testing.T) {
	fk := newFake(fmtYUYV, fmtMJPG)
	discrete(fk, pixMJPEG, [2]uint32{1920, 1080}, [2]uint32{1280, 720}, [2]uint32{720, 480}, [2]uint32{640, 480})
	fk.ivals[[3]uint32{pixMJPEG, 720, 480}] = []fract{{1, 60}, {1, 30}, {1, 25}}
	s := startReader(t, fk)
	fk.waitStreaming(t)
	s.cancel()
	if err := s.wait(t); !errors.Is(err, context.Canceled) {
		t.Fatalf("run = %v, want context.Canceled", err)
	}
	fk.state(func() {
		if fk.fmtSet.PixelFormat != pixMJPEG || fk.fmtSet.Width != 720 || fk.fmtSet.Height != 480 {
			t.Errorf("S_FMT = %+v, want MJPG 720x480 (the listed size closest to 720x576)", fk.fmtSet)
		}
		if fk.parm != (fract{1, 30}) {
			t.Errorf("S_PARM interval = %v, want 1/30 (the fastest up to 30 fps)", fk.parm)
		}
		if !fk.streamOff || !fk.closed || fk.unmapped != len(fk.mapped) || len(fk.mapped) != 4 {
			t.Errorf("cleanup: streamoff %v closed %v unmapped %d of %d buffers", fk.streamOff, fk.closed, fk.unmapped, len(fk.mapped))
		}
	})
	if got := s.log.String(); !strings.Contains(got, "format=MJPG") || !strings.Contains(got, "width=720") {
		t.Errorf("start line missing the chosen format and size:\n%s", got)
	}
}

func TestReaderTakesJPEGWhenNoMJPEGAndSaysSo(t *testing.T) {
	fk := newFake(fmtYUYV, fmtJPEG)
	discrete(fk, pixJPEG, [2]uint32{720, 576})
	s := startReader(t, fk)
	fk.waitStreaming(t)
	s.cancel()
	s.wait(t)
	fk.state(func() {
		if fk.fmtSet.PixelFormat != pixJPEG {
			t.Errorf("S_FMT pixelformat = %#x, want JPEG", fk.fmtSet.PixelFormat)
		}
	})
	if got := s.log.String(); !strings.Contains(got, "format=JPEG") {
		t.Errorf("start line does not name JPEG:\n%s", got)
	}
}

func TestReaderRefusesABoardWithoutMJPEGOrJPEG(t *testing.T) {
	fk := newFake(fmtYUYV, fmtNV12)
	s := startReader(t, fk)
	err := s.wait(t)
	if !errors.Is(err, ErrUnavailable) {
		t.Fatalf("err = %v, want ErrUnavailable", err)
	}
	if !errors.Is(err, devices.ErrInvalidState) {
		t.Fatalf("err = %v, want it to wrap devices.ErrInvalidState", err)
	}
	for _, want := range []string{"Fake UVC dongle", "YUYV", "NV12", "nothing is transcoded"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("refusal %q does not name %q", err, want)
		}
	}
	fk.state(func() {
		if len(fk.mapped) != 0 || fk.streaming || !fk.closed {
			t.Errorf("a refused board was set up: mapped %d streaming %v closed %v", len(fk.mapped), fk.streaming, fk.closed)
		}
	})
}

func TestReaderReportsABusyDeviceAndClosesIt(t *testing.T) {
	fk := newFake(fmtMJPG)
	fk.failOn[vidiocSFmt] = syscall.EBUSY
	s := startReader(t, fk)
	err := s.wait(t)
	if err == nil || !strings.Contains(err.Error(), "busy") || !errors.Is(err, ErrUnavailable) {
		t.Fatalf("err = %v, want a busy device error wrapping ErrUnavailable", err)
	}
	fk.state(func() {
		if !fk.closed {
			t.Error("the device was not closed")
		}
	})
}

func TestReaderEndsWhenTheDeviceVanishes(t *testing.T) {
	fk := newFake(fmtMJPG)
	s := startReader(t, fk)
	fk.waitStreaming(t)
	s.frame(t, fakeBuf{data: jpegOf(t, 1)})
	select {
	case fk.in <- fakeBuf{err: syscall.ENODEV}:
	case <-time.After(3 * time.Second):
		t.Fatal("the reader did not poll")
	}
	if err := s.wait(t); !errors.Is(err, syscall.ENODEV) {
		t.Fatalf("err = %v, want ENODEV", err)
	}
	fk.state(func() {
		if !fk.streamOff || !fk.closed || fk.unmapped != 4 {
			t.Errorf("cleanup after unplug: streamoff %v closed %v unmapped %d", fk.streamOff, fk.closed, fk.unmapped)
		}
	})
}

// Every delivered frame is its buffer byte for byte. A buffer with the ERROR flag and an empty one are dropped
// by the reader (it holds no JPEG code); a frame the sink refuses is dropped too, and counted.
func TestReaderDeliversBuffersUnalteredAndDropsBadOnes(t *testing.T) {
	fk := newFake(fmtMJPG)
	s := startReader(t, fk)
	s.sink.reject = func(_ int, jpeg []byte) bool { return bytes.HasPrefix(jpeg, []byte("not a jpeg")) }
	fk.waitStreaming(t)
	good1, good2 := jpegOf(t, 1), jpegOf(t, 2)

	f1 := s.frame(t, fakeBuf{data: good1})
	if !bytes.Equal(f1.data, good1) || f1.n != 1 {
		t.Errorf("frame 1: equal %v call %d", bytes.Equal(f1.data, good1), f1.n)
	}

	for _, bad := range []fakeBuf{
		{data: good2, flags: bufFlagError},
		{data: nil},
		{data: []byte("not a jpeg at all")}, // reaches the sink, which refuses it
	} {
		select {
		case fk.in <- bad:
		case <-time.After(3 * time.Second):
			t.Fatal("the reader did not poll")
		}
	}
	f2 := s.frame(t, fakeBuf{data: good2})
	if !bytes.Equal(f2.data, good2) {
		t.Error("frame 2 differs from its buffer")
	}
	// Calls: frame 1, the refused one, frame 2. The ERROR-flag and empty buffers never reach the sink.
	if f2.n != 3 {
		t.Errorf("frame 2 was the sink's call %d, want 3: a flagged or empty buffer reached the sink, or the refused one did not", f2.n)
	}
	s.cancel()
	s.wait(t)
	if text := s.log.String(); !strings.Contains(text, "frames=2") || !strings.Contains(text, "dropped=3") {
		t.Errorf("stop line does not say frames=2 dropped=3 (error flag, empty, refused):\n%s", text)
	}
}

// The size a frame carries is the size S_FMT left in the format, not the one asked for and not one read from the
// JPEG: a driver rounds the request (here 720x576 asked, 704x568 granted, listed 720x576).
func TestReaderFramesCarryTheNegotiatedSize(t *testing.T) {
	fk := newFake(fmtMJPG)
	discrete(fk, pixMJPEG, [2]uint32{720, 576})
	fk.sfmtGrants = &[2]uint32{704, 568}
	s := startReader(t, fk)
	fk.waitStreaming(t)
	f := s.frame(t, fakeBuf{data: jpegOf(t, 1)}) // the test JPEG is 64x48: the reader must not read that
	if f.w != 704 || f.h != 568 {
		t.Errorf("frame size = %dx%d, want 704x568 (what S_FMT granted)", f.w, f.h)
	}
	s.cancel()
	s.wait(t)
	if got := s.log.String(); !strings.Contains(got, "width=704") || !strings.Contains(got, "height=568") {
		t.Errorf("start line does not name the granted size:\n%s", got)
	}
}

func TestReaderStopsWithinThreeHundredMilliseconds(t *testing.T) {
	fk := newFake(fmtMJPG)
	s := startReader(t, fk)
	fk.waitStreaming(t)
	time.Sleep(20 * time.Millisecond) // inside a poll
	start := time.Now()
	s.cancel()
	s.wait(t)
	if d := time.Since(start); d > 300*time.Millisecond {
		t.Errorf("stop took %v, want under 300ms", d)
	}
}

// burstKernel is the fake with several filled buffers ready at once (a reader
// that fell behind): DQBUF hands them out oldest first, like the kernel's FIFO.
type burstKernel struct {
	*fakeKernel
	bmu   sync.Mutex
	ready []fakeBuf
}

func (k *burstKernel) Poll(fd int, timeout time.Duration) (bool, error) {
	k.bmu.Lock()
	n := len(k.ready)
	k.bmu.Unlock()
	if n > 0 {
		return true, nil
	}
	return k.fakeKernel.Poll(fd, timeout)
}

func (k *burstKernel) Ioctl(fd int, req uintptr, arg unsafe.Pointer) error {
	if req != vidiocDqbuf {
		return k.fakeKernel.Ioctl(fd, req, arg)
	}
	k.bmu.Lock()
	if len(k.ready) == 0 {
		k.bmu.Unlock()
		return k.fakeKernel.Ioctl(fd, req, arg)
	}
	p := k.ready[0]
	k.ready = k.ready[1:]
	k.bmu.Unlock()
	k.fakeKernel.mu.Lock()
	defer k.fakeKernel.mu.Unlock()
	idx := k.fakeKernel.queued[0]
	k.fakeKernel.queued = k.fakeKernel.queued[1:]
	copy(k.fakeKernel.mapped[idx], p.data)
	b := (*buffer)(arg)
	b.Index, b.BytesUsed, b.Flags, b.Timestamp = idx, uint32(len(p.data)), p.flags, p.ts
	return nil
}

// With 3 filled buffers ready the reader publishes the newest and gives the
// other two back to the driver uncopied, counting them as dropped: a reader that
// fell behind catches up at once instead of serving frames up to 3 intervals old.
func TestReaderPublishesTheNewestOfAFilledQueue(t *testing.T) {
	frames := [][]byte{jpegOf(t, 1), jpegOf(t, 2), jpegOf(t, 3)}
	setClock(t, int64(100*time.Second), int64(10*time.Second))
	bk := &burstKernel{fakeKernel: newFake(fmtMJPG)}
	for i, f := range frames {
		bk.ready = append(bk.ready, fakeBuf{data: f, ts: tv(int64(i+1), 0)})
	}
	sink := newTestSink()
	logs := &logBuf{}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() {
		done <- run(ctx, bk, "/dev/v4l/by-path/fake", Config{Log: slog.New(slog.NewTextHandler(logs, nil))}, sink)
	}()

	var got []gotFrame
	for quiet := false; !quiet; {
		select {
		case f := <-sink.C:
			got = append(got, f)
		case <-time.After(300 * time.Millisecond):
			quiet = true
		}
	}
	cancel()
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("the reader did not return")
	}
	if len(got) != 1 || !bytes.Equal(got[0].data, frames[2]) {
		t.Fatalf("delivered %d frames; want only the newest (frame 3)", len(got))
	}
	if want := int64(93 * time.Second); got[0].at != want { // the newest buffer's own time (3 s), 7 s before the reading
		t.Errorf("at = %d, want %d: the delivered frame must carry its own buffer's time, not an older one's", got[0].at, want)
	}
	if text := logs.String(); !strings.Contains(text, "frames=1") || !strings.Contains(text, "dropped=2") {
		t.Errorf("stop line does not say frames=1 dropped=2:\n%s", text)
	}
	bk.fakeKernel.state(func() {
		if len(bk.fakeKernel.queued) != len(bk.fakeKernel.mapped) {
			t.Errorf("%d of %d buffers are back with the driver", len(bk.fakeKernel.queued), len(bk.fakeKernel.mapped))
		}
	})
}

// setClock replaces the reader's clock pair for the test: every frame is
// stamped against this wall and monotonic reading. The caller ends its reader
// before the test returns.
func setClock(t *testing.T, wall, mono int64) {
	t.Helper()
	old := clockNow
	clockNow = func() (int64, int64) { return wall, mono }
	t.Cleanup(func() { clockNow = old })
}

func tv(sec, usec int64) timeval { return timeval{Sec: sec, Usec: usec} }

// A frame is stamped with its buffer's kernel time, moved onto the wall clock by
// the clock pair; a zero time, or one after the monotonic reading (a realtime
// stamp), falls back to the wall reading. Exact values: no assertion on elapsed time.
func TestReaderStampsFramesFromTheBuffersKernelTime(t *testing.T) {
	const s = int64(time.Second)
	const wall, mono = 1000 * s, 500 * s
	for _, c := range []struct {
		name   string
		ts     timeval
		want   int64
		source string
	}{
		{"kernel time 0.1 s before the reading", tv(499, 900_000), wall - s/10, `stamp="kernel`},
		{"kernel time equal to the reading", tv(500, 0), wall, `stamp="kernel`},
		{"kernel time long before the reading", tv(100, 250_000), wall - 399*s - 750*int64(time.Millisecond), `stamp="kernel`},
		{"no kernel time", tv(0, 0), wall, `stamp="fallback`},
		{"kernel time after the reading (a realtime stamp)", tv(1_700_000_000, 0), wall, `stamp="fallback`},
		{"kernel time 1 µs after the reading", tv(500, 1), wall, `stamp="fallback`},
	} {
		t.Run(c.name, func(t *testing.T) {
			setClock(t, wall, mono)
			fk := newFake(fmtMJPG)
			sn := startReader(t, fk)
			fk.waitStreaming(t)
			f := sn.frame(t, fakeBuf{data: jpegOf(t, 1), ts: c.ts})
			if f.at != c.want {
				t.Errorf("at = %d, want %d (%+d ns)", f.at, c.want, f.at-c.want)
			}
			sn.frame(t, fakeBuf{data: jpegOf(t, 2), ts: c.ts})
			sn.cancel()
			sn.wait(t)
			text := sn.log.String()
			if strings.Count(text, "v4l2 frames are stamped from") != 1 || !strings.Contains(text, c.source) {
				t.Errorf("want one line naming the stamp source (%s):\n%s", c.source, text)
			}
		})
	}
}

// loopKernel serves the same filled buffers forever, with no allocation of its own: Poll is always ready, DQBUF hands
// out the next buffer and then reports EAGAIN, QBUF does nothing. It measures the reader's frame loop alone.
type loopKernel struct {
	bufs   [][]byte
	next   int
	served bool // a buffer was handed out since the last EAGAIN
}

func (k *loopKernel) Open(string) (int, error)              { return 3, nil }
func (k *loopKernel) Close(int) error                       { return nil }
func (k *loopKernel) Mmap(int, int64, int) ([]byte, error)  { return nil, nil }
func (k *loopKernel) Munmap([]byte) error                   { return nil }
func (k *loopKernel) Poll(int, time.Duration) (bool, error) { return true, nil }
func (k *loopKernel) Ioctl(_ int, req uintptr, arg unsafe.Pointer) error {
	switch req {
	case vidiocDqbuf:
		if k.served {
			k.served = false
			return syscall.EAGAIN
		}
		k.served = true
		b := (*buffer)(arg)
		b.Index = uint32(k.next % len(k.bufs))
		b.BytesUsed = uint32(len(k.bufs[b.Index]))
		k.next++
	}
	return nil
}

// countSink counts frames and ends the run after limit.
type countSink struct {
	n, limit int
	cancel   context.CancelFunc
}

func (s *countSink) Frame([]byte, int, int, int64) bool {
	s.n++
	if s.n == s.limit {
		s.cancel()
	}
	return true
}

// The steady-state frame loop allocates nothing of its own: the reader's per-frame ioctl arguments are not
// heap-allocated. The sink here allocates nothing either, so any allocation is the reader's.
func TestStreamLoopAllocatesNothingPerFrame(t *testing.T) {
	const frames = 5000
	bufs := make([][]byte, 4)
	for i := range bufs {
		bufs[i] = jpegOf(t, i+1)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	sink := &countSink{limit: frames, cancel: cancel}
	cfg := Config{Log: slog.New(slog.DiscardHandler)}
	cfg.defaults()
	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	_, _, err := stream(ctx, &loopKernel{bufs: bufs}, 3, "/dev/fake", cfg, bufs, choice{pix: pixMJPEG, width: 64, height: 48}, sink)
	runtime.ReadMemStats(&after)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("stream = %v, want context.Canceled", err)
	}
	if sink.n != frames {
		t.Fatalf("%d frames delivered, want %d", sink.n, frames)
	}
	// A handful of allocations are allowed for the one log line at the first frame; per frame it must be zero.
	if got := after.Mallocs - before.Mallocs; got > 64 {
		t.Fatalf("%d allocations over %d frames (%.2f per frame), want none per frame", got, frames, float64(got)/frames)
	}
}
