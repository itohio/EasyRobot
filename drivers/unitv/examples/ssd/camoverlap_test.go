package main

import (
	"bytes"
	"errors"
	"io"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/vision/detect/nms"
)

var (
	errFakeStart = errors.New("fake camera: cannot start")
	errFakeWait  = errors.New("fake camera: timeout")
)

// fakeHardware stands in for a capture engine that writes frames by itself:
// Start gives it a buffer, which it fills with garbage from then on (what
// reading a buffer being written looks like), and Wait completes the frame
// in it. Frame k has k*7 as its first byte.
type fakeHardware struct {
	t       *testing.T
	rows    int
	filling []byte // armed and not collected
	held    []byte // returned by the last Wait: the loop's until the next Wait
	frames  int    // frames completed
	last    []byte // content of the last completed frame
	calls   struct{ start, wait int }
	failAt  struct{ start, wait map[int]error } // by call number, 1-based
	events  []string
}

func (h *fakeHardware) Start(buf []byte) error {
	h.calls.start++
	if err := h.failAt.start[h.calls.start]; err != nil {
		return err
	}
	if h.filling != nil {
		h.t.Fatalf("Start %d while a capture is pending", h.calls.start)
	}
	if h.held != nil && &buf[0] == &h.held[0] {
		h.t.Fatalf("Start %d hands the camera the buffer the loop holds", h.calls.start)
	}
	h.filling = buf
	for i := range buf {
		buf[i] = 0xEE
	}
	h.events = append(h.events, "start")
	return nil
}

func (h *fakeHardware) Wait() ([]byte, error) {
	h.calls.wait++
	h.events = append(h.events, "wait")
	if err := h.failAt.wait[h.calls.wait]; err != nil {
		h.filling = nil // the capture is abandoned
		return nil, err
	}
	if h.filling == nil {
		h.t.Fatalf("Wait %d without a started capture", h.calls.wait)
	}
	h.frames++
	n := inputChannels * inputSide * h.rows
	f := h.filling[:n]
	for i := range f {
		f[i] = byte(i*31 + h.frames*7)
	}
	h.last = append(h.last[:0], f...)
	h.held, h.filling = h.filling, nil
	return f, nil
}

// hwDetector checks the input it is given against the reference preparation
// of the frame the hardware completed last, and notes its call.
type hwDetector struct {
	h     *fakeHardware
	calls int
	// unchecked skips the comparison, whose reference preparation allocates
	// (for the allocation test).
	unchecked bool
}

func (d *hwDetector) detect(in []int8) ([]nms.Box, error) {
	d.calls++
	d.h.events = append(d.h.events, "detect")
	if !d.unchecked {
		want := referencePrep(d.h.last, d.h.rows)
		for i := range want {
			if in[i] != want[i] {
				d.h.t.Fatalf("detect %d: input byte %d = %d, want %d: the frame was read after the camera took its buffer", d.calls, i, in[i], want[i])
			}
		}
	}
	return nil, nil
}

// runN steps the loop until n frames were run, with a bound so that a source
// that never delivers fails the test instead of hanging it.
func runN(t *testing.T, l *cameraLoop, n int) error {
	t.Helper()
	for i := 0; int(l.seq) < n; i++ {
		if i > 4*n+8 {
			t.Fatalf("only %d of %d frames after %d steps", l.seq, n, i)
		}
		if err := l.step(); err != nil {
			return err
		}
	}
	return nil
}

func overlapLoop(t *testing.T, rows int, h *fakeHardware, w io.Writer) (*cameraLoop, *hwDetector) {
	t.Helper()
	h.t, h.rows = t, rows
	n := inputChannels * inputSide * rows
	det := &hwDetector{h: h}
	src := newPipelined(h, alignedBuf(n), alignedBuf(n))
	l := newCameraLoop(src, det, w, rows, nil, make([]int8, inputSide*inputSide*inputChannels))
	l.summaryEvery = 0
	return l, det
}

// The camera is started on the next frame before the detector runs on this
// one, so the two overlap: after the first arm, each frame is waited for,
// then the next is started, then the detector runs.
func TestPipelinedStartsTheNextFrameBeforeTheDetectorRuns(t *testing.T) {
	h := &fakeHardware{}
	l, _ := overlapLoop(t, 192, h, io.Discard)
	if err := runN(t, l, 3); err != nil {
		t.Fatal(err)
	}
	got := strings.Join(h.events, " ")
	want := "start wait start detect wait start detect wait start detect"
	if got != want {
		t.Errorf("events\n got %s\nwant %s", got, want)
	}
}

// The detector and the snapshot hook always see the frame as the camera
// wrote it: the loop never reads the buffer the camera has been given. The
// fake scribbles over a buffer from its Start on, and the snapshot is taken
// when the next frame is already being written into the other buffer.
func TestPipelinedNeverReadsTheBufferBeingFilled(t *testing.T) {
	h := &fakeHardware{}
	l, det := overlapLoop(t, 256, h, io.Discard)
	var seen int
	l.snapshot = func(seq uint32, planar []byte) {
		seen++
		if !bytes.Equal(planar, h.last) {
			t.Errorf("snapshot of frame %d differs from the frame the camera completed", seq)
		}
		if h.filling == nil || &h.filling[0] == &planar[0] {
			t.Errorf("snapshot of frame %d: the camera is filling %v of the same buffer", seq, h.filling != nil)
		}
	}
	if err := runN(t, l, 6); err != nil {
		t.Fatal(err)
	}
	if seen != 6 || det.calls != 6 {
		t.Errorf("%d snapshots, %d detector calls; want 6 each", seen, det.calls)
	}
}

// Frames come in the order the camera made them, none twice, none skipped:
// the loop's frame n is the camera's frame n.
func TestPipelinedDropsNothingAndRepeatsNothing(t *testing.T) {
	var out bytes.Buffer
	h := &fakeHardware{}
	l, _ := overlapLoop(t, 192, h, &out)
	var tags []byte
	l.snapshot = func(seq uint32, planar []byte) { tags = append(tags, planar[0]) }
	if err := runN(t, l, 8); err != nil {
		t.Fatal(err)
	}
	for i := range 8 {
		if want := byte((i + 1) * 7); tags[i] != want {
			t.Errorf("frame %d came from camera frame tagged %d, want %d", i+1, tags[i], want)
		}
		v := fields(t, lines(&out)[i], "cam")
		if v[0] != i+1 {
			t.Errorf("log line %d has seq %d", i, v[0])
		}
	}
	if h.calls.start != 9 || h.calls.wait != 8 {
		t.Errorf("%d Starts and %d Waits for 8 frames; want 9 (one armed ahead) and 8", h.calls.start, h.calls.wait)
	}
}

func TestPipelinedStepAllocatesNothing(t *testing.T) {
	h := &fakeHardware{}
	l, det := overlapLoop(t, 192, h, io.Discard)
	det.unchecked = true
	if err := l.step(); err != nil {
		t.Fatal(err)
	}
	h.events = nil
	if n := testing.AllocsPerRun(50, func() {
		h.events = h.events[:0]
		if err := l.step(); err != nil {
			t.Fatal(err)
		}
	}); n != 0 {
		t.Errorf("%v allocations per frame, want 0", n)
	}
}

// A frame that does not come is logged like any capture error, the loop
// goes on, the camera is started again, and the frames after it are the
// camera's next ones.
func TestPipelinedWaitTimeoutIsLoggedAndTheCameraStartedAgain(t *testing.T) {
	var out bytes.Buffer
	h := &fakeHardware{}
	h.failAt.wait = map[int]error{3: errFakeWait}
	l, _ := overlapLoop(t, 192, h, &out)
	if err := runN(t, l, 5); err != nil {
		t.Fatal(err)
	}
	log := out.String()
	if strings.Count(log, "ssd: cam error "+errFakeWait.Error()) != 1 {
		t.Errorf("want one error line:\n%s", log)
	}
	for i := 1; i <= 5; i++ {
		if !strings.Contains(log, "ssd: cam "+string(rune('0'+i))+" capture_us") {
			t.Errorf("no frame %d in:\n%s", i, log)
		}
	}
}

// The camera refusing to start is returned for the loop to log, whether it
// happens on the first arm or on the re-arm after a good frame; the next
// capture tries again.
func TestPipelinedStartErrorsAreLoggedAndRetried(t *testing.T) {
	var out bytes.Buffer
	h := &fakeHardware{}
	h.failAt.start = map[int]error{1: errFakeStart, 3: errFakeStart}
	l, _ := overlapLoop(t, 192, h, &out)
	if err := runN(t, l, 3); err != nil {
		t.Fatal(err)
	}
	log := out.String()
	if n := strings.Count(log, "ssd: cam error "+errFakeStart.Error()); n != 2 {
		t.Errorf("%d start error lines, want 2:\n%s", n, log)
	}
	if !strings.Contains(log, "ssd: cam 3 capture_us") || strings.Contains(log, "ssd: cam 4 ") {
		t.Errorf("want frames 1..3:\n%s", log)
	}
}
