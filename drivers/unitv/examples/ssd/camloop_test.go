package main

import (
	"bytes"
	"errors"
	"io"
	"strconv"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/itohio/EasyRobot/x/vision/detect/nms"
)

var errFakeCamera = errors.New("fake camera: no frame")

// alignedBuf returns n bytes on a 4-byte boundary, as the camera's buffer is.
func alignedBuf(n int) []byte {
	b := make([]uint32, n/4+1)
	return unsafe.Slice((*byte)(unsafe.Pointer(&b[0])), n)
}

// fakeCamera fills each frame with bytes that depend on the call, and fails
// on the calls listed in failAt (1-based).
type fakeCamera struct {
	rows   int
	calls  int
	failAt map[int]bool
	last   []byte // a copy of the last good frame
}

func (c *fakeCamera) Capture(buf []byte) ([]byte, error) {
	c.calls++
	if c.failAt[c.calls] {
		return nil, errFakeCamera
	}
	f := buf[:inputChannels*inputSide*c.rows]
	for i := range f {
		f[i] = byte(i*31 + c.calls*7)
	}
	c.last = append(c.last[:0], f...)
	return f, nil
}

// fakeDetector returns the boxes of its table for the call (none beyond it)
// and checks the input it is given against the reference preparation of the
// camera's last frame.
type fakeDetector struct {
	t     *testing.T
	cam   *fakeCamera
	calls int
	boxes [][]nms.Box // per call, in order
	every []nms.Box   // after boxes: returned by every call
	err   error
	// unchecked skips the comparison with the reference preparation, which
	// allocates (for the allocation test).
	unchecked bool
}

func (d *fakeDetector) detect(in []int8) ([]nms.Box, error) {
	d.calls++
	if d.err != nil {
		return nil, d.err
	}
	if !d.unchecked {
		want := referencePrep(d.cam.last, d.cam.rows)
		for i := range want {
			if in[i] != want[i] {
				d.t.Fatalf("call %d: detector input byte %d = %d, want %d", d.calls, i, in[i], want[i])
			}
		}
	}
	if d.calls <= len(d.boxes) {
		return d.boxes[d.calls-1], nil
	}
	return d.every, nil
}

func newLoop(t *testing.T, rows int, cam *fakeCamera, det *fakeDetector, w io.Writer) *cameraLoop {
	t.Helper()
	cam.rows, det.t, det.cam = rows, t, cam
	return newCameraLoop(cam, det, w, rows, alignedBuf(inputChannels*inputSide*inputSide), make([]int8, inputSide*inputSide*inputChannels))
}

// fields returns the integer after each key of a log line.
func fields(t *testing.T, line string, keys ...string) []int {
	t.Helper()
	f := strings.Fields(line)
	out := make([]int, len(keys))
	for i, k := range keys {
		found := false
		for j := 0; j+1 < len(f); j++ {
			if f[j] == k {
				n, err := strconv.Atoi(f[j+1])
				if err != nil {
					t.Fatalf("line %q: %s %q is not a number", line, k, f[j+1])
				}
				out[i], found = n, true
				break
			}
		}
		if !found {
			t.Fatalf("line %q has no %q", line, k)
		}
	}
	return out
}

func lines(out *bytes.Buffer) []string {
	return strings.Split(strings.TrimSuffix(out.String(), "\r\n"), "\r\n")
}

// N frames in, N logged frames out, numbered 1..N, each with its stage
// times and the heap, and the detector saw each frame's prepared input.
func TestLoopLogsEveryFrameWithIncreasingSeq(t *testing.T) {
	var out bytes.Buffer
	cam, det := &fakeCamera{}, &fakeDetector{}
	l := newLoop(t, 192, cam, det, &out)
	l.summaryEvery = 0
	if err := l.run(5); err != nil {
		t.Fatal(err)
	}
	ls := lines(&out)
	if len(ls) != 5 || det.calls != 5 || cam.calls != 5 {
		t.Fatalf("%d log lines, %d detector calls, %d captures; want 5 each:\n%s", len(ls), det.calls, cam.calls, out.String())
	}
	for i, ln := range ls {
		if !strings.HasPrefix(ln, "ssd: cam ") {
			t.Errorf("line %d %q lacks the prefix", i, ln)
		}
		v := fields(t, ln, "cam", "capture_us", "prepare_us", "detect_us", "loop_us", "dets", "heap_inuse")
		if v[0] != i+1 || v[5] != 0 || v[6] <= 0 || v[4] < v[1]+v[2]+v[3] {
			t.Errorf("line %d %q: seq %d, dets %d, heap %d, loop %d vs stages %d", i, ln, v[0], v[5], v[6], v[4], v[1]+v[2]+v[3])
		}
	}
}

// Detections are logged with their frame, in the example's units.
func TestLoopLogsTheDetectionsOfItsFrame(t *testing.T) {
	var out bytes.Buffer
	cam := &fakeCamera{}
	det := &fakeDetector{boxes: [][]nms.Box{
		nil,
		{{X0: 0.1625, Y0: 0.0505, X1: 0.9612, Y1: 0.9287, Score: 0.7656, Class: 71, Index: 1266}, {X0: 0, Y0: 0.25, X1: 0.5, Y1: 1, Score: 0.5, Class: 0}},
	}}
	l := newLoop(t, 256, cam, det, &out)
	l.summaryEvery = 0
	if err := l.run(2); err != nil {
		t.Fatal(err)
	}
	log := out.String()
	for _, want := range []string{
		"ssd: cam det 2 class 71 score 0.7656 0.1625 0.0505 0.9612 0.9287\r\n",
		"ssd: cam det 2 class 0 score 0.5000 0.0000 0.2500 0.5000 1.0000\r\n",
	} {
		if !strings.Contains(log, want) {
			t.Errorf("log lacks %q:\n%s", want, log)
		}
	}
	if strings.Contains(log, "cam det 1 ") {
		t.Errorf("frame 1 had no detection:\n%s", log)
	}
	ls := lines(&out)
	if v := fields(t, ls[0], "dets"); v[0] != 0 {
		t.Errorf("frame 1 line %q", ls[0])
	}
	if v := fields(t, ls[1], "dets"); v[0] != 2 {
		t.Errorf("frame 2 line %q: want dets 2", ls[1])
	}
}

// A camera error is logged, no frame is numbered or run for it, and the
// loop carries on with the next capture.
func TestCameraErrorIsLoggedAndTheLoopContinues(t *testing.T) {
	var out bytes.Buffer
	cam, det := &fakeCamera{failAt: map[int]bool{3: true, 4: true}}, &fakeDetector{}
	l := newLoop(t, 256, cam, det, &out)
	l.summaryEvery = 0
	if err := l.run(4); err != nil {
		t.Fatalf("a camera error stopped the loop: %v", err)
	}
	if cam.calls != 6 || det.calls != 4 {
		t.Fatalf("%d captures, %d detector calls; want 6 and 4 (two failures)", cam.calls, det.calls)
	}
	log := out.String()
	if n := strings.Count(log, "ssd: cam error "+errFakeCamera.Error()+"\r\n"); n != 2 {
		t.Errorf("%d error lines, want 2:\n%s", n, log)
	}
	var seqs []int
	for _, ln := range lines(&out) {
		if strings.Contains(ln, "capture_us") {
			seqs = append(seqs, fields(t, ln, "cam")[0])
		}
	}
	if len(seqs) != 4 || seqs[0] != 1 || seqs[1] != 2 || seqs[2] != 3 || seqs[3] != 4 {
		t.Errorf("frame numbers %v, want 1 2 3 4", seqs)
	}
}

// A detector failure is the program's fault, not the camera's: it ends the
// loop with the error.
func TestDetectorErrorEndsTheLoop(t *testing.T) {
	boom := errors.New("kpu: boom")
	cam, det := &fakeCamera{}, &fakeDetector{err: boom}
	l := newLoop(t, 256, cam, det, io.Discard)
	if err := l.run(3); err != boom {
		t.Errorf("err %v, want the detector's", err)
	}
	if det.calls != 1 {
		t.Errorf("%d detector calls after its failure", det.calls)
	}
}

// Every summaryEvery frames the loop says how many it ran, how many
// captures failed and how long it took, wall clock, logging included.
func TestSummaryEveryNFrames(t *testing.T) {
	var out bytes.Buffer
	cam, det := &fakeCamera{failAt: map[int]bool{2: true}}, &fakeDetector{}
	l := newLoop(t, 256, cam, det, &out)
	l.summaryEvery = 3
	if err := l.run(6); err != nil {
		t.Fatal(err)
	}
	var sums []string
	for _, ln := range lines(&out) {
		if strings.Contains(ln, " summary ") {
			sums = append(sums, ln)
		}
	}
	if len(sums) != 2 {
		t.Fatalf("%d summary lines, want 2 (frames 3 and 6):\n%s", len(sums), out.String())
	}
	v := fields(t, sums[0], "frames", "errors", "wall_ms", "fps_x100")
	if v[0] != 3 || v[1] != 1 || v[2] < 0 {
		t.Errorf("first summary %q: want frames 3 errors 1", sums[0])
	}
	if v := fields(t, sums[1], "frames", "errors"); v[0] != 3 || v[1] != 0 {
		t.Errorf("second summary %q: want frames 3 errors 0 (counted since the first)", sums[1])
	}
}

// The snapshot hook sees the captured frame as the detector got it.
func TestSnapshotHookGetsTheFrame(t *testing.T) {
	cam, det := &fakeCamera{}, &fakeDetector{}
	l := newLoop(t, 192, cam, det, io.Discard)
	l.summaryEvery = 0
	var seqs []uint32
	var got []byte
	l.snapshot = func(seq uint32, planar []byte) {
		seqs = append(seqs, seq)
		got = append(got[:0], planar...)
	}
	if err := l.run(2); err != nil {
		t.Fatal(err)
	}
	if len(seqs) != 2 || seqs[0] != 1 || seqs[1] != 2 {
		t.Errorf("snapshot seqs %v", seqs)
	}
	if !bytes.Equal(got, cam.last) {
		t.Error("the snapshot is not the last captured frame")
	}
}

func TestLoopStepAllocatesNothing(t *testing.T) {
	cam := &fakeCamera{}
	det := &fakeDetector{unchecked: true, every: []nms.Box{{X1: 1, Y1: 1, Score: 0.9, Class: 3}, {X0: 0.25, X1: 0.75, Y1: 0.5, Score: 0.6, Class: 17}}}
	l := newLoop(t, 192, cam, det, io.Discard)
	l.summaryEvery = 2 // a summary line is written inside the measured runs
	if n := testing.AllocsPerRun(10, func() {
		if err := l.step(); err != nil {
			t.Fatal(err)
		}
	}); n != 0 {
		t.Errorf("%v allocations per frame", n)
	}
}

// sleepyCamera and sleepyDetector take a known time per call.
type sleepyCamera struct {
	*fakeCamera
	d time.Duration
}

func (c sleepyCamera) Capture(buf []byte) ([]byte, error) {
	time.Sleep(c.d)
	return c.fakeCamera.Capture(buf)
}

type sleepyDetector struct {
	*fakeDetector
	d time.Duration
}

func (s sleepyDetector) detect(in []int8) ([]nms.Box, error) {
	time.Sleep(s.d)
	return s.fakeDetector.detect(in)
}

// fakeClock is the loop's clock in a test: every reading moves it on by
// tick, and a stage moves it on by the time it takes, so the stage times the
// loop logs are known exactly whatever the load on the machine.
type fakeClock struct {
	cur  time.Time
	tick time.Duration
}

func (c *fakeClock) now() time.Time {
	c.cur = c.cur.Add(c.tick)
	return c.cur
}

func (c *fakeClock) advance(d time.Duration) { c.cur = c.cur.Add(d) }

// clockedCamera and clockedDetector take a known time per call, on the clock.
type clockedCamera struct {
	*fakeCamera
	clk *fakeClock
	d   time.Duration
}

func (c clockedCamera) Capture(buf []byte) ([]byte, error) {
	c.clk.advance(c.d)
	return c.fakeCamera.Capture(buf)
}

type clockedDetector struct {
	*fakeDetector
	clk *fakeClock
	d   time.Duration
}

func (s clockedDetector) detect(in []int8) ([]nms.Box, error) {
	s.clk.advance(s.d)
	return s.fakeDetector.detect(in)
}

// Each stage time is the time of its own stage: the capture's wait is not
// the detector's, the preparation is the time between them, and the loop time
// covers all three. The loop's clock is a fake one, so the times are exact.
func TestStageTimesAreThoseOfTheirStages(t *testing.T) {
	const capture, detect, tick = 4 * time.Millisecond, 8 * time.Millisecond, 250 * time.Microsecond
	var out bytes.Buffer
	cam, det := &fakeCamera{}, &fakeDetector{}
	l := newLoop(t, 192, cam, det, &out)
	l.summaryEvery = 0
	clk := &fakeClock{cur: time.Unix(0, 0), tick: tick}
	l.now = clk.now
	l.cam, l.det = clockedCamera{cam, clk, capture}, clockedDetector{det, clk, detect}
	if err := l.run(1); err != nil {
		t.Fatal(err)
	}
	// The clock is read at the start, after the capture, after the
	// preparation and after the detector: three ticks inside the frame, one
	// before each stage's end.
	v := fields(t, lines(&out)[0], "capture_us", "prepare_us", "detect_us", "loop_us")
	want := []int{
		int((capture + tick).Microseconds()),
		int(tick.Microseconds()),
		int((detect + tick).Microseconds()),
		int((capture + detect + 3*tick).Microseconds()),
	}
	for i, name := range []string{"capture_us", "prepare_us", "detect_us", "loop_us"} {
		if v[i] != want[i] {
			t.Errorf("%s %d, want %d", name, v[i], want[i])
		}
	}
}
