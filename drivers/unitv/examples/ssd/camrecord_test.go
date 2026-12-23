package main

import (
	"bytes"
	"errors"
	"io"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/devices/camera/frame"
	"github.com/itohio/EasyRobot/x/vision/detect/nms"
)

var errSink = errors.New("record sink: link down")

// fakeSink keeps what the loop sends (when keep is set), takes delay per
// record on the clock clk (which a non-zero delay needs) and fails with err
// when set.
type fakeSink struct {
	calls  int
	keep   bool
	clk    *fakeClock
	delay  time.Duration
	err    error
	seqs   []uint32
	labels []uint16
	dets   [][]frame.Detection
	times  []frame.StageTimes
}

func (s *fakeSink) SendRecord(seq uint32, labelSet uint16, dets []frame.Detection, t frame.StageTimes) error {
	s.calls++
	if s.delay > 0 {
		s.clk.advance(s.delay)
	}
	if s.err != nil {
		return s.err
	}
	if s.keep {
		s.seqs = append(s.seqs, seq)
		s.labels = append(s.labels, labelSet)
		s.dets = append(s.dets, append([]frame.Detection(nil), dets...))
		s.times = append(s.times, t)
	}
	return nil
}

// Each frame sends one record, numbered like its frame line, with the
// SSD's label set, the frame's detections and the stage times its frame
// line logs.
func TestLoopSendsOneRecordPerFrame(t *testing.T) {
	var out bytes.Buffer
	cam := &fakeCamera{}
	det := &fakeDetector{boxes: [][]nms.Box{
		{{X0: 0.25, Y0: 0.5, X1: 0.75, Y1: 1, Score: 0.5, Class: 3}},
		nil,
		{{X0: 0, Y0: 0, X1: 0.5, Y1: 0.5, Score: 0.9, Class: 71}, {X0: 0.5, Y0: 0.5, X1: 1, Y1: 1, Score: 0.6, Class: 2}},
	}}
	l := newLoop(t, 256, cam, det, &out)
	l.summaryEvery = 0
	clk := &fakeClock{cur: time.Unix(0, 0), tick: 100 * time.Microsecond}
	l.now = clk.now
	l.cam, l.det = clockedCamera{cam, clk, 2 * time.Millisecond}, clockedDetector{det, clk, 3 * time.Millisecond}
	sink := &fakeSink{keep: true}
	l.records = sink
	if err := l.run(3); err != nil {
		t.Fatal(err)
	}
	if sink.calls != 3 {
		t.Fatalf("%d records for 3 frames", sink.calls)
	}
	wantN := []int{1, 0, 2}
	logged := lines(&out)
	for i := range 3 {
		if sink.seqs[i] != uint32(i+1) || sink.labels[i] != frame.LabelsCOCO90 || len(sink.dets[i]) != wantN[i] {
			t.Errorf("record %d: seq %d labels %d %d dets, want seq %d, labels %d, %d dets", i, sink.seqs[i], sink.labels[i], len(sink.dets[i]), i+1, frame.LabelsCOCO90, wantN[i])
		}
		v := fields(t, logged[frameLine(logged, i+1)], "capture_us", "prepare_us", "detect_us")
		tm := sink.times[i]
		if int(tm.Capture) != v[0] || int(tm.Letterbox) != v[1] || int(tm.Detect) != v[2] {
			t.Errorf("record %d times %+v, its frame line says capture %d prepare %d detect %d", i, tm, v[0], v[1], v[2])
		}
		if tm.Capture < 2000 || tm.Detect < 3000 {
			t.Errorf("record %d times %+v: want the stages' own times", i, tm)
		}
	}
	if d := sink.dets[2]; d[0].Class != 71 || d[0].X1 != 128 || d[1].X0 != 128 || d[1].Y1 != 256 {
		t.Errorf("record 3 detections %+v", d)
	}
}

// frameLine returns the index of frame seq's frame line in ls.
func frameLine(ls []string, seq int) int {
	for i, l := range ls {
		if strings.HasPrefix(l, "ssd: cam "+strconv.Itoa(seq)+" capture_us") {
			return i
		}
	}
	return -1
}

// A record's send time is what the previous frame's log and record took to
// write: 0 for the first frame.
func TestRecordSendTimeIsThePreviousFrames(t *testing.T) {
	const delay, tick = 4 * time.Millisecond, 250 * time.Microsecond
	cam, det := &fakeCamera{}, &fakeDetector{}
	l := newLoop(t, 256, cam, det, io.Discard)
	l.summaryEvery = 0
	clk := &fakeClock{cur: time.Unix(0, 0), tick: tick}
	l.now = clk.now
	sink := &fakeSink{keep: true, clk: clk, delay: delay}
	l.records = sink
	if err := l.run(3); err != nil {
		t.Fatal(err)
	}
	if len(sink.times) != 3 {
		t.Fatalf("%d records for 3 frames", len(sink.times))
	}
	if s := sink.times[0].Send; s != 0 {
		t.Errorf("frame 1 send %d µs, want 0", s)
	}
	for i := 1; i < 3; i++ {
		// The sink's delay and the clock's reading that closes the send time.
		if s, want := sink.times[i].Send, uint32((delay + tick).Microseconds()); s != want {
			t.Errorf("frame %d send %d µs, want %d (the sink's delay and one clock tick)", i+1, s, want)
		}
	}
}

// A sink that fails ends the loop with its error: the link is gone, and the
// loop would otherwise run on without anyone to hear it.
func TestRecordSinkErrorEndsTheLoop(t *testing.T) {
	cam, det := &fakeCamera{}, &fakeDetector{}
	l := newLoop(t, 256, cam, det, io.Discard)
	sink := &fakeSink{err: errSink}
	l.records = sink
	if err := l.run(5); !errors.Is(err, errSink) {
		t.Errorf("run returned %v, want the sink's error", err)
	}
	if sink.calls != 1 || cam.calls != 1 {
		t.Errorf("%d sink calls, %d captures; want 1 and 1", sink.calls, cam.calls)
	}
}

// Frame and detection lines come on the first frame and then every
// logEvery frames; records come on every frame; errors and summaries are
// logged whatever logEvery is.
func TestLogEveryThinsTheTextNotTheRecords(t *testing.T) {
	boxes := []nms.Box{{X1: 1, Y1: 1, Score: 0.9, Class: 3}}
	for _, tc := range []struct {
		every int
		want  []int // frame numbers with a frame line
	}{{1, []int{1, 2, 3, 4, 5, 6, 7}}, {3, []int{1, 4, 7}}, {0, nil}} {
		var out bytes.Buffer
		cam, det := &fakeCamera{failAt: map[int]bool{2: true}}, &fakeDetector{every: boxes}
		l := newLoop(t, 256, cam, det, &out)
		l.summaryEvery = 7
		l.logEvery = tc.every
		sink := &fakeSink{}
		l.records = sink
		if err := l.run(7); err != nil {
			t.Fatal(err)
		}
		var got []int
		for _, ln := range lines(&out) {
			switch {
			case strings.HasPrefix(ln, "ssd: cam error"), strings.HasPrefix(ln, "ssd: cam summary"):
			case strings.Contains(ln, " capture_us "):
				got = append(got, fields(t, ln, "cam")[0])
			}
		}
		if len(got) != len(tc.want) {
			t.Errorf("logEvery %d: frame lines for %v, want %v", tc.every, got, tc.want)
		} else {
			for i := range got {
				if got[i] != tc.want[i] {
					t.Errorf("logEvery %d: frame lines for %v, want %v", tc.every, got, tc.want)
					break
				}
			}
		}
		if sink.calls != 7 {
			t.Errorf("logEvery %d: %d records, want 7", tc.every, sink.calls)
		}
		if s := out.String(); !strings.Contains(s, "ssd: cam error ") || !strings.Contains(s, "ssd: cam summary frames 7 errors 1 ") {
			t.Errorf("logEvery %d: error or summary line missing:\n%s", tc.every, s)
		}
		if tc.every != 1 && strings.Count(out.String(), "ssd: cam det ") != len(tc.want) {
			t.Errorf("logEvery %d: %d detection lines, want %d (one per logged frame)", tc.every, strings.Count(out.String(), "ssd: cam det "), len(tc.want))
		}
	}
}

// The record path allocates nothing either: with a sink, detections in every
// frame and a thinned log.
func TestStepWithRecordsAllocatesNothing(t *testing.T) {
	for _, every := range []int{1, 4} {
		cam := &fakeCamera{}
		det := &fakeDetector{unchecked: true, every: []nms.Box{{X1: 1, Y1: 1, Score: 0.9, Class: 3}, {X0: 0.25, X1: 0.75, Y1: 0.5, Score: 0.6, Class: 17}}}
		l := newLoop(t, 192, cam, det, io.Discard)
		l.summaryEvery = 2
		l.logEvery = every
		l.records = &fakeSink{}
		if err := l.step(); err != nil {
			t.Fatal(err)
		}
		if n := testing.AllocsPerRun(50, func() {
			if err := l.step(); err != nil {
				t.Fatal(err)
			}
		}); n != 0 {
			t.Errorf("logEvery %d: %v allocations per frame, want 0", every, n)
		}
	}
}
