package main

import (
	"io"
	"runtime"
	"strconv"
	"time"

	"github.com/itohio/EasyRobot/x/vision/detect/nms"
)

// camSummaryEvery is the number of frames between the loop's summary lines.
const camSummaryEvery = 100

// camLogEvery is the frames between the loop's frame and detection log
// lines: 1, every frame.
const camLogEvery = 1

// camLogPrefix starts every line the camera loop writes.
const camLogPrefix = "ssd: cam "

// frameSource is the camera as the loop uses it: one captured frame, a
// RGB888 planar picture of the loop's rows, in buf or aliasing it.
type frameSource interface {
	Capture(buf []byte) ([]byte, error)
}

// boxDetector is the detector as the loop uses it: the boxes in the prepared
// input, valid until the next call.
type boxDetector interface {
	detect(in []int8) ([]nms.Box, error)
}

// cameraLoop captures a frame, prepares the detector's input from it, runs
// the detector and logs the frame, and does it again, without ever starting
// over: a camera error is logged and the next capture follows. The camera,
// the detector and the log are handed in. step allocates nothing.
type cameraLoop struct {
	cam  frameSource
	det  boxDetector
	w    io.Writer
	rows int
	buf  []byte // the camera's frame buffer
	in   []int8 // the detector's input

	seq uint32 // the last frame run

	// snapshot, when set, is called after a frame is logged with its number
	// and the captured planes.
	snapshot func(seq uint32, planar []byte)
	// summaryEvery is the frames between summary lines; 0 writes none.
	summaryEvery int
	// logEvery is the frames between frame and detection log lines (the
	// first frame and then every logEvery-th); 0 writes none. Errors and
	// summaries are always logged.
	logEvery int
	// records, when set, gets each frame's detection record.
	records recordSink
	// prevSend is what the previous frame's log and record took to write.
	prevSend time.Duration

	winStart  time.Time // first capture of the summary window
	winFrames int
	winErrors int

	line []byte
	ms   runtime.MemStats
}

// newCameraLoop returns a loop over cam and det writing its log to w. rows
// is the camera picture's height (see prepPlanar); buf is the buffer the
// camera captures into (inputChannels×inputSide×rows bytes at least) and in
// the detector's input, both allocated by the caller.
func newCameraLoop(cam frameSource, det boxDetector, w io.Writer, rows int, buf []byte, in []int8) *cameraLoop {
	return &cameraLoop{cam: cam, det: det, w: w, rows: rows, buf: buf, in: in,
		summaryEvery: camSummaryEvery, logEvery: camLogEvery, line: make([]byte, 0, 256)}
}

// run runs frames frames (frames ≤ 0: for ever) and returns the first error
// that is not a camera's.
func (l *cameraLoop) run(frames int) error {
	for frames <= 0 || int(l.seq) < frames {
		if err := l.step(); err != nil {
			return err
		}
	}
	return nil
}

// step captures and runs one frame. A capture error is logged and is not
// returned; an error of the preparation or of the detector is.
func (l *cameraLoop) step() error {
	t0 := time.Now()
	if l.winFrames == 0 && l.winErrors == 0 {
		l.winStart = t0
	}
	data, err := l.cam.Capture(l.buf)
	if err != nil {
		l.winErrors++
		l.line = append(append(append(l.line[:0], camLogPrefix...), "error "...), err.Error()...)
		l.flush()
		return nil
	}
	t1 := time.Now()
	if err := prepPlanar(l.in, data, l.rows); err != nil {
		return err
	}
	t2 := time.Now()
	boxes, err := l.det.detect(l.in)
	if err != nil {
		return err
	}
	t3 := time.Now()
	l.seq++
	l.winFrames++
	runtime.ReadMemStats(&l.ms)
	b := append(l.line[:0], camLogPrefix...)
	b = strconv.AppendUint(b, uint64(l.seq), 10)
	b = appendField(b, " capture_us ", t1.Sub(t0))
	b = appendField(b, " prepare_us ", t2.Sub(t1))
	b = appendField(b, " detect_us ", t3.Sub(t2))
	b = appendField(b, " loop_us ", t3.Sub(t0))
	b = append(b, " dets "...)
	b = strconv.AppendInt(b, int64(len(boxes)), 10)
	b = append(b, " heap_inuse "...)
	b = strconv.AppendUint(b, l.ms.HeapInuse, 10)
	l.line = b
	l.flush()
	for _, x := range boxes {
		b = append(l.line[:0], camLogPrefix...)
		b = append(b, "det "...)
		b = strconv.AppendUint(b, uint64(l.seq), 10)
		b = append(b, " class "...)
		b = strconv.AppendInt(b, int64(x.Class), 10)
		b = append(b, " score "...)
		b = strconv.AppendFloat(b, float64(x.Score), 'f', 4, 32)
		for _, v := range [4]float32{x.X0, x.Y0, x.X1, x.Y1} {
			b = append(b, ' ')
			b = strconv.AppendFloat(b, float64(v), 'f', 4, 32)
		}
		l.line = b
		l.flush()
	}
	if l.snapshot != nil {
		l.snapshot(l.seq, data)
	}
	if l.summaryEvery > 0 && l.winFrames >= l.summaryEvery {
		l.summary()
	}
	return nil
}

// summary writes the summary line of the window since the last one and
// starts the next window.
func (l *cameraLoop) summary() {
	wall := time.Since(l.winStart)
	b := append(l.line[:0], camLogPrefix...)
	b = append(b, "summary frames "...)
	b = strconv.AppendInt(b, int64(l.winFrames), 10)
	b = append(b, " errors "...)
	b = strconv.AppendInt(b, int64(l.winErrors), 10)
	b = append(b, " wall_ms "...)
	b = strconv.AppendInt(b, wall.Milliseconds(), 10)
	b = append(b, " fps_x100 "...)
	if us := wall.Microseconds(); us > 0 {
		b = strconv.AppendInt(b, int64(l.winFrames)*100_000_000/us, 10)
	} else {
		b = append(b, '0')
	}
	l.line = b
	l.flush()
	l.winFrames, l.winErrors = 0, 0
}

// appendField appends key and d in microseconds.
func appendField(b []byte, key string, d time.Duration) []byte {
	return strconv.AppendInt(append(b, key...), d.Microseconds(), 10)
}

// flush writes the line in l.line, terminated like the example's other lines.
func (l *cameraLoop) flush() {
	l.line = append(l.line, '\r', '\n')
	l.w.Write(l.line)
	l.line = l.line[:0]
}
