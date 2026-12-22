package stream

import (
	"bytes"
	"io"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/devices/camera/frame"
)

// fill565 returns a w×h RGB565 little-endian image of one colour.
func fill565(w, h int, r, g, b uint8) []byte {
	px := uint16(r>>3)<<11 | uint16(g>>2)<<5 | uint16(b>>3)
	out := make([]byte, 2*w*h)
	for i := range w * h {
		out[2*i], out[2*i+1] = byte(px), byte(px>>8)
	}
	return out
}

func testStream(t *testing.T) (*bytes.Buffer, []byte) {
	t.Helper()
	var out bytes.Buffer
	s := NewWriter(&out, frame.Meta{Width: 320, Height: 240, Format: frame.RGB565LE, Sensor: frame.SensorOV2640}, "yolo: ")
	img := fill565(320, 240, 10, 20, 30)
	dets := []frame.Detection{
		{Class: 63, Score: 37224, X0: 56, Y0: 13, X1: 307, Y1: 288}, // the YOLO example's laptop, in image pixels
		{Class: 62, Score: 32571, X0: 59, Y0: 22, X1: 296, Y1: 289},
	}
	times := frame.StageTimes{Capture: 81_000, Letterbox: 412_000, Detect: 32_790_000, Send: 13_400_000}
	if err := s.Send(img, 1234, dets, testLabels(), times, [3]uint32{0xa1c21d60, 1, 2}); err != nil {
		t.Fatal(err)
	}
	return &out, img
}

// The stream carries the image, then its record, then log lines that
// state exactly what the record holds.
func TestWriterImageRecordAndLog(t *testing.T) {
	out, img := testStream(t)
	var text bytes.Buffer
	dec := frame.NewDecoder(bytes.NewReader(out.Bytes()))
	dec.Text = &text
	im, err := dec.Next()
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(im.Data, img) || im.Meta.Width != 320 || im.TS != 1234 {
		t.Fatalf("image: %d bytes, %d px wide, ts %d", len(im.Data), im.Meta.Width, im.TS)
	}
	if _, err := dec.Next(); err != io.EOF {
		t.Fatalf("second Next: %v", err)
	}
	rec, n, err := frame.ParseDetections(text.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	if rec.Seq != im.Seq || len(rec.Dets) != 2 || rec.Dets[0].Class != 63 || rec.Times.Detect != 32_790_000 {
		t.Fatalf("record %+v", rec)
	}
	log := string(text.Bytes()[n:])
	want := string(appendRecordLog(nil, "yolo: ", &rec, testLabels()))
	if !strings.HasPrefix(log, want) {
		t.Errorf("log after the record:\n%q\ndoes not start with the decoded record's lines:\n%q", log, want)
	}
	if !strings.Contains(log, "yolo: det 0 laptop 0.5680 56 13 307 288\r\n") {
		t.Errorf("log lacks the laptop line in image pixels:\n%s", log)
	}
	if !strings.Contains(log, "yolo: check input_fnv a1c21d60 out0_fnv 1 out1_fnv 2 total_alloc ") {
		t.Errorf("log lacks the hash line:\n%s", log)
	}
}

// Class names come from the detector's table; ids outside it print as
// "class<id>", and at most frame.MaxDetections detections are sent.
func TestWriterUsesDetectorLabels(t *testing.T) {
	var out bytes.Buffer
	s := NewWriter(&out, frame.Meta{Width: 4, Height: 2, Format: frame.Y8}, "yolo: ")
	dets := make([]frame.Detection, frame.MaxDetections+3)
	dets[0].Class, dets[1].Class = 1, 5
	if err := s.Send(make([]byte, 8), 0, dets, []string{"zero", "one"}, frame.StageTimes{}, [3]uint32{}); err != nil {
		t.Fatal(err)
	}
	log := out.String()
	if !strings.Contains(log, "yolo: det 0 one 0.0000 0 0 0 0\r\n") || !strings.Contains(log, "yolo: det 0 class5 ") {
		t.Errorf("log:\n%s", log)
	}
	if !strings.Contains(log, "yolo: frame 0 dets 64 ") {
		t.Errorf("frame line does not cap the count at %d:\n%s", frame.MaxDetections, log)
	}
}

func TestWriterSendAllocatesNothing(t *testing.T) {
	s := NewWriter(io.Discard, frame.Meta{Width: 320, Height: 240, Format: frame.RGB565LE}, "yolo: ")
	img := fill565(320, 240, 1, 2, 3)
	dets := []frame.Detection{{X1: 10, Y1: 10, Score: 60000}}
	if n := testing.AllocsPerRun(5, func() { s.Send(img, 0, dets, testLabels(), frame.StageTimes{}, [3]uint32{}) }); n != 0 {
		t.Errorf("%v allocations per send", n)
	}
}

// The prefix names the program on every log line the writer adds, so a
// second detector can stream with its own name and the log stays readable.
func TestWriterPrefixesEveryLogLine(t *testing.T) {
	var out bytes.Buffer
	s := NewWriter(&out, frame.Meta{Width: 4, Height: 2, Format: frame.Y8}, "ssd: ")
	dets := []frame.Detection{{Class: 1, Score: 65535, X1: 3, Y1: 1}}
	if err := s.Send(make([]byte, 8), 0, dets, []string{"a", "b"}, frame.StageTimes{}, [3]uint32{}); err != nil {
		t.Fatal(err)
	}
	var text bytes.Buffer
	dec := frame.NewDecoder(bytes.NewReader(out.Bytes()))
	dec.Text = &text
	if _, err := dec.Next(); err != nil {
		t.Fatal(err)
	}
	if _, err := dec.Next(); err != io.EOF { // reads the record and the log as text
		t.Fatalf("second Next: %v", err)
	}
	_, n, err := frame.ParseDetections(text.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSuffix(string(text.Bytes()[n:]), "\r\n"), "\r\n")
	if len(lines) != 3 { // frame, one detection, check
		t.Fatalf("%d log lines, want 3:\n%q", len(lines), lines)
	}
	for _, l := range lines {
		if !strings.HasPrefix(l, "ssd: ") || strings.Contains(l, "yolo") {
			t.Errorf("log line %q does not start with the writer's prefix", l)
		}
	}
}
