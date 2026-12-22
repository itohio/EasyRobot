package stream

import (
	"bytes"
	"os"
	"regexp"
	"testing"

	"github.com/itohio/EasyRobot/x/devices/camera/frame"
)

// goldenFile holds the bytes the streamer writes for goldenStream below:
// the image in two chunks, its detection record and the log lines.
const goldenFile = "testdata/stream.golden"

// heapFigures matches the heap numbers of the check line, the only part of
// the stream that depends on the run; the golden holds them as zeros.
var heapFigures = regexp.MustCompile(`total_alloc \d+ mallocs \d+ heap_inuse \d+`)

// testLabels is a class table with the two names the golden uses.
func testLabels() []string {
	l := make([]string, 64)
	l[0], l[63] = "person", "laptop"
	return l
}

// goldenStream sends one fixed image (64×40 RGB565, 5,120 B: two chunks)
// with two detections, fixed stage times and hashes.
func goldenStream(t *testing.T) []byte {
	t.Helper()
	var out bytes.Buffer
	s := NewWriter(&out, frame.Meta{Width: 64, Height: 40, Format: frame.RGB565LE, Sensor: frame.SensorOV2640}, "yolo: ")
	img := make([]byte, 64*40*2)
	for i := range img {
		img[i] = byte(i*7 + i>>8)
	}
	dets := []frame.Detection{
		{Class: 63, Score: 37233, X0: 5, Y0: 3, X1: 60, Y1: 38},
		{Class: 0, Score: 32572, X0: -2, Y0: 10, X1: 30, Y1: 45},
	}
	times := frame.StageTimes{Capture: 81_000, Letterbox: 412_000, Detect: 32_790_000, Send: 13_400_000}
	if err := s.Send(img, 1234, dets, testLabels(), times, [3]uint32{0xa1c21d60, 1, 2}); err != nil {
		t.Fatal(err)
	}
	return heapFigures.ReplaceAll(out.Bytes(), []byte("total_alloc 0 mallocs 0 heap_inuse 0"))
}

// The bytes on the wire (image chunks, record, log lines) are the bytes the
// page and every capture depend on: a change here is a format change.
func TestStreamBytesAreUnchanged(t *testing.T) {
	want, err := os.ReadFile(goldenFile)
	if err != nil {
		t.Fatal(err)
	}
	if got := goldenStream(t); !bytes.Equal(got, want) {
		t.Fatalf("the stream is %d bytes, the golden %d, first difference at byte %d", len(got), len(want), firstDiff(got, want))
	}
}

func firstDiff(a, b []byte) int {
	for i := range min(len(a), len(b)) {
		if a[i] != b[i] {
			return i
		}
	}
	return min(len(a), len(b))
}
