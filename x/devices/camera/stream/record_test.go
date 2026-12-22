package stream

import (
	"bytes"
	"encoding/hex"
	"errors"
	"io"
	"reflect"
	"testing"

	"github.com/itohio/EasyRobot/x/devices/camera/frame"
)

// goldenRecord is the record of frame 17 below, computed outside the
// package (fields packed and CRC-32 taken by a script): header, two
// detections, CRC.
const goldenRecord = "4552494411000000020000010001010024900000100e0000f44002001c0c00004700ffc32a000d00f600ee0000005555feff050064000401aff1c4ed"

// recordWriter is a Writer for the SSD's camera: 256×256 planar frames.
func recordWriter(w io.Writer) *Writer {
	return NewWriter(w, frame.Meta{Width: 256, Height: 256, Format: frame.RGB888Planar, Sensor: frame.SensorOV2640}, "ssd: ")
}

func recordDets() []frame.Detection {
	return []frame.Detection{
		{Class: 71, Score: 50175, X0: 42, Y0: 13, X1: 246, Y1: 238},
		{Class: 0, Score: 21845, X0: -2, Y0: 5, X1: 100, Y1: 260},
	}
}

var recordTimes = frame.StageTimes{Capture: 36_900, Letterbox: 3_600, Detect: 147_700, Send: 3_100}

// The record alone is on the wire (no image chunks, no log lines): the
// golden bytes, and the page's decoder (frame.ParseDetections is the Go
// side of web/index.html's) reads the same boxes, classes and scores back.
func TestSendRecordIsTheRecordAlone(t *testing.T) {
	var out bytes.Buffer
	if err := recordWriter(&out).SendRecord(17, frame.LabelsCOCO90, recordDets(), recordTimes); err != nil {
		t.Fatal(err)
	}
	if got := hex.EncodeToString(out.Bytes()); got != goldenRecord {
		t.Fatalf("record bytes\n got %s\nwant %s", got, goldenRecord)
	}
	r, n, err := frame.ParseDetections(out.Bytes())
	if err != nil || n != out.Len() {
		t.Fatalf("parse: %v (%d of %d bytes)", err, n, out.Len())
	}
	want := frame.Detections{Seq: 17, Width: 256, Height: 256, LabelSet: frame.LabelsCOCO90, Times: recordTimes, Dets: recordDets()}
	if !reflect.DeepEqual(r, want) {
		t.Errorf("decoded %+v, want %+v", r, want)
	}
}

// A frame with nothing detected is a record with no detections: the page
// shows an empty frame, not a missing one.
func TestSendRecordWithNoDetections(t *testing.T) {
	var out bytes.Buffer
	if err := recordWriter(&out).SendRecord(3, frame.LabelsCOCO90, nil, recordTimes); err != nil {
		t.Fatal(err)
	}
	r, n, err := frame.ParseDetections(out.Bytes())
	if err != nil || n != frame.DetHeaderSize+4 || len(r.Dets) != 0 || r.Seq != 3 {
		t.Errorf("parsed %+v, %d bytes, %v", r, n, err)
	}
}

// The record carries the sequence it is given, and does not move the image
// sequence the writer's next image gets.
func TestSendRecordLeavesTheImageSequenceAlone(t *testing.T) {
	var out bytes.Buffer
	s := recordWriter(&out)
	for _, seq := range []uint32{40, 41} {
		if err := s.SendRecord(seq, frame.LabelsCOCO90, nil, frame.StageTimes{}); err != nil {
			t.Fatal(err)
		}
	}
	out.Reset()
	if err := s.Send(make([]byte, 256*256*3), 1, nil, nil, frame.StageTimes{}, [3]uint32{}); err != nil {
		t.Fatal(err)
	}
	if got := out.Bytes()[4]; got != 0 {
		t.Errorf("first image has frame_seq %d after two records, want 0", got)
	}
}

func TestSendRecordAllocatesNothing(t *testing.T) {
	s := recordWriter(io.Discard)
	dets := recordDets()
	if n := testing.AllocsPerRun(100, func() {
		if err := s.SendRecord(17, frame.LabelsCOCO90, dets, recordTimes); err != nil {
			t.Fatal(err)
		}
	}); n != 0 {
		t.Errorf("%v allocations per record, want 0", n)
	}
}

var errBrokenLink = errors.New("broken link")

type failingWriter struct{}

func (failingWriter) Write([]byte) (int, error) { return 0, errBrokenLink }

func TestSendRecordReturnsTheWriteError(t *testing.T) {
	if err := recordWriter(failingWriter{}).SendRecord(1, frame.LabelsCOCO90, nil, frame.StageTimes{}); !errors.Is(err, errBrokenLink) {
		t.Errorf("error %v, want the writer's", err)
	}
}
