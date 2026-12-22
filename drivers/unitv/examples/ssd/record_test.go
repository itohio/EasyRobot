package main

import (
	"bytes"
	"io"
	"math"
	"reflect"
	"testing"

	"github.com/itohio/EasyRobot/x/devices/camera/frame"
	"github.com/itohio/EasyRobot/x/devices/camera/stream"
	"github.com/itohio/EasyRobot/x/vision/detect/nms"
)

// Boxes become record detections in the input's pixels: scaled by the input
// side and rounded (a box may leave the image), the score in Q0.16, the
// class as it is.
func TestAppendRecordDets(t *testing.T) {
	boxes := []nms.Box{
		{X0: 0.1625, Y0: 0.0505, X1: 0.9612, Y1: 0.9287, Score: 0.7656, Class: 71},
		{X0: -0.0083, Y0: 0.25, X1: 0.5, Y1: 1.0648, Score: 1, Class: 0},
		{X0: 0, Y0: 0, X1: 1, Y1: 1, Score: 0, Class: 89},
	}
	want := []frame.Detection{
		{Class: 71, Score: 50174, X0: 42, Y0: 13, X1: 246, Y1: 238},
		{Class: 0, Score: 65535, X0: -2, Y0: 64, X1: 128, Y1: 273},
		{Class: 89, Score: 0, X0: 0, Y0: 0, X1: 256, Y1: 256},
	}
	got := appendRecordDets(nil, boxes)
	if !reflect.DeepEqual(got, want) {
		t.Errorf("got  %+v\nwant %+v", got, want)
	}
	// it appends, and the first detections stay
	got = appendRecordDets(want[:1:1], boxes[1:2])
	if len(got) != 2 || got[0] != want[0] || got[1] != want[1] {
		t.Errorf("append: %+v", got)
	}
}

// A score is never rounded past the Q0.16 range, whatever the model gives.
func TestAppendRecordDetsClampsTheScore(t *testing.T) {
	got := appendRecordDets(nil, []nms.Box{{Score: 1.0001, X1: 1, Y1: 1}, {Score: -0.01, X1: 1, Y1: 1}})
	if len(got) != 2 {
		t.Fatalf("%d detections, want 2", len(got))
	}
	if got[0].Score != 65535 || got[1].Score != 0 {
		t.Errorf("scores %d, %d; want 65535, 0", got[0].Score, got[1].Score)
	}
}

// The chain the page depends on: the detector's boxes, through the loop and
// the stream writer, decode (frame.ParseDetections is the Go side of the
// page's decoder) to the same class, score and boxes, one record per frame,
// numbered like the frame lines.
func TestRecordsDecodeToTheDetectorsBoxes(t *testing.T) {
	sets := [][]nms.Box{
		{{X0: 0.1625, Y0: 0.0505, X1: 0.9612, Y1: 0.9287, Score: 0.7656, Class: 71}, {X0: 0.25, Y0: 0.125, X1: 0.5, Y1: 0.875, Score: 0.5391, Class: 0}},
		nil,
		{{X0: -0.01, Y0: 0, X1: 1.02, Y1: 1, Score: 0.9, Class: 88}},
	}
	var wire bytes.Buffer
	cam, det := &fakeCamera{}, &fakeDetector{boxes: sets}
	l := newLoop(t, 256, cam, det, io.Discard)
	l.summaryEvery = 0
	l.records = stream.NewWriter(&wire, frame.Meta{Width: 256, Height: 256, Format: frame.RGB888Planar, Sensor: frame.SensorOV2640}, "ssd: ")
	if err := l.run(len(sets)); err != nil {
		t.Fatal(err)
	}
	b := wire.Bytes()
	for i, boxes := range sets {
		r, n, err := frame.ParseDetections(b)
		if err != nil {
			t.Fatalf("record %d: %v", i, err)
		}
		b = b[n:]
		if r.Seq != uint32(i+1) || r.Width != 256 || r.Height != 256 || r.LabelSet != recordLabels || len(r.Dets) != len(boxes) {
			t.Fatalf("record %d: %+v", i, r)
		}
		for j, x := range boxes {
			d := r.Dets[j]
			if int32(d.Class) != x.Class || math.Abs(float64(d.Score)/65535-float64(x.Score)) > 1.0/65535 {
				t.Errorf("record %d det %d: class %d score %.5f, want %d %.5f", i, j, d.Class, float64(d.Score)/65535, x.Class, x.Score)
			}
			for k, got := range [4]int16{d.X0, d.Y0, d.X1, d.Y1} {
				if want := [4]float32{x.X0, x.Y0, x.X1, x.Y1}[k] * 256; math.Abs(float64(got)-float64(want)) > 0.5 {
					t.Errorf("record %d det %d box value %d = %d px, want %.1f", i, j, k, got, want)
				}
			}
		}
	}
	if len(b) != 0 {
		t.Errorf("%d bytes after the last record", len(b))
	}
}
