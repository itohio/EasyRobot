package main

import (
	"github.com/itohio/EasyRobot/x/devices/camera/frame"
	"github.com/itohio/EasyRobot/x/vision/detect/nms"
)

// recordSide is the width and height of the image the record's boxes are
// in: the detector's input.
const recordSide = inputSide

// recordLabels is the class-name table of the SSD's class ids: the COCO
// category ids 1..90 less one (see README).
const recordLabels = frame.LabelsCOCO90

// recordSink is where the loop sends the detection record of each frame
// (x/devices/camera/stream.Writer).
type recordSink interface {
	SendRecord(seq uint32, labelSet uint16, dets []frame.Detection, t frame.StageTimes) error
}

// appendRecordDets appends the detections of boxes (fractions of the
// detector's input) as record detections in the input's pixels.
func appendRecordDets(dst []frame.Detection, boxes []nms.Box) []frame.Detection {
	for _, b := range boxes {
		dst = append(dst, frame.Detection{
			Class: uint8(min(max(b.Class, 0), 255)),
			Score: uint16(min(max(b.Score*65535+0.5, 0), 65535)),
			X0:    recordPx(b.X0), Y0: recordPx(b.Y0), X1: recordPx(b.X1), Y1: recordPx(b.Y1),
		})
	}
	return dst
}

// recordPx is a fraction of the input as pixels, rounded half away from
// zero; a box may leave the image, but not the int16 range.
func recordPx(v float32) int16 {
	f := v * recordSide
	if f >= 0 {
		f += 0.5
	} else {
		f -= 0.5
	}
	return int16(min(max(f, -32768), 32767))
}
