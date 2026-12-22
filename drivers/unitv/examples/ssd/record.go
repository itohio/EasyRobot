package main

import (
	"github.com/itohio/EasyRobot/x/devices/camera/frame"
	"github.com/itohio/EasyRobot/x/vision/detect/nms"
)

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
	return dst
}
