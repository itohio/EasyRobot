package main

import (
	"errors"
	"io"

	"github.com/itohio/EasyRobot/x/vision/detect/nms"
)

// Stub: the camera loop is written after its tests (red first).

var errNotImplemented = errors.New("ssd: camera loop not implemented")

// camSummaryEvery is the number of frames between the loop's summary lines.
const camSummaryEvery = 100

type frameSource interface {
	Capture(buf []byte) ([]byte, error)
}

type boxDetector interface {
	detect(in []int8) ([]nms.Box, error)
}

type cameraLoop struct {
	snapshot     func(seq uint32, planar []byte)
	summaryEvery int
}

func newCameraLoop(cam frameSource, det boxDetector, w io.Writer, rows int, buf []byte, in []int8) *cameraLoop {
	return &cameraLoop{summaryEvery: camSummaryEvery}
}

func (l *cameraLoop) step() error { return errNotImplemented }

func (l *cameraLoop) run(frames int) error { return errNotImplemented }
