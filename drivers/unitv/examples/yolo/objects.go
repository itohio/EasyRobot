package main

import (
	"time"

	"github.com/itohio/EasyRobot/x/devices/camera/frame"
)

// yoloxObjects is YOLOX-nano on qnet's CPU kernels, a stream.Detector: the
// frame is letterboxed into the 416×416 input, and the boxes are mapped
// back to frame pixels. Buffers are allocated once; Detect allocates
// nothing.
type yoloxObjects struct {
	lb          *letterbox
	d           *detector
	in          []int8
	dets        [frame.MaxDetections]frame.Detection
	prep, infer time.Duration
}

// newYOLOXObjects wraps d for w×h frames; in is the detector input buffer
// (416×416×3), passed in so the caller can allocate it before the model.
func newYOLOXObjects(d *detector, in []int8, w, h int) *yoloxObjects {
	return &yoloxObjects{lb: newLetterbox(w, h), d: d, in: in}
}

func (y *yoloxObjects) Detect(img []byte) ([]frame.Detection, error) {
	t0 := time.Now()
	y.lb.run(y.in, img)
	t1 := time.Now()
	boxes, err := y.d.detect(y.in)
	y.prep, y.infer = t1.Sub(t0), time.Since(t1)
	if err != nil {
		return nil, err
	}
	n := min(len(boxes), len(y.dets))
	for i, b := range boxes[:n] {
		y.dets[i] = y.lb.toImage(b)
	}
	return y.dets[:n], nil
}

func (y *yoloxObjects) Labels() []string { return labels[:] }

func (y *yoloxObjects) Stages() (prep, infer time.Duration) { return y.prep, y.infer }

func (y *yoloxObjects) Check() [3]uint32 {
	return [3]uint32{fnv1a(y.in), fnv1a(y.d.scores(y.in)), fnv1a(y.d.boxes(y.in))}
}
