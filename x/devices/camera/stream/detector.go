package stream

import (
	"time"

	"github.com/itohio/EasyRobot/x/devices/camera/frame"
)

// Detector finds objects in camera frames: the part another model (e.g. an
// SSD on the KPU) replaces, while the camera loop, the stream format and
// the page stay. Frames are little-endian RGB565 of the size the detector
// was built for.
type Detector interface {
	// Detect returns the objects in img, boxes in img's pixels, classes
	// indexing Labels; the result is valid until the next Detect.
	Detect(img []byte) ([]frame.Detection, error)
	// Labels names the classes.
	Labels() []string
	// Stages returns the last Detect's preprocessing and inference times.
	Stages() (prep, infer time.Duration)
	// Check returns FNV-1a hashes of the last Detect's model input and
	// first two outputs (zero where a model has none), logged so a host run
	// on the same image can be compared bit for bit.
	Check() [3]uint32
}
