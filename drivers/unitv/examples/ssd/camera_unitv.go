//go:build unitv

package main

import (
	"machine"
	"runtime"
	"unsafe"

	"github.com/itohio/EasyRobot/drivers/unitv"
	"github.com/itohio/EasyRobot/x/devices/camera"
	"github.com/itohio/EasyRobot/x/devices/camera/frame"
	"github.com/itohio/EasyRobot/x/devices/camera/k210dvp"
	"github.com/itohio/EasyRobot/x/devices/camera/sensor"
	"github.com/itohio/EasyRobot/x/vision/detect/nms"
)

// The build-time modes (tinygo -ldflags "-X main.mode=…") that run the
// camera loop instead of the still image.
const (
	// modeCamera runs the camera loop at the example's score threshold.
	modeCamera = "camera"
	// modeCamDump is modeCamera at a lower score threshold, and it also
	// sends three of the first frames' captured planes after their log
	// lines, so a host can run the same detector on the same pictures and
	// compare detections.
	modeCamDump = "camdump"
)

const (
	// camRows is the camera picture's height: inputSide rows, the sensor
	// stretching the 4:3 picture to the square. Fewer rows would letterbox
	// it (prepPlanar).
	camRows = inputSide
	// camWarmup is the frames captured and dropped before the loop starts,
	// for the sensor's auto exposure to settle (about 12 on the UnitV).
	camWarmup = 12
	// camDumpThreshold is the score threshold of modeCamDump: low enough
	// that an ordinary scene has detections to compare.
	camDumpThreshold = 0.25
	// camBaud is the serial speed of the log and of the dumped planes.
	camBaud = 115200
)

// camDumpAt are the frame numbers modeCamDump sends the planes of.
var camDumpAt = [...]uint32{3, 4, 5}

// rig is the camera and its buffers, opened before the model is loaded so
// that the big buffers sit on an empty heap.
type rig struct {
	uart *machine.UART
	cam  *k210dvp.Camera
	buf  []byte
	in   []int8
}

// newRig opens the camera and allocates its buffers in the camera modes, and
// returns nil in any other.
func newRig() (*rig, error) {
	if mode != modeCamera && mode != modeCamDump {
		return nil, nil
	}
	uart := machine.UART0
	uart.Configure(machine.UARTConfig{BaudRate: camBaud})
	cfg := camera.Config{Mode: sensor.Mode{Resolution: sensor.Resolution{W: inputSide, H: camRows}, Format: sensor.RGB888Planar}}
	cam, err := k210dvp.Open(cfg, unitv.CameraPins)
	if err != nil {
		return nil, err
	}
	return &rig{uart: uart, cam: cam, buf: align8(camera.FrameSize(cfg)), in: make([]int8, inputSide*inputSide*inputChannels)}, nil
}

// align8 returns an 8-byte aligned window of n bytes (the DVP writes with
// 64-bit AXI bursts).
func align8(n int) []byte {
	b := make([]byte, n+8)
	off := int(-uintptr(unsafe.Pointer(&b[0])) & 7)
	return b[off : off+n]
}

// dvpSource is the camera as the loop's frameSource.
type dvpSource struct{ cam *k210dvp.Camera }

func (s dvpSource) Capture(buf []byte) ([]byte, error) {
	f, err := s.cam.Capture(buf)
	return f.Data, err
}

// kpuBoxes is the committed detector as the loop's boxDetector.
type kpuBoxes struct {
	d         *detector
	threshold float32
}

func (k kpuBoxes) detect(in []int8) ([]nms.Box, error) { return k.d.frame(in, k.threshold) }

// run drops the warm-up frames and runs the loop for ever.
func (r *rig) run(d *detector) error {
	for range camWarmup {
		r.cam.Capture(r.buf)
	}
	threshold := float32(scoreThreshold)
	if mode == modeCamDump {
		threshold = camDumpThreshold
	}
	l := newCameraLoop(dvpSource{r.cam}, kpuBoxes{d, threshold}, r.uart, camRows, r.buf, r.in)
	if mode == modeCamDump {
		enc := frame.NewEncoder(r.uart)
		meta := frame.Meta{Width: inputSide, Height: camRows, Format: frame.RGB888Planar, Sensor: frame.SensorOV2640}
		l.snapshot = func(seq uint32, planar []byte) {
			for _, n := range camDumpAt {
				if seq == n {
					enc.WriteImage(meta, seq, planar)
				}
			}
		}
	}
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	println("ssd: cam start mode", mode, "rows", camRows, "warmup", camWarmup, "threshold_x1000", int(threshold*1000), "heap_inuse", ms.HeapInuse, "heap_sys", ms.HeapSys)
	return l.run(0)
}
