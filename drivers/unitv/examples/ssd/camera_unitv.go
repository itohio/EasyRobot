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
	"github.com/itohio/EasyRobot/x/devices/camera/stream"
	"github.com/itohio/EasyRobot/x/vision/detect/nms"
)

// The build-time modes (tinygo -ldflags "-X main.mode=…") that run the
// camera loop instead of the still image.
const (
	// modeCamera runs the camera loop at the example's score threshold and
	// sends each frame's detection record (no image) for the viewer page.
	modeCamera = "camera"
	// modeCamLow is modeCamera at the lower score threshold camLowThreshold,
	// for a scene in which the model is unsure, so frames carry detections.
	modeCamLow = "camlow"
	// modeCamDump is the camera loop at a lower score threshold, without
	// records, which also sends three of the first frames' captured planes after their log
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
	// camLowThreshold is the score threshold of modeCamLow and modeCamDump:
	// low enough that an ordinary scene has detections.
	camLowThreshold = 0.25
	// camRecordLogEvery is the frames between the text frame lines while
	// records are sent: the record carries the same figures, and a text
	// line costs about 8 ms of the polled 115200 baud UART a frame, which
	// would push a frame with detections into one more camera period.
	camRecordLogEvery = 50
	// camStreamPrefix starts the log lines of the stream writer, which sends
	// no log lines in this example (records only); it names the program.
	camStreamPrefix = "ssd: "
	// captureOverlap is the camera loop's capture mode (-X main.capture=…) in
	// which the camera captures the next frame while the detector runs, into
	// two frame buffers, one more than captureBlocking needs.
	captureOverlap = "overlap"
	// captureBlocking waits for each frame in the loop (the loop of the
	// first camera slice): one frame buffer, about 40 ms more a frame.
	captureBlocking = "blocking"
	// camBaud is the serial speed of the log and of the dumped planes.
	camBaud = 115200
)

// capture selects the capture mode of the camera modes; the default is
// captureOverlap.
var capture = captureOverlap

// camDumpAt are the frame numbers modeCamDump sends the planes of. Each send
// takes 17 s of the loop, so the frame after one is old by that much (the
// camera captured it before the send): the dumped frames are spread apart.
var camDumpAt = [...]uint32{3, 20, 40}

// rig is the camera and its buffers, opened before the model is loaded so
// that the big buffers sit on an empty heap.
type rig struct {
	uart *machine.UART
	cam  *k210dvp.Camera
	buf  []byte // the frame buffer; with captureOverlap the first of two
	buf2 []byte // the second, with captureOverlap
	in   []int8
}

// newRig opens the camera and allocates its buffers in the camera modes, and
// returns nil in any other.
func newRig() (*rig, error) {
	if mode != modeCamera && mode != modeCamLow && mode != modeCamDump {
		return nil, nil
	}
	uart := machine.UART0
	uart.Configure(machine.UARTConfig{BaudRate: camBaud})
	cfg := camera.Config{Mode: sensor.Mode{Resolution: sensor.Resolution{W: inputSide, H: camRows}, Format: sensor.RGB888Planar}}
	cam, err := k210dvp.Open(cfg, unitv.CameraPins)
	if err != nil {
		return nil, err
	}
	r := &rig{uart: uart, cam: cam, buf: align8(camera.FrameSize(cfg)), in: make([]int8, inputSide*inputSide*inputChannels)}
	if capture == captureOverlap {
		r.buf2 = align8(camera.FrameSize(cfg))
	}
	return r, nil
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

// dvpOverlap is the camera as the pipelined source's startWaiter.
type dvpOverlap struct{ cam *k210dvp.Camera }

func (d dvpOverlap) Start(buf []byte) error { return d.cam.Start(buf) }

func (d dvpOverlap) Wait() ([]byte, error) {
	f, err := d.cam.Wait()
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
	if mode == modeCamLow || mode == modeCamDump {
		threshold = camLowThreshold
	}
	var src frameSource = dvpSource{r.cam}
	if capture == captureOverlap {
		src = newPipelined(dvpOverlap{r.cam}, r.buf, r.buf2)
	}
	l := newCameraLoop(src, kpuBoxes{d, threshold}, r.uart, camRows, r.buf, r.in)
	meta := frame.Meta{Width: inputSide, Height: camRows, Format: frame.RGB888Planar, Sensor: frame.SensorOV2640}
	if mode == modeCamera || mode == modeCamLow {
		l.records = stream.NewWriter(r.uart, meta, camStreamPrefix)
		l.logEvery = camRecordLogEvery
	}
	if mode == modeCamDump {
		enc := frame.NewEncoder(r.uart)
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
	println("ssd: cam start mode", mode, "capture", capture, "rows", camRows, "warmup", camWarmup, "threshold_x1000", int(threshold*1000), "heap_inuse", ms.HeapInuse, "heap_sys", ms.HeapSys)
	return l.run(0)
}
