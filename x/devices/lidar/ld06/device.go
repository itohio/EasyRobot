package ld06

import (
	"context"
	"encoding/binary"
	"io"
	"math"
	"sync"
	"time"

	devio "github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/math/control/pid"
	mat "github.com/itohio/EasyRobot/x/math/mat"
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
)

// Device is a streaming LiDAR that fills a 2xN matrix:
// row 0: distance (mm), row 1: angle (deg)
//
// The decoder assembles each rotation in one of two preallocated buffers and hands the completed one over when the
// rotation ends, so a rotation is never read while it is being written. The scan a caller may look at is either the one
// Read copies (from any goroutine, at any time) or the one passed to the OnRead callback (until the callback returns).
type Device struct {
	ser    devio.Serial
	motor  devio.PWM
	ctx    context.Context
	cancel func()

	// Two preallocated scan buffers. cur is the one the decoder goroutine writes, and only that goroutine touches cur and
	// the buffer it names. done (guarded by mu) is the other one: the last completed scan, count points of it, which
	// Read copies under mu. A rotation ends by swapping them under mu, so the decoder never writes the buffer Read reads.
	bufs [2]scanBuffer
	cur  int
	done int // guarded by mu: index of the last completed scan, valid when count > 0

	maxSamples int
	count      int // guarded by mu: number of valid columns in the last completed scan

	onRead func(matTypes.Matrix)

	// parser state
	buf      []byte
	writeIdx int

	// rotation detection
	lastEndAngleDeg float64
	rotationStarted bool

	// motor / point-count control
	targetPoints int
	currentDuty  float32
	pid          pid.PID1D
	lastRotTime  time.Time
	calibrating  bool
	minDuty      float32
	maxDuty      float32
	minPoints    int
	maxPoints    int

	mu        sync.Mutex
	startOnce sync.Once
}

// scanBuffer is the storage of one scan: dist and ang are maxSamples long, and rows is the 2xN matrix handed to OnRead,
// re-sliced to the scan's length when the scan completes (no allocation).
type scanBuffer struct {
	dist, ang []float32
	rows      mat.Matrix
	view      matTypes.Matrix // rows as the interface OnRead takes, boxed once: it shares rows' two row headers
}

func newScanBuffer(maxPoints int) scanBuffer {
	backing := make([]float32, 2*maxPoints) // [dist(0..max-1) | angle(0..max-1)]
	b := scanBuffer{dist: backing[:maxPoints:maxPoints], ang: backing[maxPoints:]}
	b.rows = mat.Matrix{b.dist, b.ang}
	b.view = b.rows
	return b
}

// New creates a new LD06 LiDAR device with preallocated storage for up to maxPoints samples per rotation.
// motor can be nil to disable PWM control (device will read data but not control motor speed).
// If targetPoints is 0 and motor is not nil, the device will auto-calibrate the point count by sweeping PWM during Configure.
// The internal read loop starts in Configure and stops when ctx is done. Motor control loops only start if motor is not nil.
func New(ctx context.Context, ser devio.Serial, motor devio.PWM, targetPoints, maxPoints int) *Device {
	if maxPoints <= 0 {
		maxPoints = 3600 // LD06 can have up to 4500 points/sec, ~450 points per rotation at 10Hz
	}
	cctx, cancel := context.WithCancel(ctx)

	d := &Device{
		ser:             ser,
		motor:           motor,
		ctx:             cctx,
		cancel:          cancel,
		bufs:            [2]scanBuffer{newScanBuffer(maxPoints), newScanBuffer(maxPoints)},
		maxSamples:      maxPoints,
		targetPoints:    targetPoints,
		buf:             make([]byte, 0, 4096),
		minDuty:         0.1,
		maxDuty:         0.8,
		lastEndAngleDeg: -1,
	}
	return d
}

// Close stops the internal read loop.
func (d *Device) Close() {
	if d.cancel != nil {
		d.cancel()
	}
}

// OnRead registers a callback that is invoked with the 2xN matrix of a scan (row 0 distance in mm, row 1 angle in
// degrees; N, its Cols, is the number of points in that scan) each time a full rotation is assembled.
//
// The callback runs on the decoder goroutine, which does not touch that scan while it runs. The matrix belongs to the
// device: it is valid until the callback returns and must not be kept (copy what is needed, or call Read). A slow
// callback delays decoding. Read may be called from the callback.
func (d *Device) OnRead(fn func(matTypes.Matrix)) {
	d.mu.Lock()
	d.onRead = fn
	d.mu.Unlock()
}

// Read copies the latest completed scan into dst and returns number of valid angles copied.
// Expects dst to be a 2xK matrix; copies min(K, available) columns.
// It may be called from any goroutine at any time: it copies a scan the decoder has finished and no longer writes, so
// the points it returns are one whole rotation. It returns 0 before the first rotation completes.
func (d *Device) Read(dst matTypes.Matrix) int {
	d.mu.Lock()
	defer d.mu.Unlock()

	k := d.count
	if k <= 0 {
		return 0
	}
	if k > dst.Cols() {
		k = dst.Cols()
	}

	// Copy two rows, k columns
	src := &d.bufs[d.done]
	dstm := dst.View().(mat.Matrix)
	copy(dstm[0][:k], src.dist[:k])
	copy(dstm[1][:k], src.ang[:k])
	return k
}

// GetMinAngle returns the minimum angle (in degrees) that this LiDAR can measure.
// LD06 scans 360° continuously.
func (d *Device) GetMinAngle() float32 {
	return 0.0
}

// GetMaxAngle returns the maximum angle (in degrees) that this LiDAR can measure.
// LD06 scans 360° continuously.
func (d *Device) GetMaxAngle() float32 {
	return 360.0
}

// GetPointCount returns the number of points in the current/latest scan.
func (d *Device) GetPointCount() int {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.count
}

// Configure starts the internal read loop. If motor is not nil, also starts motor control loops.
// init is ignored for now, kept for consistency with other devices.
func (d *Device) Configure(_ bool) error {
	d.startOnce.Do(func() {
		if d.motor != nil {
			_ = d.motor.Set(0)
			d.currentDuty = 0
		}
		go d.readLoop()
		if d.motor != nil {
			if d.targetPoints == 0 {
				d.calibrating = true
				go d.calibrationLoop()
			} else {
				d.initPID()
				go d.controlLoop()
			}
		}
	})
	return nil
}

func (d *Device) readLoop() {
	tmp := make([]byte, 1024)
	for {
		select {
		case <-d.ctx.Done():
			return
		default:
		}
		n, err := d.ser.Read(tmp)
		if n > 0 {
			d.buf = append(d.buf, tmp[:n]...)
			for {
				consumed := d.consumeOnePacket()
				if consumed == 0 {
					break
				}
				copy(d.buf, d.buf[consumed:])
				d.buf = d.buf[:len(d.buf)-consumed]
			}
		}
		if err != nil {
			if err == io.EOF {
				return
			}
			// continue on transient errors
		}
	}
}

// maxPacketSpanDeg bounds the angle from the first point to the last of one packet. The manual states no limit. 12 points
// are 12/4500 s of rotation: 8.8 degrees at 10 turns a second, and the manual's own example spans 10.43; 60 degrees is
// the span of a sensor turning at 68 turns a second, a bound on what the hardware can produce and not a check of the
// speed field.
const maxPacketSpanDeg = 60.0

// verLenPoints masks the number of points out of a packet's VerLen byte.
const verLenPoints = 0x1F

func (d *Device) consumeOnePacket() int {
	const header = 0x54
	i := 0
	for i < len(d.buf) && d.buf[i] != header {
		i++
	}
	if i > 0 {
		return i
	}
	if len(d.buf) < 2 {
		return 0
	}

	// VerLen (byte 1): the first three bits are reserved, the last five are the number of points (the LD06 sends 12: 0x2C)
	dataLen := int(d.buf[1] & verLenPoints)
	if dataLen == 0 {
		return 1 // skip invalid header
	}

	// Packet length = 6 (header + len + speed + startAngle) + 3*dataLen + 2 (endAngle) + 2 (timestamp) + 1 (CRC)
	packetLen := 6 + 3*dataLen + 2 + 2 + 1
	if len(d.buf) < packetLen {
		return 0 // wait for more data
	}

	packet := d.buf[:packetLen]

	// Verify CRC8
	expectedCRC := packet[packetLen-1]
	if crc8(packet[:packetLen-1]) != expectedCRC {
		return 1 // bad CRC, skip header
	}

	// Parse packet
	// 2-3: radar speed (degrees per second): not used by the decoder

	// 4-5: start angle (0.01° units, unsigned: 0 to 35999)
	startAngleRaw := binary.LittleEndian.Uint16(packet[4:6])
	startAngleDeg := float64(float64(startAngleRaw) * 0.01) // rounded here: an FMA fused into the span below leaves a residue for equal angles

	// 6..(6+3n-1): data points
	// (6+3n)..(6+3n+1): end angle
	endAngleRaw := binary.LittleEndian.Uint16(packet[6+3*dataLen : 6+3*dataLen+2])
	endAngleDeg := float64(float64(endAngleRaw) * 0.01)

	// A valid angle is below 360 degrees, and the span from the first point to the last, through the wrap at 360, is
	// at most maxPacketSpanDeg: a packet outside that is skipped without touching the rotation state.
	if startAngleDeg >= 360.0 || endAngleDeg >= 360.0 {
		return 1
	}
	angleSpan := endAngleDeg - startAngleDeg
	if angleSpan < 0 {
		angleSpan += 360 // the packet crosses 0
	}
	if angleSpan > maxPacketSpanDeg {
		return 1
	}

	// Check for rotation completion: the angle grows by one packet's step (under 15 degrees at 12 turns a second) from
	// packet to packet, so an end angle more than half a turn below the last one is the wrap past 360. (The reference
	// implementation tests -350 per point; per packet that is only met below 10.4 turns a second.)
	rotationComplete := false
	if d.rotationStarted && d.lastEndAngleDeg >= 0 {
		lastAngleDiff := endAngleDeg - d.lastEndAngleDeg
		if lastAngleDiff < -180.0 {
			// Wrapped around (e.g., lastEnd=359°, end=5°)
			rotationComplete = true
		}
	} else {
		d.rotationStarted = true
	}

	// Process data points
	distRow := d.bufs[d.cur].dist
	angRow := d.bufs[d.cur].ang

	// Linear interpolation of angles between start and end
	// Reference implementation: step = diff / (POINT_PER_PACK - 1) / 100.0
	// Use (dataLen - 1) for interpolation, matching reference
	angleStep := angleSpan / float64(dataLen-1)

	for i := 0; i < dataLen; i++ {
		if d.writeIdx >= d.maxSamples {
			// overflow, reset rotation
			d.writeIdx = 0
			d.rotationStarted = false
			d.lastEndAngleDeg = -1
			return packetLen
		}

		// Distance (mm, uint16, little-endian)
		offset := 6 + 3*i
		distMm := uint16(packet[offset]) | (uint16(packet[offset+1]) << 8)
		_ = packet[offset+2] // intensity, ignored for now

		// Angle interpolation (matching reference implementation)
		var angle float64
		if i == dataLen-1 {
			// Last point uses exact end angle (matches reference: mOnePkg.back().angle = end)
			angle = endAngleDeg
		} else {
			angle = startAngleDeg + angleStep*float64(i)
		}
		// Normalize to [0, 360)
		if angle >= 360.0 {
			angle -= 360.0
		}
		if angle < 0 {
			angle += 360.0
		}

		distRow[d.writeIdx] = float32(distMm)
		angRow[d.writeIdx] = float32(angle)
		d.writeIdx++
	}

	d.lastEndAngleDeg = endAngleDeg

	// If rotation complete, emit scan
	if rotationComplete {
		d.emitScan()
	}

	return packetLen
}

func normalizeAngle(deg float64) float64 {
	deg = math.Mod(deg, 360.0)
	if deg < 0 {
		deg += 360.0
	}
	return deg
}

func (d *Device) emitScan() {
	// the rotation just written is complete: hand it over (it becomes the scan Read copies) and write the next
	// rotation into the other buffer
	b := &d.bufs[d.cur]
	b.rows[0] = b.dist[:d.writeIdx] // 2 x count view of the scan: re-slice, no allocation
	b.rows[1] = b.ang[:d.writeIdx]
	d.mu.Lock()
	d.done = d.cur
	d.count = d.writeIdx
	now := time.Now()
	prev := d.lastRotTime
	d.lastRotTime = now
	cb := d.onRead
	points := d.count
	rotationDt := now.Sub(prev)
	calibrating := d.calibrating
	d.mu.Unlock()
	d.cur ^= 1

	if cb != nil {
		cb(b.view)
	}

	if d.motor != nil && rotationDt > 0 {
		if calibrating {
			d.updateCalibration(points)
		} else {
			d.updatePID(points, float32(rotationDt.Seconds()))
		}
	}

	// reset rotation
	d.writeIdx = 0
	d.rotationStarted = false
	d.lastEndAngleDeg = -1
}

func (d *Device) initPID() {
	// Simple PID defaults for point-count control; can be tuned later.
	p := float32(0.001)
	i := float32(0.0005)
	dGain := float32(0.0001)
	d.pid = pid.New1D(p, i, dGain, 0.0, 1.0)
	d.pid.Target = float32(d.targetPoints)
	d.pid.Reset()
}

func (d *Device) updatePID(points int, dt float32) {
	if dt <= 0 || d.targetPoints <= 0 {
		return
	}
	d.pid.Input = float32(points)
	d.pid.Update(dt)
	duty := d.pid.Output
	if duty < 0 {
		duty = 0
	}
	if duty > 1 {
		duty = 1
	}
	if duty == d.currentDuty || d.motor == nil {
		return
	}
	_ = d.motor.Set(duty)
	d.currentDuty = duty
}

// calibrationLoop ramps duty from minDuty up to maxDuty to characterize point counts,
// then sets targetPoints to the average and enables PID control.
func (d *Device) calibrationLoop() {
	if d.motor == nil {
		return
	}
	// Initial slow ramp (~1s) to start receiving data.
	const steps = 20
	stepDur := 50 * time.Millisecond
	for i := 1; i <= steps; i++ {
		select {
		case <-d.ctx.Done():
			return
		default:
		}
		duty := d.minDuty * float32(i) / float32(steps)
		if duty > d.minDuty {
			duty = d.minDuty
		}
		_ = d.motor.Set(duty)
		d.currentDuty = duty
		time.Sleep(stepDur)
	}

	// Sweep up to maxDuty while rotations arrive; updateCalibration records min/max points.
	const sweepSteps = 30
	for i := 0; i <= sweepSteps; i++ {
		select {
		case <-d.ctx.Done():
			return
		default:
		}
		duty := d.minDuty + (d.maxDuty-d.minDuty)*float32(i)/float32(sweepSteps)
		_ = d.motor.Set(duty)
		d.currentDuty = duty
		time.Sleep(100 * time.Millisecond)
	}

	// Wait for potential last rotations at high duty.
	time.Sleep(300 * time.Millisecond)

	d.mu.Lock()
	minPts := d.minPoints
	maxPts := d.maxPoints
	d.calibrating = false
	if minPts > 0 && maxPts > 0 {
		d.targetPoints = (minPts + maxPts) / 2
	}
	d.mu.Unlock()

	if d.targetPoints > 0 {
		d.initPID()
		go d.controlLoop()
	}
}

func (d *Device) updateCalibration(points int) {
	if points <= 0 {
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	// Track the highest count at low duty and lowest count at high duty.
	if d.minPoints == 0 || points > d.minPoints {
		d.minPoints = points
	}
	if d.maxPoints == 0 || points < d.maxPoints {
		d.maxPoints = points
	}
}

// controlLoop periodically nudges duty using PID in case rotations are sparse.
// Only runs when motor is not nil (started from Configure).
func (d *Device) controlLoop() {
	if d.motor == nil {
		return
	}
	ticker := time.NewTicker(200 * time.Millisecond)
	defer ticker.Stop()
	for {
		select {
		case <-d.ctx.Done():
			return
		case <-ticker.C:
			d.mu.Lock()
			points := d.count
			last := d.lastRotTime
			d.mu.Unlock()
			if points == 0 || last.IsZero() {
				continue
			}
			dt := float32(time.Since(last).Seconds())
			if dt <= 0 {
				continue
			}
			d.updatePID(points, dt)
		}
	}
}
