package xwpftb

import (
	"encoding/binary"
	"log/slog"
	"math"
	"time"

	"github.com/itohio/EasyRobot/x/math/mat"
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
)

// The measurement data of a frame: the bytes after the 0x55 0xAA header, from the type to the end angle (the checksum after it is verified already).
// [0] type (0x23), [1] data length (0x10), [2-3] speed, [4-5] start angle, [6-53] 16 points of distance_L, distance_H, intensity, [54-55] end angle.
const (
	// measurementsPerSlice is the number of points a frame carries.
	measurementsPerSlice = 16
	// bytesPerPoint is the size of a point: distance low byte, distance high byte, intensity.
	bytesPerPoint = 3
	// speedOffset, startAngleOffset, pointsOffset and endAngleOffset are the positions of the fields in the measurement data.
	speedOffset      = 2
	startAngleOffset = 4
	pointsOffset     = 6
	endAngleOffset   = pointsOffset + measurementsPerSlice*bytesPerPoint
	// measurementDataLen is the length of the measurement data: up to and including the end angle.
	measurementDataLen = endAngleOffset + 2
	// angleOffsetRaw is the raw value of an angle of 0 degrees; angleHighMask keeps the bits of the high byte that belong to the angle.
	angleOffsetRaw = 0x2000
	angleHighMask  = 0x7F
	// centidegrees is the number of angle units in a degree.
	centidegrees = 100.0
	// distanceHighMask keeps the bits of the high byte that belong to the distance; distanceUnitMm is the length of a distance unit.
	distanceHighMask = 0x3F
	distanceUnitMm   = 0.1
)

// consumeMeasurement decodes the measurement data of a verified frame: the angles of its 16 points are spread from the start to the end angle, the points
// are stored in the rotation being assembled, and the 15th slice completes the rotation. Data shorter than a measurement is dropped.
func (d *Device) consumeMeasurement(data []byte) {
	if len(data) < measurementDataLen {
		slog.Warn("XWPFTB measurement data too short",
			"data_len", len(data),
			"expected", measurementDataLen,
		)
		return
	}

	speed := binary.LittleEndian.Uint16(data[speedOffset:])
	startAngleDeg := decodeAngleDeg(data[startAngleOffset], data[startAngleOffset+1])
	endAngleDeg := decodeAngleDeg(data[endAngleOffset], data[endAngleOffset+1])

	slog.Debug("XWPFTB measurement header",
		"speed", speed,
		"start_angle_deg", startAngleDeg,
		"end_angle_deg", endAngleDeg,
	)

	stepDeg := sliceStepDeg(startAngleDeg, endAngleDeg)
	if !d.writeSlice(data, startAngleDeg, stepDeg) {
		return
	}

	slog.Debug("XWPFTB measurement processed",
		"points_added", measurementsPerSlice,
		"total_points", measurementsPerSlice,
		"write_idx", d.writeIdx,
		"start_angle_deg", startAngleDeg,
		"end_angle_deg", endAngleDeg,
		"step_deg", stepDeg,
	)

	d.slicesInRotate++
	if d.slicesInRotate < slicesPerRotation {
		slog.Debug("XWPFTB slice added to rotation",
			"slices_in_rotate", d.slicesInRotate,
			"points_so_far", d.writeIdx,
			"slices_needed", slicesPerRotation,
		)
		return
	}
	d.completeRotation()
}

// decodeAngleDeg returns the angle of a field of two bytes, low first, in degrees: a 15-bit value in 0.01 degrees from an offset of 0x2000.
func decodeAngleDeg(low, high byte) float64 {
	raw := uint16(low) | (uint16(high&angleHighMask) << 8)
	return float64(int16(raw)-angleOffsetRaw) / centidegrees
}

// decodeDistanceMm returns the distance of a point's two bytes, low first, in millimetres: a 14-bit value in 0.1 mm.
func decodeDistanceMm(low, high byte) float64 {
	raw := uint16(low) | ((uint16(high) & distanceHighMask) << 8)
	return float64(raw) * distanceUnitMm
}

// sliceStepDeg returns the angle between the points of a slice that runs from the start to the end angle, through 360 degrees if the end is below the
// start; the points are spread evenly from the start, so the last is a step short of the end.
func sliceStepDeg(startAngleDeg, endAngleDeg float64) float64 {
	angleSpan := endAngleDeg - startAngleDeg
	if angleSpan < 0 {
		angleSpan += 360.0
	}
	return angleSpan / float64(measurementsPerSlice)
}

// pointAngleDeg returns the angle of point i of a slice, wrapped into [0, 360).
func pointAngleDeg(startAngleDeg, stepDeg float64, i int) float64 {
	angle := startAngleDeg + stepDeg*float64(i)
	angle = math.Mod(angle, 360.0)
	if angle < 0 {
		angle += 360.0
	}
	return angle
}

// writeSlice stores the slice's 16 points, distance and angle, in the rotation being assembled. If the rotation is full it is thrown away, the points
// of the slice already stored with it, and false is returned.
func (d *Device) writeSlice(data []byte, startAngleDeg, stepDeg float64) bool {
	distRow := d.mat2xN[0][:]
	angRow := d.mat2xN[1][:]
	for i := 0; i < measurementsPerSlice; i++ {
		if d.writeIdx >= d.maxSamples {
			slog.Warn("XWPFTB write index overflow",
				"write_idx", d.writeIdx,
				"max_samples", d.maxSamples,
				"points_in_slice", measurementsPerSlice,
				"slices_in_rotate", d.slicesInRotate,
			)
			d.slicesInRotate = 0
			d.writeIdx = 0
			return false
		}
		offset := pointsOffset + i*bytesPerPoint
		distRow[d.writeIdx] = float32(decodeDistanceMm(data[offset], data[offset+1]))
		angRow[d.writeIdx] = float32(pointAngleDeg(startAngleDeg, stepDeg, i))
		d.writeIdx++
	}
	return true
}

// slicesPerRotation is the number of frames that make a full rotation.
const slicesPerRotation = 15

// completedScan is a rotation that has been assembled: the 2 x count view of the matrix, the callback to give it to, and what the motor control needs.
type completedScan struct {
	view        mat.Matrix
	onRead      func(matTypes.Matrix)
	rotationDt  time.Duration
	calibrating bool
}

// completeRotation hands the assembled rotation to the callback, steers the motor from it, and starts the next rotation.
func (d *Device) completeRotation() {
	scan := d.publishRotation()
	points := scan.view.Cols()

	slog.Info("XWPFTB rotation complete",
		"points", points,
		"slices", d.slicesInRotate,
		"rotation_dt_ms", scan.rotationDt.Milliseconds(),
		"calibrating", scan.calibrating,
	)

	if scan.onRead != nil {
		scan.onRead(scan.view)
	} else {
		slog.Warn("XWPFTB no callback registered for rotation complete")
	}

	if d.motor != nil && scan.rotationDt > 0 {
		if scan.calibrating {
			d.updateCalibration(points)
		} else {
			d.updatePID(points, float32(scan.rotationDt.Seconds()))
		}
	}

	d.slicesInRotate = 0
	d.writeIdx = 0
}

// publishRotation makes the points written the latest scan, under the lock the readers take, and notes the time of the rotation.
func (d *Device) publishRotation() completedScan {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.count = d.writeIdx
	now := time.Now()
	prev := d.lastRotTime
	d.lastRotTime = now
	// prepare view of size 2 x count (re-slice; zero-alloc)
	view := d.mat2xN.View().(mat.Matrix)
	view[0] = view[0][:d.count]
	view[1] = view[1][:d.count]
	return completedScan{view: view, onRead: d.onRead, rotationDt: now.Sub(prev), calibrating: d.calibrating}
}
