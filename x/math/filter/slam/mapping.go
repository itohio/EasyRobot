package slam

import (
	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/mat"
	"github.com/itohio/EasyRobot/x/math/vec"
)

const (
	// Inverse sensor model parameters
	defaultPFree     = float32(0.3)  // Probability of free space along ray
	defaultPOccupied = float32(0.7)  // Probability of occupied at measurement
	defaultPPrior    = float32(0.5)  // Prior probability (unknown)
	defaultAlpha     = float32(1.0)  // Sensor model parameter (free space)
	defaultBeta      = float32(0.05) // Sensor model parameter (occupied)
)

const (
	// logOddsClamp bounds the log-odds of a cell to [-logOddsClamp, logOddsClamp],
	// so that a cell hit many times can still be revised.
	logOddsClamp = float32(10.0)
	// probFloor and probCeil keep the log-odds of an initial map finite: a
	// probability of 0 or 1 is read as 0.01 or 0.99.
	probFloor = float32(0.01)
	probCeil  = float32(0.99)
)

// Log-odds added to a cell relative to the prior: a cell on the ray before the
// measurement is evidence of free space, the cell at the measurement of an
// occupied one.
var (
	freeDelta     = logOdds(defaultPFree) - logOdds(defaultPPrior)
	occupiedDelta = logOdds(defaultPOccupied) - logOdds(defaultPPrior)
)

// logOdds returns log(p / (1 - p)).
func logOdds(p float32) float32 {
	return math32.Log(p / (1.0 - p))
}

// addLogOdds adds delta to the cell and clamps the result to the log-odds bounds.
func addLogOdds(cell *float32, delta float32) {
	*cell += delta
	if *cell > logOddsClamp {
		*cell = logOddsClamp
	}
	if *cell < -logOddsClamp {
		*cell = -logOddsClamp
	}
}

// logOddsFromMap returns the log-odds of every cell of an occupancy grid, with
// probabilities limited to [probFloor, probCeil].
func logOddsFromMap(mapGrid mat.Matrix) mat.Matrix {
	lo := mat.New(len(mapGrid), len(mapGrid[0]))
	for i := range mapGrid {
		for j := range mapGrid[i] {
			p := mapGrid[i][j]
			if p < probFloor {
				p = probFloor
			}
			if p > probCeil {
				p = probCeil
			}
			lo[i][j] = logOdds(p)
		}
	}
	return lo
}

// ensureLogOdds returns logOddsMap if it has the shape of mapGrid, else a new
// log-odds map made from mapGrid.
func ensureLogOdds(mapGrid, logOddsMap mat.Matrix) mat.Matrix {
	if logOddsMap == nil || len(logOddsMap) != len(mapGrid) || len(logOddsMap[0]) != len(mapGrid[0]) {
		return logOddsFromMap(mapGrid)
	}
	return logOddsMap
}

// InverseSensorModel applies inverse sensor model to update occupancy grid.
// Uses log-odds representation for numerical stability and efficiency.
//
// Parameters:
//   - mapGrid: Occupancy grid map (rows x cols)
//   - pose: Robot pose [px, py, heading]
//   - rayAngle: Ray angle relative to robot heading (radians)
//   - measurement: Distance measurement (meters)
//   - mapResolution: Grid cell size in meters
//   - mapOriginX: Map origin X coordinate (meters)
//   - mapOriginY: Map origin Y coordinate (meters)
//   - maxRange: Maximum sensor range (meters)
//   - logOddsMap: Log-odds representation of map (can be nil, will create if needed)
func InverseSensorModel(
	mapGrid mat.Matrix,
	pose vec.Vector,
	rayAngle float32,
	measurement float32,
	mapResolution, mapOriginX, mapOriginY, maxRange float32,
	logOddsMap mat.Matrix,
) mat.Matrix {
	if len(pose) < 3 {
		return logOddsMap
	}

	mapRows := len(mapGrid)
	mapCols := len(mapGrid[0])

	gridX := (pose[0] - mapOriginX) / mapResolution
	gridY := (pose[1] - mapOriginY) / mapResolution
	if !inGrid(int(gridX), int(gridY), mapRows, mapCols) {
		return logOddsMap
	}

	logOddsMap = ensureLogOdds(mapGrid, logOddsMap)

	ray := newRay(gridX, gridY, pose[2]+rayAngle, maxRange/mapResolution)
	if measurement > maxRange {
		measurement = maxRange
	}
	traceRay(logOddsMap, ray, measurement/mapResolution)

	return logOddsMap
}

// inGrid reports whether cell (x, y) is on a map of rows x cols cells.
func inGrid(x, y, rows, cols int) bool {
	return x >= 0 && x < cols && y >= 0 && y < rows
}

// ray walks the cells from a start cell to an end cell with Bresenham's line
// algorithm.
type ray struct {
	x, y       int // current cell
	endX, endY int
	dx, dy     int // absolute cell distance to the end
	sx, sy     int // step direction, +1 or -1
	err        int // Bresenham error term
}

// newRay returns the ray that starts at grid position (gridX, gridY) and goes
// lengthGrid cells in direction angle (radians, absolute).
func newRay(gridX, gridY, angle, lengthGrid float32) ray {
	r := ray{
		x:    int(gridX),
		y:    int(gridY),
		endX: int(gridX + math32.Cos(angle)*lengthGrid),
		endY: int(gridY + math32.Sin(angle)*lengthGrid),
		sx:   1,
		sy:   1,
	}
	r.dx = absInt(r.endX - r.x)
	r.dy = absInt(r.endY - r.y)
	if r.endX < r.x {
		r.sx = -1
	}
	if r.endY < r.y {
		r.sy = -1
	}
	r.err = r.dx - r.dy
	return r
}

// atEnd reports whether the ray is on its end cell.
func (r *ray) atEnd() bool {
	return r.x == r.endX && r.y == r.endY
}

// advance moves the ray to the next cell.
func (r *ray) advance() {
	e2 := 2 * r.err
	if e2 > -r.dy {
		r.err -= r.dy
		r.x += r.sx
	}
	if e2 < r.dx {
		r.err += r.dx
		r.y += r.sy
	}
}

// traceRay marks the cells of the ray as free until it reaches measurementGrid
// (in cells, one per step), the end of the ray or the edge of the map. If it
// stops on the measurement, within defaultBeta of it, it marks that cell as occupied.
func traceRay(logOddsMap mat.Matrix, r ray, measurementGrid float32) {
	rows := len(logOddsMap)
	cols := len(logOddsMap[0])
	for distanceGrid := float32(0); inGrid(r.x, r.y, rows, cols); distanceGrid++ {
		cell := &logOddsMap[r.y][r.x]
		if distanceGrid >= measurementGrid {
			if distanceGrid <= measurementGrid+defaultBeta {
				addLogOdds(cell, occupiedDelta)
			}
			return
		}
		addLogOdds(cell, freeDelta)
		if r.atEnd() {
			return
		}
		r.advance()
	}
}

// absInt returns absolute value of an integer.
func absInt(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

// LogOddsToProbability converts log-odds to probability.
func LogOddsToProbability(logOdds float32) float32 {
	return 1.0 / (1.0 + math32.Exp(-logOdds))
}

// UpdateMapFromLogOdds updates occupancy grid from log-odds map.
func UpdateMapFromLogOdds(mapGrid mat.Matrix, logOddsMap mat.Matrix) {
	mapRows := len(mapGrid)
	mapCols := len(mapGrid[0])

	for i := 0; i < mapRows; i++ {
		for j := 0; j < mapCols; j++ {
			mapGrid[i][j] = LogOddsToProbability(logOddsMap[i][j])
		}
	}
}

// InverseSensorModelAll applies inverse sensor model to all rays.
// Updates map from all measurements.
func InverseSensorModelAll(
	mapGrid mat.Matrix,
	pose vec.Vector,
	rayAngles vec.Vector,
	measurements vec.Vector,
	mapResolution, mapOriginX, mapOriginY, maxRange float32,
	logOddsMap mat.Matrix,
) mat.Matrix {
	if len(rayAngles) != len(measurements) {
		return logOddsMap
	}

	numRays := len(rayAngles)

	logOddsMap = ensureLogOdds(mapGrid, logOddsMap)

	// Update map from each ray
	for i := 0; i < numRays; i++ {
		logOddsMap = InverseSensorModel(
			mapGrid, pose, rayAngles[i], measurements[i],
			mapResolution, mapOriginX, mapOriginY, maxRange,
			logOddsMap,
		)
	}

	// Update occupancy grid from log-odds
	UpdateMapFromLogOdds(mapGrid, logOddsMap)

	return logOddsMap
}
