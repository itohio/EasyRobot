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

	px := pose[0]
	py := pose[1]
	heading := pose[2]

	// Convert world coordinates to grid coordinates
	gridX := (px - mapOriginX) / mapResolution
	gridY := (py - mapOriginY) / mapResolution

	mapRows := len(mapGrid)
	mapCols := len(mapGrid[0])

	startX := int(gridX)
	startY := int(gridY)

	// Check bounds
	if startX < 0 || startX >= mapCols || startY < 0 || startY >= mapRows {
		return logOddsMap
	}

	// Compute ray direction
	rayAngleAbs := heading + rayAngle
	dirX := math32.Cos(rayAngleAbs)
	dirY := math32.Sin(rayAngleAbs)

	logOddsMap = ensureLogOdds(mapGrid, logOddsMap)

	// Clamp measurement to max range
	if measurement > maxRange {
		measurement = maxRange
	}

	// Compute cells along ray using Bresenham
	maxRangeGrid := maxRange / mapResolution
	endGridX := gridX + dirX*maxRangeGrid
	endGridY := gridY + dirY*maxRangeGrid
	endX := int(endGridX)
	endY := int(endGridY)

	dx := absInt(endX - startX)
	dy := absInt(endY - startY)
	sx := 1
	sy := 1

	if endX < startX {
		sx = -1
	}
	if endY < startY {
		sy = -1
	}

	err := dx - dy
	x := startX
	y := startY

	measurementGrid := measurement / mapResolution

	distanceGrid := float32(0)

	for {
		// Check bounds
		if x < 0 || x >= mapCols || y < 0 || y >= mapRows {
			break
		}

		// Check if we've reached measurement distance
		if distanceGrid >= measurementGrid {
			// At or beyond measurement - mark as occupied if at measurement point
			if distanceGrid <= measurementGrid+defaultBeta {
				addLogOdds(&logOddsMap[y][x], occupiedDelta)
			}
			break
		}

		// Free space along ray (before measurement point)
		addLogOdds(&logOddsMap[y][x], freeDelta)

		// Check if we've reached the end
		if x == endX && y == endY {
			break
		}

		e2 := 2 * err

		if e2 > -dy {
			err -= dy
			x += sx
		}

		if e2 < dx {
			err += dx
			y += sy
		}

		// Update distance (approximate: one cell step)
		distanceGrid += 1.0
	}

	return logOddsMap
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
