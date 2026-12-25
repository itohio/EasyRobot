package gps

import (
	"github.com/chewxy/math32"
	mat "github.com/itohio/EasyRobot/x/math/mat"
	"github.com/itohio/EasyRobot/x/math/vec"
)

// Trilateration performs trilateration using three known points and their distances to an unknown point.
// P1, P2, P3 are ECEF coordinates of the three known points.
// DistA, DistB, DistC are distances from the unknown point to P1, P2, P3 respectively.
// Returns the ECEF coordinates of the unknown point. Three spheres meet in two points, mirror images in the plane of
// P1, P2 and P3; the one returned is on the side the cross product (P2-P1) x (P3-P1) points to. If the distances are
// too short for the spheres to meet, the point in that plane nearest to them is returned. P1, P2 and P3 on a line,
// or P1 and P2 the same, return the zero ECEF.
func Trilateration(P1, P2, P3 ECEF, DistA, DistB, DistC float32) ECEF {
	// Use stack arrays for temporary calculations (no allocations)
	var P2P1, P3P1, ex, ey, iex, P3P1MinusIex vec.Vector3D

	// Transform to get circle 1 at origin
	// Transform to get circle 2 on x axis
	P2P1 = vec.Vector3D(P2)
	P2P1 = P2P1.Sub(vec.Vector3D(P1)).(vec.Vector3D)

	// Normalize P2P1 to get ex
	normP2P1 := P2P1.Magnitude()
	if normP2P1 == 0 {
		return ECEF{} // Invalid: P1 and P2 are the same point
	}

	ex = P2P1.Normal().(vec.Vector3D)

	// Calculate i (dot product of ex with P3-P1)
	P3P1 = vec.Vector3D(P3)
	P3P1 = P3P1.Sub(vec.Vector3D(P1)).(vec.Vector3D)

	i := ex.Dot(P3P1)

	// Calculate ey
	iex = ex.MulC(i).(vec.Vector3D)

	P3P1MinusIex = P3P1.Sub(iex).(vec.Vector3D)

	normP3P1MinusIex := P3P1MinusIex.Magnitude()
	if normP3P1MinusIex == 0 {
		return ECEF{} // Invalid: P3 is collinear with P1 and P2
	}

	ey = P3P1MinusIex.Normal().(vec.Vector3D)

	d := normP2P1
	j := ey.Dot(P3P1)

	// Calculate x and y in the transformed coordinate system
	x := (DistA*DistA - DistB*DistB + d*d) / (2.0 * d)
	y := (DistA*DistA-DistC*DistC+i*i+j*j)/(2.0*j) - (i * x / j)

	// The spheres meet in two points, mirror images in the plane of P1, P2, P3; this is the one on the side of
	// ez = ex x ey. Ranges that do not quite meet (noise) give no real z: the point in the plane nearest to them.
	z := math32.Sqrt(math32.Max(0, DistA*DistA-x*x-y*y))
	ez := ex.Cross(ey).(vec.Vector3D)

	// Transform back to ECEF coordinates using vector operations
	var result vec.Vector3D
	result = vec.Vector3D(P1)
	result = result.Add(ex.MulC(x).(vec.Vector3D)).(vec.Vector3D)
	result = result.Add(ey.MulC(y).(vec.Vector3D)).(vec.Vector3D)
	result = result.Add(ez.MulC(z).(vec.Vector3D)).(vec.Vector3D)

	return ECEF(result)
}

// Multilateration performs multilateration using multiple known points and their distances.
// points is a slice of (Coord, ECEF) pairs where Coord is the geographic coordinate
// and ECEF is the corresponding ECEF coordinate.
// distances is a slice of distances from the unknown point to each known point.
// Returns the ECEF coordinates of the unknown point.
// Requires at least 3 points. Three points use Trilateration; four or more are solved in the least-squares sense
// from the linearised sphere equations (the anchors must not all lie in one plane).
func Multilateration(points []struct {
	Coord Coord
	ECEF  ECEF
}, distances []float32) (ECEF, error) {
	if len(points) < 3 {
		return ECEF{}, ErrInsufficientPoints
	}
	if len(points) != len(distances) {
		return ECEF{}, ErrMismatchedLengths
	}

	// For 3 points, use trilateration
	if len(points) == 3 {
		return Trilateration(
			points[0].ECEF,
			points[1].ECEF,
			points[2].ECEF,
			distances[0],
			distances[1],
			distances[2],
		), nil
	}

	// For more than 3 points, use least squares multilateration
	return multilaterationLS(points, distances)
}

// multilaterationLS performs multilateration using least squares method.
func multilaterationLS(points []struct {
	Coord Coord
	ECEF  ECEF
}, distances []float32) (ECEF, error) {
	n := len(points)
	if n < 3 {
		return ECEF{}, ErrInsufficientPoints
	}

	// Subtract the first sphere |x-P0|^2 = d0^2 from the others |x-Pi|^2 = di^2: with x' = x-P0 and qi = Pi-P0,
	// 2 qi . x' = |qi|^2 - di^2 + d0^2, linear in x'. Working relative to P0 keeps the squares small (an ECEF position is
	// 6.4e6 m out, its square beyond float32's 24 bits).
	A := mat.New(n-1, 3)
	b := mat.New(n-1, 1)

	for i := range n - 1 {
		q := vec.Vector3D(points[i+1].ECEF).Sub(vec.Vector3D(points[0].ECEF)).(vec.Vector3D)
		A[i][0] = 2.0 * q[0]
		A[i][1] = 2.0 * q[1]
		A[i][2] = 2.0 * q[2]
		b[i][0] = q.SumSqr() - distances[i+1]*distances[i+1] + distances[0]*distances[0]
	}

	// Solve using pseudo-inverse: x' = A^+ * b
	// Calculate pseudo-inverse of A
	APlus := mat.New(3, n-1)
	if err := A.PseudoInverse(APlus); err != nil {
		return ECEF{}, err
	}

	// Calculate x = A^+ * b
	x := mat.New(3, 1)
	x.Mul(APlus, b)

	p0 := points[0].ECEF
	return ECEF{
		p0[0] + x[0][0],
		p0[1] + x[1][0],
		p0[2] + x[2][0],
	}, nil
}
