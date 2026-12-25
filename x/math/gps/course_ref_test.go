package gps

import (
	"math"
	"testing"
)

// Course of a short baseline against the great-circle initial bearing in float64:
// atan2(sin dlon cos lat2, cos lat1 sin lat2 - sin lat1 cos lat2 cos dlon). Across the antimeridian the longitude
// difference is taken the short way round: 179 to -179 is 2 degrees east, not 358 west.
func TestCourseOfAShortBaseline(t *testing.T) {
	defer deadline(t)()
	for _, c := range [][4]float64{
		{54.6872, 25.2797, 54.6962, 25.2937}, // north-east, Vilnius
		{54.6872, 25.2797, 54.6772, 25.2597}, // south-west
		{0, 179, 0, -179},                    // east over the antimeridian
		{0, -179, 0, 179},                    // west over it
		{60, 179.5, 60.05, -179.5},           // north-east over it
		{-45, -179.9, -45.01, 179.9},         // south-west over it
	} {
		p1, p2 := c[0]*math.Pi/180, c[2]*math.Pi/180
		dl := math.Remainder(c[3]-c[1], 360) * math.Pi / 180
		want := math.Mod(math.Atan2(math.Sin(dl)*math.Cos(p2), math.Cos(p1)*math.Sin(p2)-math.Sin(p1)*math.Cos(p2)*math.Cos(dl))*180/math.Pi+360, 360)
		got := float64(CourseAndDistanceBetween(float32(c[0]), float32(c[1]), float32(c[2]), float32(c[3])).Course())
		d := math.Abs(got - want)
		if d > 180 {
			d = 360 - d
		}
		if d > 0.5 {
			t.Errorf("course %v = %.2f, want %.2f", c, got, want)
		}
	}
}
