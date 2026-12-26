package colorscience

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

// Package convention: XYZ is on the 0-100 scale (ComputeXYZ normalises Y of the white to 100, the white points
// are 95.047/100/108.883 ..., SPEC.md builds XYZ with NewXYZ(95.0, 100.0, 108.88) and calls ToRGB on it).
// References computed in double precision from IEC 61966-2-1 (matrix and 0.0031308 companding), rounded to 3 places.

func TestXYZToRGB_ReferenceValues(t *testing.T) {
	grey := func(y float32) XYZ { return NewXYZ(y*0.95047, y, y*1.08883) }
	cases := []struct {
		name string
		xyz  XYZ
		want [3]float32 // sRGB, 0-255
	}{
		{"D65 white", NewXYZ(95.047, 100, 108.883), [3]float32{255, 255, 254.981}},
		{"18.4% grey", grey(18.4), [3]float32{118.857, 118.861, 118.848}},
		{"red primary", NewXYZ(41.24, 21.26, 1.93), [3]float32{254.999, 0.071, 0.001}},
		{"green primary", NewXYZ(35.76, 71.52, 11.92), [3]float32{0, 255, 0.039}},
		{"blue primary", NewXYZ(18.05, 7.22, 95.05), [3]float32{0.076, 0, 255}},
		{"inside the gamut", NewXYZ(0.5, 0.6, 0.9), [3]float32{8.211, 19.567, 22.999}},
		{"out of gamut is clipped", NewXYZ(20, 30, 40), [3]float32{0, 166.83, 164.3}},
	}
	for _, c := range cases {
		got := c.xyz.ToRGB(true)
		for i := range got {
			assert.InDelta(t, c.want[i], got[i], 1.5, "%s channel %d", c.name, i)
		}
	}
}

func TestXYZToRGB_UnitRangeIsOutput255Over255(t *testing.T) {
	xyz := grey(18.4)
	u, b := xyz.ToRGB(false), xyz.ToRGB(true)
	for i := range u {
		assert.InDelta(t, b[i]/255, u[i], 1e-4, "channel %d", i)
	}
}

func grey(y float32) XYZ { return NewXYZ(y*0.95047, y, y*1.08883) }

// RGB -> XYZ -> LAB must use the same 0-100 XYZ scale as the white points, so white is L*=100.
func TestRGB_ToXYZ_IsOn100Scale(t *testing.T) {
	X, Y, Z := RGBToXYZ(1, 1, 1)
	assert.InDelta(t, 95.047, X, 0.1)
	assert.InDelta(t, 100, Y, 0.1)
	assert.InDelta(t, 108.883, Z, 0.1)

	lab := NewRGB(1, 1, 1).ToLAB(WhitePointD65_2)
	assert.InDelta(t, 100, lab.L(), 0.05)
	assert.InDelta(t, 0, lab.A(), 0.05)
	assert.InDelta(t, 0, lab.B(), 0.05)

	// sRGB 0.5 grey: linear 0.21404 -> Y = 21.404, L* = 53.585
	lab = NewRGB(0.5, 0.5, 0.5).ToLAB(WhitePointD65_2)
	assert.InDelta(t, 53.585, lab.L(), 0.05)
}
