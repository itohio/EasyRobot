package colorscience

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/vec"
)

// WhitePoint represents a CIE XYZ white point.
type WhitePoint vec.Vector3D

// Standard white point constants.
var (
	// D50/10 degree observer
	WhitePointD50_10 = WhitePoint{96.72, 100.000, 81.43}
	// D55/10 degree observer
	WhitePointD55_10 = WhitePoint{95.682, 100.000, 92.149}
	// D65/10 degree observer (standard for sRGB)
	WhitePointD65_10 = WhitePoint{94.81, 100.000, 107.32}
	// D75/10 degree observer
	WhitePointD75_10 = WhitePoint{94.972, 100.000, 122.638}
	// D50/2 degree observer
	WhitePointD50_2 = WhitePoint{96.422, 100.000, 82.521}
	// D65/2 degree observer
	WhitePointD65_2 = WhitePoint{95.047, 100.000, 108.883}
	// D75/2 degree observer
	WhitePointD75_2 = WhitePoint{94.972, 100.000, 122.638}
	// Illuminant A
	WhitePointA = WhitePoint{109.850, 100.000, 35.585}
	// Illuminant B
	WhitePointB = WhitePoint{99.092, 100.000, 85.313}
	// Illuminant C
	WhitePointC = WhitePoint{98.074, 100.000, 118.232}
	// Illuminant E
	WhitePointE = WhitePoint{100.000, 100.000, 100.000}
	// F1
	WhitePointF1 = WhitePoint{92.834, 100.000, 103.665}
	// F2
	WhitePointF2 = WhitePoint{99.187, 100.000, 67.395}
	// F3
	WhitePointF3 = WhitePoint{103.754, 100.000, 49.861}
	// F4
	WhitePointF4 = WhitePoint{109.147, 100.000, 38.813}
	// F5
	WhitePointF5 = WhitePoint{90.872, 100.000, 98.723}
	// F6
	WhitePointF6 = WhitePoint{97.309, 100.000, 60.188}
	// F7
	WhitePointF7 = WhitePoint{95.044, 100.000, 108.755}
	// F8
	WhitePointF8 = WhitePoint{96.413, 100.000, 82.333}
	// F9
	WhitePointF9 = WhitePoint{100.365, 100.000, 67.868}
	// F10
	WhitePointF10 = WhitePoint{96.174, 100.000, 108.882}
	// F11
	WhitePointF11 = WhitePoint{100.966, 100.000, 64.370}
	// F12
	WhitePointF12 = WhitePoint{108.046, 100.000, 39.228}
	// Common white LEDs
	WhitePointLED_CW_6500K  = WhitePoint{95.04, 100.0, 108.88}
	WhitePointLED_NW_4300K  = WhitePoint{97.0, 100.0, 92.0}
	WhitePointLED_WW_3000K  = WhitePoint{98.5, 100.0, 67.0}
	WhitePointLED_VWW_2200K = WhitePoint{103.0, 100.0, 50.0}
)

// XYZ returns the XYZ components of the white point.
func (wp WhitePoint) XYZ() (float32, float32, float32) {
	return float32(wp[0]), float32(wp[1]), float32(wp[2])
}

// daylightWhitePoints are the white points of the daylight illuminants for the 2° and the 10° observer. D55 has no
// 2° white point defined (the zero WhitePoint).
var daylightWhitePoints = map[string][2]WhitePoint{
	"D50": {WhitePointD50_2, WhitePointD50_10},
	"D55": {WhitePoint{}, WhitePointD55_10},
	"D65": {WhitePointD65_2, WhitePointD65_10},
	"D75": {WhitePointD75_2, WhitePointD75_10},
}

// fixedWhitePoints are the white points that do not depend on the observer.
var fixedWhitePoints = map[string]WhitePoint{
	"A": WhitePointA, "B": WhitePointB, "C": WhitePointC, "E": WhitePointE,
	"F1": WhitePointF1, "F2": WhitePointF2, "F3": WhitePointF3, "F4": WhitePointF4, "F5": WhitePointF5, "F6": WhitePointF6,
	"F7": WhitePointF7, "F8": WhitePointF8, "F9": WhitePointF9, "F10": WhitePointF10, "F11": WhitePointF11, "F12": WhitePointF12,
	"LED_CW_6500K": WhitePointLED_CW_6500K, "LED_NW_4300K": WhitePointLED_NW_4300K,
	"LED_WW_3000K": WhitePointLED_WW_3000K, "LED_VWW_2200K": WhitePointLED_VWW_2200K,
}

// getWhitePointForIlluminant returns the white point for the given canonical illuminant name (see
// canonicalIlluminantName) and observer; any observer but the 2° one gets the 10° white point. It fails for a name it has
// no white point for, and for D55 with the 2° observer, which has none.
func getWhitePointForIlluminant(illuminantName string, observer ObserverType) (WhitePoint, error) {
	if wp, ok := fixedWhitePoints[illuminantName]; ok {
		return wp, nil
	}
	pair, ok := daylightWhitePoints[illuminantName]
	if !ok {
		return WhitePoint{}, fmt.Errorf("no white point for illuminant %q", illuminantName)
	}
	if observer == Observer2Deg {
		if pair[0] == (WhitePoint{}) {
			return WhitePoint{}, fmt.Errorf("no 2° white point for illuminant %q", illuminantName)
		}
		return pair[0], nil
	}
	return pair[1], nil
}
