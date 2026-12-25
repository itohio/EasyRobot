package colorscience

import (
	"math"

	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/vec"
)

// XYZ represents CIE XYZ tristimulus values.
type XYZ vec.Vector3D

// LAB represents CIE LAB color values.
type LAB vec.Vector3D

// RGB represents sRGB color values.
type RGB vec.Vector3D

// NewXYZ creates a new XYZ from X, Y, Z values.
func NewXYZ(X, Y, Z float32) XYZ {
	return XYZ{X, Y, Z}
}

// NewLAB creates a new LAB from L, a, b values.
func NewLAB(L, a, b float32) LAB {
	return LAB{L, a, b}
}

// NewRGB creates a new RGB from r, g, b values.
func NewRGB(r, g, b float32) RGB {
	return RGB{r, g, b}
}

// L returns the L component (lightness).
func (lab LAB) L() float32 {
	return float32(lab[0])
}

// A returns the a component (green-red axis).
func (lab LAB) A() float32 {
	return float32(lab[1])
}

// B returns the b component (blue-yellow axis).
func (lab LAB) B() float32 {
	return float32(lab[2])
}

// LAB returns the L, a, b components.
func (lab LAB) LAB() (float32, float32, float32) {
	return float32(lab[0]), float32(lab[1]), float32(lab[2])
}

// R returns the R component.
func (rgb RGB) R() float32 {
	return float32(rgb[0])
}

// G returns the G component.
func (rgb RGB) G() float32 {
	return float32(rgb[1])
}

// B returns the B component.
func (rgb RGB) B() float32 {
	return float32(rgb[2])
}

// RGB returns the r, g, b components.
func (rgb RGB) RGB() (float32, float32, float32) {
	return float32(rgb[0]), float32(rgb[1]), float32(rgb[2])
}

// ToLAB converts XYZ to LAB using the provided white point.
func (xyz XYZ) ToLAB(illuminant WhitePoint) LAB {
	X, Y, Z := vec.Vector3D(xyz).XYZ()
	L, a, b := XYZToLAB(X, Y, Z, illuminant)
	return NewLAB(L, a, b)
}

// ToRGB converts XYZ to RGB.
// out255: if true, return values 0-255; if false, return 0-1.
func (xyz XYZ) ToRGB(out255 bool) RGB {
	X, Y, Z := vec.Vector3D(xyz).XYZ()
	r, g, b := XYZToRGB(X, Y, Z, out255)
	return NewRGB(r, g, b)
}

// ToXYZ converts LAB to XYZ using the provided white point.
func (lab LAB) ToXYZ(illuminant WhitePoint) XYZ {
	L, a, b := lab.LAB()
	X, Y, Z := LABToXYZ(L, a, b, illuminant)
	return NewXYZ(X, Y, Z)
}

// ToRGB converts LAB to RGB using the provided white point.
// out255: if true, return values 0-255; if false, return 0-1.
func (lab LAB) ToRGB(illuminant WhitePoint, out255 bool) RGB {
	return lab.ToXYZ(illuminant).ToRGB(out255)
}

// ToXYZ converts RGB to XYZ.
func (rgb RGB) ToXYZ() XYZ {
	r, g, b := rgb.RGB()
	X, Y, Z := RGBToXYZ(r, g, b)
	return NewXYZ(X, Y, Z)
}

// ToLAB converts RGB to LAB using the provided white point.
func (rgb RGB) ToLAB(illuminant WhitePoint) LAB {
	return rgb.ToXYZ().ToLAB(illuminant)
}

// Luminance returns the luminance (Y component) of the XYZ value.
func (xyz XYZ) Luminance() float32 {
	return xyz[1]
}

// Adapt adapts XYZ values from source white point to destination white point.
// Returns adapted XYZ using the specified adaptation method.
func (xyz XYZ) Adapt(Ws, Wd WhitePoint, method AdaptationMethod) (XYZ, error) {
	X, Y, Z := vec.Vector3D(xyz).XYZ()
	Xa, Ya, Za, err := AdaptXYZ(X, Y, Z, Ws, Wd, method)
	if err != nil {
		return XYZ{}, err
	}
	return NewXYZ(Xa, Ya, Za), nil
}

// DeltaE76 calculates the CIE76 color difference (ΔE) between two LAB color values.
// Formula: ΔE = sqrt((L1-L2)² + (a1-a2)² + (b1-b2)²)
// Uses Vector3D.Distance() for efficient Euclidean distance calculation.
func DeltaE76(lab1, lab2 LAB) float32 {
	return vec.Vector3D(lab1).Distance(vec.Vector3D(lab2))
}

// DeltaE94 calculates the CIE94 color difference (ΔE94) between two LAB color values.
// Reference: https://en.wikipedia.org/wiki/Color_difference#CIE94
// ApplicationType: "graphic" or "textiles" (graphic: K_L=1, K1=0.045, K2=0.015; textiles: K_L=2, K1=0.048, K2=0.014)
func DeltaE94(lab1, lab2 LAB, applicationType string) float32 {
	var (
		K_L, K1, K2 float32
	)
	switch applicationType {
	case "textiles":
		K_L, K1, K2 = 2, 0.048, 0.014
	default: // "graphic", default
		K_L, K1, K2 = 1, 0.045, 0.015
	}
	L1, a1, b1 := lab1.LAB()
	L2, a2, b2 := lab2.LAB()
	dL := L1 - L2
	C1 := float32(hypot(float64(a1), float64(b1)))
	C2 := float32(hypot(float64(a2), float64(b2)))
	dC := C1 - C2
	da := a1 - a2
	db := b1 - b2
	dH2 := da*da + db*db - dC*dC
	if dH2 < 0 {
		dH2 = 0
	}
	Vc := 1 + K1*C1
	Vh := 1 + K2*C1

	return float32(
		hypot3(
			float64(dL)/float64(K_L),
			float64(dC)/float64(Vc),
			float64(float32Sqrt(dH2))/float64(Vh),
		),
	)
}

// DeltaE2000 calculates the CIEDE2000 color difference (ΔE00) between two LAB color values (CIE 142-2001, with the
// kL = kC = kH = 1 weights). It follows G. Sharma, W. Wu and E. N. Dalal, "The CIEDE2000 color-difference formula:
// Implementation notes, supplementary test data, and mathematical observations", Color Research & Application 30(1),
// 2005, and reproduces its 34 test pairs to 1e-4. The arithmetic is float64: the hue and rotation terms lose that
// precision in float32.
func DeltaE2000(lab1, lab2 LAB) float32 {
	L1, a1, b1 := lab1.LAB()
	L2, a2, b2 := lab2.LAB()
	l1, a1d, b1d, l2, a2d, b2d := float64(L1), float64(a1), float64(b1), float64(L2), float64(a2), float64(b2)

	// Chroma: a is stretched by G, more for the less saturated colours.
	cBar := (hypot(a1d, b1d) + hypot(a2d, b2d)) / 2
	g := 0.5 * (1 - math.Sqrt(pow7(cBar)/(pow7(cBar)+pow7(25))))
	a1p, a2p := a1d*(1+g), a2d*(1+g)
	c1p, c2p := hypot(a1p, b1d), hypot(a2p, b2d)
	h1p, h2p := ciede2000Hue(b1d, a1p), ciede2000Hue(b2d, a2p)
	grey := c1p*c2p == 0 // one of the colours has no hue

	dLp := l2 - l1
	dCp := c2p - c1p
	dHp := 2 * math.Sqrt(c1p*c2p) * math.Sin(ciede2000HueDifference(h1p, h2p, grey)*math.Pi/360)
	lBarp := (l1 + l2) / 2
	cBarp := (c1p + c2p) / 2
	hBarp := ciede2000MeanHue(h1p, h2p, grey)

	// Weights, and the rotation term that couples chroma and hue differences in the blues.
	dTheta := 30 * math.Exp(-math.Pow((hBarp-275)/25, 2))
	rc := 2 * math.Sqrt(pow7(cBarp)/(pow7(cBarp)+pow7(25)))
	sl := 1 + 0.015*(lBarp-50)*(lBarp-50)/math.Sqrt(20+(lBarp-50)*(lBarp-50))
	sc := 1 + 0.045*cBarp
	sh := 1 + 0.015*cBarp*ciede2000T(hBarp)
	rt := -math.Sin(2*dTheta*math.Pi/180) * rc

	return float32(math.Sqrt(
		(dLp/sl)*(dLp/sl) + (dCp/sc)*(dCp/sc) + (dHp/sh)*(dHp/sh) + rt*(dCp/sc)*(dHp/sh),
	))
}

func pow7(x float64) float64 {
	x2 := x * x
	return x2 * x2 * x2 * x
}

// ciede2000Hue is the hue angle atan2(b, a) in degrees in [0, 360); 0 for a = b = 0.
func ciede2000Hue(b, a float64) float64 {
	h := math.Atan2(b, a) * 180 / math.Pi
	if h < 0 {
		h += 360
	}
	return h
}

// ciede2000HueTie is the rounding noise in degrees, far above float64's (about 1e-13) and far below any difference the
// colours can make, within which two hues are taken to be exactly opposite: at exactly 180 the formula takes the
// difference as -180 and the mean as the plain mean, and the hues of a colour and its negated a are 180 apart only up
// to rounding (the Sharma test data has such a pair).
const ciede2000HueTie = 1e-9

// ciede2000HueDifference is the hue difference h2p-h1p in degrees wrapped into [-180, 180]; it is 0 when one of the
// colours has no hue (grey).
func ciede2000HueDifference(h1p, h2p float64, grey bool) float64 {
	if grey {
		return 0
	}
	dh := h2p - h1p
	switch {
	case dh > 180+ciede2000HueTie:
		dh -= 360
	case dh < -180-ciede2000HueTie:
		dh += 360
	}
	return dh
}

// ciede2000MeanHue is the mean of the hues h1p and h2p in degrees, taken the short way round the circle; for a grey
// colour it is their sum.
func ciede2000MeanHue(h1p, h2p float64, grey bool) float64 {
	sum := h1p + h2p
	if grey {
		return sum
	}
	if math.Abs(h1p-h2p) > 180+ciede2000HueTie {
		if sum < 360 {
			return (sum + 360) / 2
		}
		return (sum - 360) / 2
	}
	return sum / 2
}

// ciede2000T is the hue weighting term T of the mean hue hBarp in degrees.
func ciede2000T(hBarp float64) float64 {
	deg := math.Pi / 180
	return 1 - 0.17*math.Cos((hBarp-30)*deg) +
		0.24*math.Cos(2*hBarp*deg) +
		0.32*math.Cos((3*hBarp+6)*deg) -
		0.20*math.Cos((4*hBarp-63)*deg)
}

// --- Helpers ---

func hypot(x, y float64) float64 {
	return math.Sqrt(x*x + y*y)
}

func hypot3(x, y, z float64) float64 {
	return math.Sqrt(x*x + y*y + z*z)
}

func float32Sqrt(x float32) float32 {
	if x < 0 {
		return 0
	}
	return math32.Sqrt(x)
}
