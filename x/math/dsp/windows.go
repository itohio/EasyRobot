package dsp

import (
	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/mat"
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// WindowType represents different window function types
type WindowType int

const (
	// Rectangular is the all-ones window: applying it multiplies by 1 and leaves the signal unchanged; CreateWindowVector and CreateWindowMatrix return ones for it.
	Rectangular WindowType = iota
	// Sine multiplies sample i by sin(pi*i/(N-1)).
	Sine
	// Lanczos multiplies sample i by the sinc of (2i/(N-1) - 1).
	Lanczos
	// Triangular multiplies by a triangle that is 1 at the centre and 0 at both ends.
	Triangular
	// Hann multiplies sample i by 0.5*(1 - cos(2*pi*i/(N-1))).
	Hann
	// BartlettHann multiplies by the Bartlett-Hann window: 0.62 - 0.48*|i/(N-1) - 0.5| - 0.38*cos(2*pi*i/(N-1)).
	BartlettHann
	// Hamming multiplies sample i by 0.54 - 0.46*cos(2*pi*i/(N-1)).
	Hamming
	// Blackman multiplies by the three-term Blackman window with coefficients 0.42, 0.5 and 0.08.
	Blackman
	// BlackmanHarris multiplies by the four-term Blackman-Harris window (0.35875, 0.48829, 0.14128, 0.01168).
	BlackmanHarris
	// Nuttall multiplies by the four-term Nuttall window (0.355768, 0.487396, 0.144232, 0.012604).
	Nuttall
	// BlackmanNuttall multiplies by the four-term Blackman-Nuttall window (0.3635819, 0.4891775, 0.1365995, 0.0106411).
	BlackmanNuttall
	// FlatTop multiplies by the five-term flat-top window (0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368).
	FlatTop
	// Gaussian multiplies by a Gaussian centred on the window; WindowParams.Param is sigma relative to half the window length, and a value <= 0 selects 0.5.
	Gaussian
	// Tukey multiplies by a tapered-cosine window; WindowParams.Param is alpha, the tapered fraction of the length: <= 0 leaves the data unchanged (rectangular taper), >= 1 gives Hann.
	Tukey
)

// WindowParams holds window function parameters
type WindowParams struct {
	Type  WindowType
	Param float32 // Used for Gaussian (sigma) and Tukey (alpha) windows
}

// ApplyWindowVector applies a window function to a vector in-place. A vector of one sample is left unchanged: the
// window of length 1 is 1 for every type.
func ApplyWindowVector(v vecTypes.Vector, params WindowParams) {
	data, shared := vectorData(v)
	applyWindow(data, params)
	if !shared {
		v.CopyFrom(0, vec.Vector(data)) // a copy was windowed: give it back through the interface
	}
}

// ApplyWindowMatrix applies a window function to each row of a matrix
func ApplyWindowMatrix(m matTypes.Matrix, params WindowParams) {
	rows := m.Rows()
	for i := 0; i < rows; i++ {
		row := m.Row(i)
		ApplyWindowVector(row, params)
	}
}

// CreateWindowVector fills dst with the specified window and returns it as vec.Vector.
// If dst has insufficient capacity, a new slice is allocated. The window of length 1 is [1] for every type.
func CreateWindowVector(length int, params WindowParams, dst []float32) vecTypes.Vector {
	data := ensureBuffer(dst, length)
	setOnes(data)
	applyWindow(data, params)
	return vec.Vector(data)
}

// CreateWindowMatrix fills dst with a separable 2D window. If dst is nil or has
// mismatched dimensions, a new matrix is allocated.
func CreateWindowMatrix(rows, cols int, params WindowParams, dst matTypes.Matrix) matTypes.Matrix {
	matrix := ensureMatrix(dst, rows, cols)

	rowWindow := ensureBuffer(nil, rows)
	colWindow := ensureBuffer(nil, cols)

	setOnes(rowWindow)
	setOnes(colWindow)
	applyWindow(rowWindow, params)
	applyWindow(colWindow, params)

	for i := 0; i < rows; i++ {
		row := matrix.Row(i).(vec.Vector)
		rowFactor := rowWindow[i]
		for j := 0; j < cols; j++ {
			row[j] = rowFactor * colWindow[j]
		}
	}

	return matrix
}

// windowFuncs is applyWindow's table, indexed by WindowType: a new window is one more entry here and
// one more constant, with no switch to edit. Param is Gaussian's sigma and Tukey's alpha, and the
// others ignore it.
var windowFuncs = [...]func(data []float32, param float32){
	Rectangular:     func([]float32, float32) {}, // multiplying by 1 changes nothing
	Sine:            func(data []float32, _ float32) { sine(data) },
	Lanczos:         func(data []float32, _ float32) { lanczos(data) },
	Triangular:      func(data []float32, _ float32) { triangular(data) },
	Hann:            func(data []float32, _ float32) { hann(data) },
	BartlettHann:    func(data []float32, _ float32) { bartlettHann(data) },
	Hamming:         func(data []float32, _ float32) { hamming(data) },
	Blackman:        func(data []float32, _ float32) { blackman(data) },
	BlackmanHarris:  func(data []float32, _ float32) { blackmanHarris(data) },
	Nuttall:         func(data []float32, _ float32) { nuttall(data) },
	BlackmanNuttall: func(data []float32, _ float32) { blackmanNuttall(data) },
	FlatTop:         func(data []float32, _ float32) { flatTop(data) },
	Gaussian:        gaussian,
	Tukey:           tukey,
}

// applyWindow applies the window function to the data slice in-place. A type that is not in
// windowFuncs leaves the data as it is, and so does a slice of fewer than two samples: the
// formulas divide by N-1, and the window of one sample is 1 (as in numpy and scipy).
func applyWindow(data []float32, params WindowParams) {
	if len(data) < 2 {
		return
	}
	if t := int(params.Type); t >= 0 && t < len(windowFuncs) {
		windowFuncs[t](data, params.Param)
	}
}

func setOnes(dst []float32) {
	for i := range dst {
		dst[i] = 1
	}
}

func ensureBuffer(dst []float32, length int) []float32 {
	if cap(dst) < length {
		return make([]float32, length)
	}
	return dst[:length]
}

func ensureMatrix(dst matTypes.Matrix, rows, cols int) matTypes.Matrix {
	if dst == nil || dst.Rows() != rows || dst.Cols() != cols {
		return mat.New(rows, cols)
	}
	return dst
}

// Window function implementations
func sine(data []float32) {
	k := math32.Pi / float32(len(data)-1)
	for i := range data {
		data[i] *= math32.Sin(k * float32(i))
	}
}

func lanczos(data []float32) {
	k := 2 / float32(len(data)-1)
	for i := range data {
		x := math32.Pi * (k*float32(i) - 1)
		if x == 0 {
			continue // Avoid NaN
		}
		data[i] *= math32.Sin(x) / x
	}
}

func triangular(data []float32) {
	a := float32(len(data)-1) / 2
	for i := range data {
		data[i] *= 1 - math32.Abs(float32(i)/a-1)
	}
}

func hann(data []float32) {
	k := 2 * math32.Pi / float32(len(data)-1)
	for i := range data {
		data[i] *= 0.5 * (1 - math32.Cos(k*float32(i)))
	}
}

func bartlettHann(data []float32) {
	const (
		a0 = 0.62
		a1 = 0.48
		a2 = 0.38
	)

	n := len(data)
	k := 2 * math32.Pi / float32(n-1)
	for i := range data {
		data[i] *= a0 - a1*math32.Abs(float32(i)/float32(n-1)-0.5) - a2*math32.Cos(k*float32(i))
	}
}

func hamming(data []float32) {
	const (
		a0 = 0.54
		a1 = 0.46
	)

	k := 2 * math32.Pi / float32(len(data)-1)
	for i := range data {
		data[i] *= a0 - a1*math32.Cos(k*float32(i))
	}
}

func blackman(data []float32) {
	const (
		a0 = 0.42
		a1 = 0.5
		a2 = 0.08
	)

	k := 2 * math32.Pi / float32(len(data)-1)
	for i := range data {
		x := k * float32(i)
		data[i] *= a0 - a1*math32.Cos(x) + a2*math32.Cos(2*x)
	}
}

func blackmanHarris(data []float32) {
	const (
		a0 = 0.35875
		a1 = 0.48829
		a2 = 0.14128
		a3 = 0.01168
	)

	k := 2 * math32.Pi / float32(len(data)-1)
	for i := range data {
		x := k * float32(i)
		data[i] *= a0 - a1*math32.Cos(x) + a2*math32.Cos(2*x) - a3*math32.Cos(3*x)
	}
}

func nuttall(data []float32) {
	const (
		a0 = 0.355768
		a1 = 0.487396
		a2 = 0.144232
		a3 = 0.012604
	)

	k := 2 * math32.Pi / float32(len(data)-1)
	for i := range data {
		x := k * float32(i)
		data[i] *= a0 - a1*math32.Cos(x) + a2*math32.Cos(2*x) - a3*math32.Cos(3*x)
	}
}

func blackmanNuttall(data []float32) {
	const (
		a0 = 0.3635819
		a1 = 0.4891775
		a2 = 0.1365995
		a3 = 0.0106411
	)

	k := 2 * math32.Pi / float32(len(data)-1)
	for i := range data {
		x := k * float32(i)
		data[i] *= a0 - a1*math32.Cos(x) + a2*math32.Cos(2*x) - a3*math32.Cos(3*x)
	}
}

func flatTop(data []float32) {
	const (
		a0 = 0.21557895
		a1 = 0.41663158
		a2 = 0.277263158
		a3 = 0.083578947
		a4 = 0.006947368
	)

	k := 2 * math32.Pi / float32(len(data)-1)
	for i := range data {
		x := k * float32(i)
		data[i] *= a0 - a1*math32.Cos(x) + a2*math32.Cos(2*x) - a3*math32.Cos(3*x) + a4*math32.Cos(4*x)
	}
}

func gaussian(data []float32, sigma float32) {
	if sigma <= 0 {
		sigma = 0.5 // Default sigma
	}

	a := float32(len(data)-1) / 2
	for i := range data {
		x := -0.5 * math32.Pow((float32(i)-a)/(sigma*a), 2)
		data[i] *= math32.Exp(x)
	}
}

func tukey(data []float32, alpha float32) {
	if alpha <= 0 {
		// Rectangular window
		return
	}
	if alpha >= 1 {
		// Hann window
		hann(data)
		return
	}

	n := len(data)
	alphaL := alpha * float32(n-1)
	width := int(0.5*alphaL) + 1

	// Apply Hann window to edges
	j := float32(0)
	for i := 0; i < width; i++ {
		coeff := 0.5 * (1 - math32.Cos(2*math32.Pi*j/alphaL))
		data[i] *= coeff
		data[n-1-i] *= coeff
		j += 1
	}
}
