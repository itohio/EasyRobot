package dsp

import (
	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// FrequencyMeasurement holds frequency-domain measurements
type FrequencyMeasurement struct {
	Amplitude float32
	Phase     float32
	Frequency float32
}

// Goertzel performs Goertzel algorithm for single-frequency detection. An empty signal measures amplitude 0 and phase 0.
func Goertzel(signal vecTypes.Vector, targetFreq float32, sampleRate float32) FrequencyMeasurement {
	data, _ := vectorData(signal)
	n := len(data)
	if n == 0 {
		return FrequencyMeasurement{Frequency: targetFreq}
	}

	// Normalize frequency
	k := int(0.5 + float32(n)*targetFreq/sampleRate)
	if k >= n {
		k = n - 1
	}

	omega := 2 * math32.Pi * float32(k) / float32(n)
	coeff := 2 * math32.Cos(omega)

	// Goertzel algorithm - standard implementation
	// s_prev and s_prev2 track the filter state
	sPrev, sPrev2 := float32(0), float32(0)
	for _, sample := range data {
		s := sample + coeff*sPrev - sPrev2
		sPrev2 = sPrev
		sPrev = s
	}

	// Final step: X[k] = s_prev*W^(-k) - s_prev2
	// Where W = e^(-j*2*pi*k/N), so W^(-k) = e^(j*2*pi*k/N) = cos(omega) + j*sin(omega)
	// X[k] = s_prev*(cos(omega) + j*sin(omega)) - s_prev2
	//      = (s_prev*cos(omega) - s_prev2) + j*(s_prev*sin(omega))
	real := sPrev*math32.Cos(omega) - sPrev2
	imag := sPrev * math32.Sin(omega)

	magnitude := math32.Sqrt(real*real + imag*imag)
	phase := math32.Atan2(imag, real)

	// Normalize magnitude: for a pure tone with amplitude A, DFT magnitude is A*N/2
	// So to recover A, we multiply by 2/N
	magnitude *= 2.0 / float32(n)

	return FrequencyMeasurement{
		Amplitude: magnitude,
		Phase:     phase,
		Frequency: targetFreq,
	}
}

// GoertzelC performs Goertzel algorithm for single-frequency detection on complex signal. An empty signal measures amplitude 0 and phase 0.
func GoertzelC(signal types.Tensor, targetFreq float32, sampleRate float32) FrequencyMeasurement {
	if signal.DataType() != types.C64 {
		panic("GoertzelC: signal must be C64 type")
	}
	if signal.Rank() != 1 {
		panic("GoertzelC: signal must be rank 1")
	}

	data := types.GetTensorData[[]complex64](signal)
	n := len(data)
	if n == 0 {
		return FrequencyMeasurement{Frequency: targetFreq}
	}

	// Normalize frequency
	k := int(0.5 + float32(n)*targetFreq/sampleRate)
	if k >= n {
		k = n - 1
	}

	omega := 2 * math32.Pi * float32(k) / float32(n)
	coeff := 2 * math32.Cos(omega)

	// Goertzel algorithm for complex signals
	// s_prev and s_prev2 track the filter state (complex)
	sPrev, sPrev2 := complex64(0), complex64(0)
	for _, sample := range data {
		coeffComplex := complex64(complex(float32(coeff), 0))
		s := sample + coeffComplex*sPrev - sPrev2
		sPrev2 = sPrev
		sPrev = s
	}

	// Final step: X[k] = s_prev*W^(-k) - s_prev2
	// Where W = e^(-j*2*pi*k/N), so W^(-k) = e^(j*2*pi*k/N) = cos(omega) + j*sin(omega)
	w := complex64(complex(math32.Cos(omega), math32.Sin(omega)))
	result := sPrev*w - sPrev2

	magnitude := math32.Sqrt(real(result)*real(result) + imag(result)*imag(result))
	phase := math32.Atan2(imag(result), real(result))

	// Normalize magnitude: for a pure tone with amplitude A, DFT magnitude is A*N/2
	// So to recover A, we multiply by 2/N
	magnitude *= 2.0 / float32(n)

	return FrequencyMeasurement{
		Amplitude: magnitude,
		Phase:     phase,
		Frequency: targetFreq,
	}
}
