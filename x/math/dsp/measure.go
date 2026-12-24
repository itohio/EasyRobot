package dsp

import (
	"github.com/chewxy/math32"
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// MeasurementResult holds various signal measurements
type MeasurementResult struct {
	RMS      float32
	Peak     float32
	Mean     float32
	Variance float32
	SNR      float32 // Signal-to-Noise Ratio
	THD      float32 // Total Harmonic Distortion (placeholder)
}

// Measure1D performs comprehensive measurements on a 1D signal
func Measure1D(signal vecTypes.Vector) MeasurementResult {
	data, _ := vectorData(signal)
	n := len(data)

	if n == 0 {
		return MeasurementResult{}
	}

	// RMS
	rms := float32(0)
	sum := float32(0)
	sumSq := float32(0)
	peak := float32(0)

	for _, v := range data {
		sum += v
		sumSq += v * v
		if abs := math32.Abs(v); abs > peak {
			peak = abs
		}
	}

	rms = math32.Sqrt(sumSq / float32(n))
	mean := sum / float32(n)
	variance := (sumSq / float32(n)) - (mean * mean)

	return MeasurementResult{
		RMS:      rms,
		Peak:     peak,
		Mean:     mean,
		Variance: variance,
		SNR:      calculateSNR(data),
	}
}

// Measure2D performs comprehensive measurements on a 2D signal
func Measure2D(signal matTypes.Matrix) MeasurementResult {
	flat := signal.Flat()
	n := len(flat)

	if n == 0 {
		return MeasurementResult{}
	}

	// RMS
	rms := float32(0)
	sum := float32(0)
	sumSq := float32(0)
	peak := float32(0)

	for _, v := range flat {
		sum += v
		sumSq += v * v
		if abs := math32.Abs(v); abs > peak {
			peak = abs
		}
	}

	rms = math32.Sqrt(sumSq / float32(n))
	mean := sum / float32(n)
	variance := (sumSq / float32(n)) - (mean * mean)

	return MeasurementResult{
		RMS:      rms,
		Peak:     peak,
		Mean:     mean,
		Variance: variance,
		SNR:      calculateSNR(flat),
	}
}

// Measure1DC performs comprehensive measurements on a 1D complex signal
func Measure1DC(signal types.Tensor) MeasurementResult {
	if signal.DataType() != types.C64 {
		panic("Measure1DC: signal must be C64 type")
	}
	if signal.Rank() != 1 {
		panic("Measure1DC: signal must be rank 1")
	}

	data := types.GetTensorData[[]complex64](signal)
	n := len(data)

	if n == 0 {
		return MeasurementResult{}
	}

	// For complex signals, use magnitude for measurements
	var sumMag, sumMagSq float32
	peak := float32(0)

	for _, v := range data {
		realVal := real(v)
		imagVal := imag(v)
		mag := math32.Sqrt(realVal*realVal + imagVal*imagVal)
		sumMag += mag
		sumMagSq += mag * mag
		if mag > peak {
			peak = mag
		}
	}

	rms := math32.Sqrt(sumMagSq / float32(n))
	mean := sumMag / float32(n)
	variance := (sumMagSq / float32(n)) - (mean * mean)

	// Convert to real array for SNR calculation
	realData := make([]float32, n)
	for i, v := range data {
		realData[i] = math32.Sqrt(real(v)*real(v) + imag(v)*imag(v))
	}

	return MeasurementResult{
		RMS:      rms,
		Peak:     peak,
		Mean:     mean,
		Variance: variance,
		SNR:      calculateSNR(realData),
	}
}

// Measure2DC performs comprehensive measurements on a 2D complex signal
func Measure2DC(signal types.Tensor) MeasurementResult {
	if signal.DataType() != types.C64 {
		panic("Measure2DC: signal must be C64 type")
	}
	if signal.Rank() != 2 {
		panic("Measure2DC: signal must be rank 2")
	}

	data := types.GetTensorData[[]complex64](signal)
	n := len(data)

	if n == 0 {
		return MeasurementResult{}
	}

	// For complex signals, use magnitude for measurements
	var sumMag, sumMagSq float32
	peak := float32(0)

	for _, v := range data {
		realVal := real(v)
		imagVal := imag(v)
		mag := math32.Sqrt(realVal*realVal + imagVal*imagVal)
		sumMag += mag
		sumMagSq += mag * mag
		if mag > peak {
			peak = mag
		}
	}

	rms := math32.Sqrt(sumMagSq / float32(n))
	mean := sumMag / float32(n)
	variance := (sumMagSq / float32(n)) - (mean * mean)

	// Convert to real array for SNR calculation
	realData := make([]float32, n)
	for i, v := range data {
		realData[i] = math32.Sqrt(real(v)*real(v) + imag(v)*imag(v))
	}

	return MeasurementResult{
		RMS:      rms,
		Peak:     peak,
		Mean:     mean,
		Variance: variance,
		SNR:      calculateSNR(realData),
	}
}

// Helper functions

func calculateSNR(data []float32) float32 {
	if len(data) == 0 {
		return 0
	}

	// Calculate signal power (variance)
	mean := float32(0)
	for _, v := range data {
		mean += v
	}
	mean /= float32(len(data))

	signalPower := float32(0)
	for _, v := range data {
		diff := v - mean
		signalPower += diff * diff
	}
	signalPower /= float32(len(data))

	// For SNR calculation, we assume noise is the high-frequency components
	// This is a simplified approach - in practice, you'd need a noise reference
	noisePower := signalPower * 0.01 // Assume 1% noise floor

	if noisePower > 0 {
		return 10 * math32.Log10(signalPower/noisePower)
	}
	return 0
}
