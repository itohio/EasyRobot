package dsp

import (
	"math"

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
	Variance float32 // population variance: the mean squared deviation from Mean, divided by the sample count
}

// Measure1D performs comprehensive measurements on a 1D signal
func Measure1D(signal vecTypes.Vector) MeasurementResult {
	data, _ := vectorData(signal)
	n := len(data)

	if n == 0 {
		return MeasurementResult{}
	}

	rms, peak, mean, variance := realMoments(data)

	return MeasurementResult{
		RMS:      rms,
		Peak:     peak,
		Mean:     mean,
		Variance: variance,
	}
}

// Measure2D performs comprehensive measurements on a 2D signal
func Measure2D(signal matTypes.Matrix) MeasurementResult {
	flat := signal.Flat()
	n := len(flat)

	if n == 0 {
		return MeasurementResult{}
	}

	rms, peak, mean, variance := realMoments(flat)

	return MeasurementResult{
		RMS:      rms,
		Peak:     peak,
		Mean:     mean,
		Variance: variance,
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
	rms, peak, mean, variance := magnitudeMoments(data)

	return MeasurementResult{
		RMS:      rms,
		Peak:     peak,
		Mean:     mean,
		Variance: variance,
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
	rms, peak, mean, variance := magnitudeMoments(data)

	return MeasurementResult{
		RMS:      rms,
		Peak:     peak,
		Mean:     mean,
		Variance: variance,
	}
}

// Helper functions

// realMoments returns the RMS, the peak |x|, the mean and the population variance (the mean squared deviation, divided
// by n) of data, which must not be empty. The sums are in float64 and the variance is the mean of (x - mean)^2, not
// mean(x^2) - mean(x)^2, which in float32 cancels away every digit of a signal with a large offset.
func realMoments(data []float32) (rms, peak, mean, variance float32) {
	n := float64(len(data))
	var sum, sumSq float64
	for _, v := range data {
		sum += float64(v)
		sumSq += float64(v) * float64(v)
		if abs := math32.Abs(v); abs > peak {
			peak = abs
		}
	}
	m := sum / n
	var dev float64
	for _, v := range data {
		d := float64(v) - m
		dev += d * d
	}
	return float32(math.Sqrt(sumSq / n)), peak, float32(m), float32(dev / n)
}

// magnitudeMoments is realMoments of the magnitudes |z| of data, which must not be empty.
func magnitudeMoments(data []complex64) (rms, peak, mean, variance float32) {
	n := float64(len(data))
	var sum, sumSq float64
	var peak64 float64
	for _, v := range data {
		re, im := float64(real(v)), float64(imag(v))
		sq := re*re + im*im
		mag := math.Sqrt(sq)
		sum += mag
		sumSq += sq
		if mag > peak64 {
			peak64 = mag
		}
	}
	m := sum / n
	var dev float64
	for _, v := range data {
		re, im := float64(real(v)), float64(imag(v))
		d := math.Sqrt(re*re+im*im) - m
		dev += d * d
	}
	return float32(math.Sqrt(sumSq / n)), float32(peak64), float32(m), float32(dev / n)
}
