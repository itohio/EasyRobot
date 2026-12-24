package dsp

import (
	"math"

	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// RMSStatistics holds MIN/MAX/AVG RMS values in dB
type RMSStatistics struct {
	MinRMSDb float64
	MaxRMSDb float64
	AvgRMSDb float64
}

// CalculateRMSStatistics calculates MIN/MAX/AVG RMS statistics over windows
// Returns statistics in dB. Works on vectors with zero-copy extraction.
func CalculateRMSStatistics(signal vecTypes.Vector) RMSStatistics {
	data, _ := vectorData(signal)
	n := len(data)

	if n == 0 {
		return RMSStatistics{
			MinRMSDb: -math.Inf(1),
			MaxRMSDb: -math.Inf(1),
			AvgRMSDb: -math.Inf(1),
		}
	}

	// Calculate overall RMS for AVG
	var sumSquares float64
	for _, v := range data {
		sumSquares += float64(v * v)
	}
	avgRMS := math32.Sqrt(float32(sumSquares / float64(n)))

	// Calculate RMS over windows for MIN/MAX
	windowSize := n / 100 // 100 windows
	if windowSize < 1 {
		windowSize = 1
	}
	var minRMS, maxRMS float32 = avgRMS, avgRMS
	for i := 0; i < n; i += windowSize {
		end := i + windowSize
		if end > n {
			end = n
		}
		var windowSumSquares float64
		for j := i; j < end; j++ {
			windowSumSquares += float64(data[j] * data[j])
		}
		windowRMS := math32.Sqrt(float32(windowSumSquares / float64(end-i)))
		if windowRMS < minRMS {
			minRMS = windowRMS
		}
		if windowRMS > maxRMS {
			maxRMS = windowRMS
		}
	}

	// Convert to dB (handle zero case)
	avgRMSDb := -math.Inf(1)
	if avgRMS > 0 {
		avgRMSDb = 20 * math.Log10(float64(avgRMS)) // Keep math for float64
	}
	minRMSDb := -math.Inf(1)
	if minRMS > 0 {
		minRMSDb = 20 * math.Log10(float64(minRMS))
	}
	maxRMSDb := -math.Inf(1)
	if maxRMS > 0 {
		maxRMSDb = 20 * math.Log10(float64(maxRMS))
	}

	return RMSStatistics{
		MinRMSDb: minRMSDb,
		MaxRMSDb: maxRMSDb,
		AvgRMSDb: avgRMSDb,
	}
}

// CalculateRMSStatisticsC calculates MIN/MAX/AVG RMS statistics over windows for complex signals
// Returns statistics in dB. Works on complex tensors.
func CalculateRMSStatisticsC(signal types.Tensor) RMSStatistics {
	if signal.DataType() != types.C64 {
		panic("CalculateRMSStatisticsC: signal must be C64 type")
	}
	if signal.Rank() != 1 {
		panic("CalculateRMSStatisticsC: signal must be rank 1")
	}

	data := types.GetTensorData[[]complex64](signal)
	n := len(data)

	if n == 0 {
		return RMSStatistics{
			MinRMSDb: -math.Inf(1),
			MaxRMSDb: -math.Inf(1),
			AvgRMSDb: -math.Inf(1),
		}
	}

	// Calculate overall RMS for AVG (using magnitude)
	var sumSquares float64
	for _, v := range data {
		realVal := real(v)
		imagVal := imag(v)
		mag := float64(realVal*realVal + imagVal*imagVal)
		sumSquares += mag
	}
	avgRMS := math32.Sqrt(float32(sumSquares / float64(n)))

	// Calculate RMS over windows for MIN/MAX
	windowSize := n / 100 // 100 windows
	if windowSize < 1 {
		windowSize = 1
	}
	var minRMS, maxRMS float32 = avgRMS, avgRMS
	for i := 0; i < n; i += windowSize {
		end := i + windowSize
		if end > n {
			end = n
		}
		var windowSumSquares float64
		for j := i; j < end; j++ {
			realVal := real(data[j])
			imagVal := imag(data[j])
			mag := float64(realVal*realVal + imagVal*imagVal)
			windowSumSquares += mag
		}
		windowRMS := math32.Sqrt(float32(windowSumSquares / float64(end-i)))
		if windowRMS < minRMS {
			minRMS = windowRMS
		}
		if windowRMS > maxRMS {
			maxRMS = windowRMS
		}
	}

	// Convert to dB (handle zero case)
	avgRMSDb := -math.Inf(1)
	if avgRMS > 0 {
		avgRMSDb = 20 * math.Log10(float64(avgRMS))
	}
	minRMSDb := -math.Inf(1)
	if minRMS > 0 {
		minRMSDb = 20 * math.Log10(float64(minRMS))
	}
	maxRMSDb := -math.Inf(1)
	if maxRMS > 0 {
		maxRMSDb = 20 * math.Log10(float64(maxRMS))
	}

	return RMSStatistics{
		MinRMSDb: minRMSDb,
		MaxRMSDb: maxRMSDb,
		AvgRMSDb: avgRMSDb,
	}
}
