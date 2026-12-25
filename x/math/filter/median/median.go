package median

// Median filter for noise reduction while preserving edges

import (
	"sort"

	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// Filter implements a median filter.
// This filter preserves edges while reducing noise.
type Filter struct {
	windowSize int
	buffer     vec.Vector
	index      int
	count      int // samples seen, up to windowSize
}

// New creates a new median filter.
// windowSize must be odd (will be adjusted if even).
func New(windowSize int) *Filter {
	if windowSize <= 0 {
		panic("Median window size must be positive")
	}

	// Ensure window size is odd
	if windowSize%2 == 0 {
		windowSize++
	}

	return &Filter{
		windowSize: windowSize,
		buffer:     vec.New(windowSize),
	}
}

// Reset resets the filter state.
func (mf *Filter) Reset() {
	for i := range mf.buffer {
		mf.buffer[i] = 0
	}
	mf.index = 0
	mf.count = 0
}

// Process processes a single sample and returns the filtered value: the median of the last windowSize samples. While the window
// fills, the first windowSize/2 samples are returned as they are, and then the median is of the samples seen so far.
func (mf *Filter) Process(sample float32) float32 {
	mf.buffer[mf.index] = sample
	mf.index = (mf.index + 1) % mf.windowSize
	if mf.count < mf.windowSize {
		mf.count++
	}

	// More than half the window must be real samples for the median to mean anything
	if mf.count <= mf.windowSize/2 {
		return sample
	}

	// The samples seen are the first count entries of the buffer until it wraps, all of it after
	sorted := make([]float32, mf.count)
	copy(sorted, mf.buffer[:mf.count])
	sort.Slice(sorted, func(i, j int) bool { return sorted[i] < sorted[j] })
	return sorted[mf.count/2]
}

// ProcessBuffer processes an entire buffer of samples.
// Returns a new vector with filtered values.
func (mf *Filter) ProcessBuffer(input vecTypes.Vector) vec.Vector {
	inputVec := input.View().(vec.Vector)
	output := vec.New(len(inputVec))

	// Reset filter state
	mf.Reset()

	// Process each sample
	for i := range inputVec {
		output[i] = mf.Process(inputVec[i])
	}

	return output
}

// Median applies median filtering to a signal vector.
// This is a convenience function that creates a filter and processes the entire signal.
func Median(signal vecTypes.Vector, windowSize int) vec.Vector {
	filter := New(windowSize)
	return filter.ProcessBuffer(signal)
}
