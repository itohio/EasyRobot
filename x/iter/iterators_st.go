package iter

import st "github.com/itohio/EasyRobot/x/iter/st"

// Elements re-exports the single-threaded implementation of the iterator functions.
func Elements(shape []int) func(func([]int) bool) {
	return st.Elements(shape)
}

// ElementsStrided calls st.ElementsStrided. It yields the same index tuples in the same row-major order as Elements; strides are not used for iteration. The yielded slice is reused between iterations.
func ElementsStrided(shape []int, strides []int) func(func([]int) bool) {
	return st.ElementsStrided(shape, strides)
}

// ElementsVec calls st.ElementsVec: yields 0..n-1.
func ElementsVec(n int) func(func(int) bool) {
	return st.ElementsVec(n)
}

// ElementsVecStrided calls st.ElementsVecStrided: yields i*stride for i in 0..n-1.
func ElementsVecStrided(n int, stride int) func(func(int) bool) {
	return st.ElementsVecStrided(n, stride)
}

// ElementsMat calls st.ElementsMat: yields each (row, col) pair in row-major order.
func ElementsMat(rows, cols int) func(func([2]int) bool) {
	return st.ElementsMat(rows, cols)
}

// ElementsMatStrided calls st.ElementsMatStrided: yields the logical (row, col) pairs in row-major order, the same as ElementsMat for any ld; ld only affects addressing (offset row*ld+col), which the caller computes.
func ElementsMatStrided(rows, cols int, ld int) func(func([2]int) bool) {
	return st.ElementsMatStrided(rows, cols, ld)
}

// ElementsWindow calls st.ElementsWindow: yields windowOffset + position (row-major over windowShape) as indices into parentShape, and whether that position lies inside parentShape. It yields nothing when ranks differ or a shape is empty; each yielded slice is freshly allocated.
func ElementsWindow(windowOffset, windowShape, parentShape []int) func(func([]int, bool) bool) {
	return st.ElementsWindow(windowOffset, windowShape, parentShape)
}

// ElementsWindows calls st.ElementsWindows: for each output position (row-major over outputShape) and kernel position, yields the output index, the input index out*stride + kernel - padding, and whether the input index is inside inputShape. It yields nothing if the ranks of the shapes, stride and padding differ or a shape is empty. The output index slice is reused between iterations.
func ElementsWindows(outputShape, kernelShape, inputShape []int, stride, padding []int) func(func([]int, []int, bool) bool) {
	return st.ElementsWindows(outputShape, kernelShape, inputShape, stride, padding)
}

// ElementsIndices calls st.ElementsIndices: dims are axis, value pairs that fix those axes; it yields full-rank indices over the remaining axes in row-major order. It panics on an odd dims length, a rank above the maximum, a repeated axis, or an axis or value out of range. The yielded slice is reused between iterations.
func ElementsIndices(shape []int, dims ...int) func(func([]int) bool) {
	return st.ElementsIndices(shape, dims...)
}

// ElementsIndicesStrided calls st.ElementsIndicesStrided: yields indices over only the axes listed in dims (all axes if empty), in row-major order of those axes; strides are not used for iteration. An invalid or repeated axis, or an empty selected axis, yields nothing. The yielded slice is reused between iterations.
func ElementsIndicesStrided(shape []int, strides []int, dims ...int) func(func([]int) bool) {
	return st.ElementsIndicesStrided(shape, strides, dims...)
}
