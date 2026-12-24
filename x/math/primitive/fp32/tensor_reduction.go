package fp32

import (
	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// ReduceSum sums src over axes into dst (dst is zeroed first); dstShape is the reduced shape, and nil strides mean
// contiguous. Out-of-range axes are ignored. It returns without touching dst if src or dst is empty.
func ReduceSum(dst []float32, dstShape []int, dstStrides []int, src []float32, srcShape []int, srcStrides []int, axes []int) {
	sizeDst := shape.SizeFromShape(dstShape)
	if len(srcShape) == 0 || len(src) == 0 || sizeDst == 0 {
		return
	}

	for i := 0; i < sizeDst; i++ {
		dst[i] = 0
	}

	var dstStridesBuf [shape.MAX_DIMS]int
	dstStrides = shape.EnsureStrides(dstStridesBuf[:], dstStrides, dstShape)
	var srcStridesBuf [shape.MAX_DIMS]int
	srcStrides = shape.EnsureStrides(srcStridesBuf[:], srcStrides, srcShape)
	reduceMask := makeReduceMask(len(srcShape), axes)
	var mappedBuf [shape.MAX_DIMS]int
	mapped := mapStridesToSource(mappedBuf[:], srcShape, reduceMask, dstStrides)

	var offsetsArr [2]int
	process := func(indices []int, offsets []int) {
		for {
			dstOffset := offsets[1]
			dst[dstOffset] += src[offsets[0]]
			if !shape.AdvanceOffsets(srcShape, indices, offsets, srcStrides, mapped) {
				break
			}
		}
	}

	if len(srcShape) <= shape.MAX_DIMS {
		var indicesArr [shape.MAX_DIMS]int
		process(indicesArr[:len(srcShape)], offsetsArr[:2])
		return
	}

	process(make([]int, len(srcShape)), offsetsArr[:2])
}

// ReduceMean writes into dst the mean of src over axes: ReduceSum divided by the product of the reduced dimension sizes.
// With no axes it is the same as ReduceSum.
func ReduceMean(dst []float32, dstShape []int, dstStrides []int, src []float32, srcShape []int, srcStrides []int, axes []int) {
	ReduceSum(dst, dstShape, dstStrides, src, srcShape, srcStrides, axes)

	if len(axes) == 0 {
		return
	}

	count := 1
	for _, axis := range axes {
		count *= srcShape[axis]
	}
	if count == 0 {
		return
	}

	inv := 1.0 / float32(count)
	sizeDst := shape.SizeFromShape(dstShape)
	for i := 0; i < sizeDst; i++ {
		dst[i] *= inv
	}
}

// ReduceMax writes into dst the maximum of src over axes. dst starts at -math32.MaxFloat32, so -Inf inputs yield that
// value. It returns without touching dst if src or dst is empty.
func ReduceMax(dst []float32, dstShape []int, dstStrides []int, src []float32, srcShape []int, srcStrides []int, axes []int) {
	sizeDst := shape.SizeFromShape(dstShape)
	if len(srcShape) == 0 || len(src) == 0 || sizeDst == 0 {
		return
	}

	var dstStridesBuf [shape.MAX_DIMS]int
	dstStrides = shape.EnsureStrides(dstStridesBuf[:], dstStrides, dstShape)
	var srcStridesBuf [shape.MAX_DIMS]int
	srcStrides = shape.EnsureStrides(srcStridesBuf[:], srcStrides, srcShape)
	reduceMask := makeReduceMask(len(srcShape), axes)
	var mappedBuf [shape.MAX_DIMS]int
	mapped := mapStridesToSource(mappedBuf[:], srcShape, reduceMask, dstStrides)

	for i := 0; i < sizeDst; i++ {
		dst[i] = -math32.MaxFloat32
	}

	var offsetsArr [2]int
	process := func(indices []int, offsets []int) {
		for {
			dstOffset := offsets[1]
			val := src[offsets[0]]
			if val > dst[dstOffset] {
				dst[dstOffset] = val
			}
			if !shape.AdvanceOffsets(srcShape, indices, offsets, srcStrides, mapped) {
				break
			}
		}
	}

	if len(srcShape) <= shape.MAX_DIMS {
		var indicesArr [shape.MAX_DIMS]int
		process(indicesArr[:len(srcShape)], offsetsArr[:2])
		return
	}

	process(make([]int, len(srcShape)), offsetsArr[:2])
}

// ReduceMin writes into dst the minimum of src over axes. dst starts at math32.MaxFloat32, so +Inf inputs yield that
// value. It returns without touching dst if src or dst is empty.
func ReduceMin(dst []float32, dstShape []int, dstStrides []int, src []float32, srcShape []int, srcStrides []int, axes []int) {
	sizeDst := shape.SizeFromShape(dstShape)
	if len(srcShape) == 0 || len(src) == 0 || sizeDst == 0 {
		return
	}

	var dstStridesBuf [shape.MAX_DIMS]int
	dstStrides = shape.EnsureStrides(dstStridesBuf[:], dstStrides, dstShape)
	var srcStridesBuf [shape.MAX_DIMS]int
	srcStrides = shape.EnsureStrides(srcStridesBuf[:], srcStrides, srcShape)
	reduceMask := makeReduceMask(len(srcShape), axes)
	var mappedBuf [shape.MAX_DIMS]int
	mapped := mapStridesToSource(mappedBuf[:], srcShape, reduceMask, dstStrides)

	for i := 0; i < sizeDst; i++ {
		dst[i] = math32.MaxFloat32
	}

	var offsetsArr [2]int
	process := func(indices []int, offsets []int) {
		for {
			dstOffset := offsets[1]
			val := src[offsets[0]]
			if val < dst[dstOffset] {
				dst[dstOffset] = val
			}
			if !shape.AdvanceOffsets(srcShape, indices, offsets, srcStrides, mapped) {
				break
			}
		}
	}

	if len(srcShape) <= shape.MAX_DIMS {
		var indicesArr [shape.MAX_DIMS]int
		process(indicesArr[:len(srcShape)], offsetsArr[:2])
		return
	}

	process(make([]int, len(srcShape)), offsetsArr[:2])
}

// Argmax writes into dst the index along axis of the maximum of src, as a float32. Ties resolve to the first index.
// dst has the reduced shape; it returns without touching dst if src or dst is empty.
func Argmax(dst []float32, dstShape []int, dstStrides []int, src []float32, srcShape []int, srcStrides []int, axis int) {
	sizeDst := shape.SizeFromShape(dstShape)
	if len(srcShape) == 0 || len(src) == 0 || sizeDst == 0 {
		return
	}

	var dstStridesBuf [shape.MAX_DIMS]int
	dstStrides = shape.EnsureStrides(dstStridesBuf[:], dstStrides, dstShape)
	var srcStridesBuf [shape.MAX_DIMS]int
	srcStrides = shape.EnsureStrides(srcStridesBuf[:], srcStrides, srcShape)
	reduceMask := makeReduceMask(len(srcShape), []int{axis})
	var mappedBuf [shape.MAX_DIMS]int
	mapped := mapStridesToSource(mappedBuf[:], srcShape, reduceMask, dstStrides)
	maxVals := Pool.Get(sizeDst)
	defer Pool.Put(maxVals)
	for i := 0; i < sizeDst; i++ {
		maxVals[i] = -math32.MaxFloat32
		dst[i] = 0
	}

	var offsetsArr [2]int
	process := func(indices []int, offsets []int) {
		for {
			dstOffset := offsets[1]
			val := src[offsets[0]]
			if val > maxVals[dstOffset] {
				maxVals[dstOffset] = val
				dst[dstOffset] = float32(indices[axis])
			}
			if !shape.AdvanceOffsets(srcShape, indices, offsets, srcStrides, mapped) {
				break
			}
		}
	}

	if len(srcShape) <= shape.MAX_DIMS {
		var indicesArr [shape.MAX_DIMS]int
		process(indicesArr[:len(srcShape)], offsetsArr[:2])
		return
	}

	process(make([]int, len(srcShape)), offsetsArr[:2])
}

// Argmin finds index of minimum element along specified axis.
// dst stores the indices as float32 values (can be cast to int32 if needed).
func Argmin(dst []int32, dstShape, dstStrides []int, src []float32, srcShape, srcStrides []int, axis int) {
	sizeDst := shape.SizeFromShape(dstShape)
	if len(srcShape) == 0 || len(src) == 0 || sizeDst == 0 {
		return
	}

	var dstStridesBuf [shape.MAX_DIMS]int
	dstStrides = shape.EnsureStrides(dstStridesBuf[:], dstStrides, dstShape)
	var srcStridesBuf [shape.MAX_DIMS]int
	srcStrides = shape.EnsureStrides(srcStridesBuf[:], srcStrides, srcShape)
	reduceMask := makeReduceMask(len(srcShape), []int{axis})
	var mappedBuf [shape.MAX_DIMS]int
	mapped := mapStridesToSource(mappedBuf[:], srcShape, reduceMask, dstStrides)
	minVals := Pool.Get(sizeDst)
	defer Pool.Put(minVals)
	for i := 0; i < sizeDst; i++ {
		minVals[i] = math32.MaxFloat32
		dst[i] = 0
	}

	var offsetsArr [2]int
	process := func(indices []int, offsets []int) {
		for {
			dstOffset := offsets[1]
			val := src[offsets[0]]
			if val < minVals[dstOffset] {
				minVals[dstOffset] = val
				dst[dstOffset] = int32(indices[axis])
			}
			if !shape.AdvanceOffsets(srcShape, indices, offsets, srcStrides, mapped) {
				break
			}
		}
	}

	if len(srcShape) <= shape.MAX_DIMS {
		var indicesArr [shape.MAX_DIMS]int
		process(indicesArr[:len(srcShape)], offsetsArr[:2])
		return
	}

	process(make([]int, len(srcShape)), offsetsArr[:2])
}

func makeReduceMask(rank int, axes []int) []bool {
	maskStatic := [shape.MAX_DIMS]bool{}
	var mask []bool
	if rank > len(maskStatic) {
		mask = make([]bool, rank)
	} else {
		mask = maskStatic[:rank]
	}
	for _, axis := range axes {
		if axis >= 0 && axis < rank {
			mask[axis] = true
		}
	}
	return mask
}

func mapStridesToSource(buf []int, srcShape []int, mask []bool, dstStrides []int) []int {
	if len(srcShape) > len(buf) {
		buf = make([]int, len(srcShape))
	}
	mapped := buf[:len(srcShape)]
	dstIdx := 0
	for dim := range srcShape {
		if mask[dim] {
			mapped[dim] = 0
			continue
		}
		if dstIdx < len(dstStrides) {
			mapped[dim] = dstStrides[dstIdx]
		}
		dstIdx++
	}
	return mapped
}
