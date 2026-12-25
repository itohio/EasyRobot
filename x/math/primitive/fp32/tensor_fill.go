// Fill and ScatterAdd.

package fp32

// ScatterAdd adds values to destination tensor at positions specified by indices
// dst: destination tensor [batchSize, channels, inHeight, inWidth] (modified in-place).
// The destination is not cleared automatically; callers that require a fresh
// buffer must zero it before invoking this function.
// index: indices tensor [batchSize, channels, outHeight, outWidth] as int32 (linear indices into dst)
// value: values to add [batchSize, channels, outHeight, outWidth]
// batchSize, channels, inHeight, inWidth: destination tensor dimensions
// outHeight, outWidth: output dimensions (size of index/value tensors)
// For each position in index, adds the corresponding value from value to dst[index[i]]
// This is a general scatter operation useful for gradient routing in backpropagation
func ScatterAdd(
	dst []float32,
	index []int32,
	value []float32,
	batchSize, channels, inHeight, inWidth int,
	outHeight, outWidth int,
) {
	if batchSize == 0 || channels == 0 || inHeight == 0 || inWidth == 0 {
		return
	}

	// Process each batch, channel, and output position
	// Note: indices are linear indices into the full dst tensor, so we iterate over all positions
	for b := 0; b < batchSize; b++ {
		valueBatchOffset := b * channels * outHeight * outWidth
		indexBatchOffset := b * channels * outHeight * outWidth

		for c := 0; c < channels; c++ {
			valueChannelOffset := valueBatchOffset + c*outHeight*outWidth
			indexChannelOffset := indexBatchOffset + c*outHeight*outWidth

			for outH := 0; outH < outHeight; outH++ {
				for outW := 0; outW < outWidth; outW++ {
					// Get index and value
					indexIdx := indexChannelOffset + outH*outWidth + outW
					valueIdx := valueChannelOffset + outH*outWidth + outW
					dstIdx := index[indexIdx]
					val := value[valueIdx]

					// Add value to destination if index is valid
					// Note: indices are already linear indices into the full tensor
					if dstIdx >= 0 && int(dstIdx) < len(dst) {
						dst[dstIdx] += val
					}
				}
			}
		}
	}
}

// Fill fills a tensor with a constant value
// dst: destination tensor (modified in-place)
// value: value to fill
// num: number of elements to fill
// stride: access stride (for non-contiguous tensors)
func Fill(
	dst []float32,
	value float32,
	num, stride int,
) {
	if num == 0 {
		return
	}

	idx := 0
	for i := 0; i < num; i++ {
		dst[idx] = value
		idx += stride
	}
}
