// Global and adaptive max pooling in 1, 2 and 3 dimensions.

package fp32

// GlobalMaxPool1D performs global max pooling over 1D spatial dimensions
// dst: output [batchSize, channels]
// src: input [batchSize, channels, length]
func GlobalMaxPool1D(
	dst, src []float32,
	batchSize, channels, length int,
) {
	if batchSize == 0 || channels == 0 || length == 0 {
		return
	}

	// Process each batch and channel
	for b := 0; b < batchSize; b++ {
		batchOffset := b * channels * length
		dstBatchOffset := b * channels

		for c := 0; c < channels; c++ {
			channelOffset := batchOffset + c*length

			maxVal := float32(-1e30)
			for l := 0; l < length; l++ {
				idx := channelOffset + l
				val := src[idx]
				if val > maxVal {
					maxVal = val
				}
			}

			// Store max
			dstIdx := dstBatchOffset + c
			dst[dstIdx] = maxVal
		}
	}
}

// GlobalMaxPool2D performs global max pooling over 2D spatial dimensions
// dst: output [batchSize, channels]
// src: input [batchSize, channels, height, width]
func GlobalMaxPool2D(
	dst, src []float32,
	batchSize, channels, height, width int,
) {
	if batchSize == 0 || channels == 0 || height == 0 || width == 0 {
		return
	}

	// Process each batch and channel
	for b := 0; b < batchSize; b++ {
		batchOffset := b * channels * height * width
		dstBatchOffset := b * channels

		for c := 0; c < channels; c++ {
			channelOffset := batchOffset + c*height*width

			maxVal := float32(-1e30)
			for h := 0; h < height; h++ {
				for w := 0; w < width; w++ {
					idx := channelOffset + h*width + w
					val := src[idx]
					if val > maxVal {
						maxVal = val
					}
				}
			}

			// Store max
			dstIdx := dstBatchOffset + c
			dst[dstIdx] = maxVal
		}
	}
}

// GlobalMaxPool3D performs global max pooling over 3D spatial dimensions
// dst: output [batchSize, channels]
// src: input [batchSize, channels, depth, height, width]
func GlobalMaxPool3D(
	dst, src []float32,
	batchSize, channels, depth, height, width int,
) {
	if batchSize == 0 || channels == 0 || depth == 0 || height == 0 || width == 0 {
		return
	}

	// Process each batch and channel
	for b := 0; b < batchSize; b++ {
		batchOffset := b * channels * depth * height * width
		dstBatchOffset := b * channels

		for c := 0; c < channels; c++ {
			channelOffset := batchOffset + c*depth*height*width

			maxVal := float32(-1e30)
			for d := 0; d < depth; d++ {
				for h := 0; h < height; h++ {
					for w := 0; w < width; w++ {
						idx := channelOffset + d*height*width + h*width + w
						val := src[idx]
						if val > maxVal {
							maxVal = val
						}
					}
				}
			}

			// Store max
			dstIdx := dstBatchOffset + c
			dst[dstIdx] = maxVal
		}
	}
}

// AdaptiveMaxPool1D performs adaptive max pooling to fixed output size
// dst: output [batchSize, channels, outLength]
// src: input [batchSize, channels, inLength]
// This divides the input into approximately equal regions and takes max of each region
func AdaptiveMaxPool1D(
	dst, src []float32,
	batchSize, channels, inLength, outLength int,
) {
	if batchSize == 0 || channels == 0 || inLength == 0 || outLength == 0 {
		return
	}

	// Process each batch, channel, and output position
	for b := 0; b < batchSize; b++ {
		batchOffset := b * channels * inLength
		dstBatchOffset := b * channels * outLength

		for c := 0; c < channels; c++ {
			channelOffset := batchOffset + c*inLength
			dstChannelOffset := dstBatchOffset + c*outLength

			for outL := 0; outL < outLength; outL++ {
				// Calculate the region in input to max pool
				// We divide the input evenly across output positions
				lStart := (outL * inLength) / outLength
				lEnd := ((outL + 1) * inLength) / outLength

				maxVal := float32(-1e30)
				for l := lStart; l < lEnd; l++ {
					idx := channelOffset + l
					val := src[idx]
					if val > maxVal {
						maxVal = val
					}
				}

				// Store max
				dstIdx := dstChannelOffset + outL
				dst[dstIdx] = maxVal
			}
		}
	}
}

// AdaptiveMaxPool2D performs adaptive max pooling to fixed output size
// dst: output [batchSize, channels, outHeight, outWidth]
// src: input [batchSize, channels, inHeight, inWidth]
// This divides the input into approximately equal regions and takes max of each region
func AdaptiveMaxPool2D(
	dst, src []float32,
	batchSize, channels, inHeight, inWidth, outHeight, outWidth int,
) {
	if batchSize == 0 || channels == 0 || inHeight == 0 || inWidth == 0 || outHeight == 0 || outWidth == 0 {
		return
	}

	// Process each batch, channel, and output position
	for b := 0; b < batchSize; b++ {
		batchOffset := b * channels * inHeight * inWidth
		dstBatchOffset := b * channels * outHeight * outWidth

		for c := 0; c < channels; c++ {
			channelOffset := batchOffset + c*inHeight*inWidth
			dstChannelOffset := dstBatchOffset + c*outHeight*outWidth

			for outH := 0; outH < outHeight; outH++ {
				for outW := 0; outW < outWidth; outW++ {
					// Calculate the region in input to max pool
					// We divide the input evenly across output positions
					hStart := (outH * inHeight) / outHeight
					hEnd := ((outH + 1) * inHeight) / outHeight
					wStart := (outW * inWidth) / outWidth
					wEnd := ((outW + 1) * inWidth) / outWidth

					maxVal := float32(-1e30)
					for h := hStart; h < hEnd; h++ {
						for w := wStart; w < wEnd; w++ {
							idx := channelOffset + h*inWidth + w
							val := src[idx]
							if val > maxVal {
								maxVal = val
							}
						}
					}

					// Store max
					dstIdx := dstChannelOffset + outH*outWidth + outW
					dst[dstIdx] = maxVal
				}
			}
		}
	}
}

// AdaptiveMaxPool3D performs adaptive max pooling to fixed output size
// dst: output [batchSize, channels, outDepth, outHeight, outWidth]
// src: input [batchSize, channels, inDepth, inHeight, inWidth]
// This divides the input into approximately equal regions and takes max of each region
func AdaptiveMaxPool3D(
	dst, src []float32,
	batchSize, channels, inDepth, inHeight, inWidth, outDepth, outHeight, outWidth int,
) {
	if batchSize == 0 || channels == 0 || inDepth == 0 || inHeight == 0 || inWidth == 0 || outDepth == 0 || outHeight == 0 || outWidth == 0 {
		return
	}

	// Process each batch, channel, and output position
	for b := 0; b < batchSize; b++ {
		batchOffset := b * channels * inDepth * inHeight * inWidth
		dstBatchOffset := b * channels * outDepth * outHeight * outWidth

		for c := 0; c < channels; c++ {
			channelOffset := batchOffset + c*inDepth*inHeight*inWidth
			dstChannelOffset := dstBatchOffset + c*outDepth*outHeight*outWidth

			for outD := 0; outD < outDepth; outD++ {
				for outH := 0; outH < outHeight; outH++ {
					for outW := 0; outW < outWidth; outW++ {
						// Calculate the region in input to max pool
						// We divide the input evenly across output positions
						dStart := (outD * inDepth) / outDepth
						dEnd := ((outD + 1) * inDepth) / outDepth
						hStart := (outH * inHeight) / outHeight
						hEnd := ((outH + 1) * inHeight) / outHeight
						wStart := (outW * inWidth) / outWidth
						wEnd := ((outW + 1) * inWidth) / outWidth

						maxVal := float32(-1e30)
						for d := dStart; d < dEnd; d++ {
							for h := hStart; h < hEnd; h++ {
								for w := wStart; w < wEnd; w++ {
									idx := channelOffset + d*inHeight*inWidth + h*inWidth + w
									val := src[idx]
									if val > maxVal {
										maxVal = val
									}
								}
							}
						}

						// Store max
						dstIdx := dstChannelOffset + outD*outHeight*outWidth + outH*outWidth + outW
						dst[dstIdx] = maxVal
					}
				}
			}
		}
	}
}
