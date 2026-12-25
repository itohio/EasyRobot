// Average pooling: 1-D, 2-D (with backward), 3-D, global and adaptive 2-D.

package fp32

// AvgPool2D performs 2D average pooling on batched input
// dst: output [batchSize, channels, outHeight, outWidth]
// src: input [batchSize, channels, height, width]
// outHeight = (height + 2*padH - kernelH) / strideH + 1
// outWidth = (width + 2*padW - kernelW) / strideW + 1
func AvgPool2D(
	dst, src []float32,
	batchSize, channels, height, width int,
	kernelH, kernelW, strideH, strideW, padH, padW int,
) {
	if batchSize == 0 || channels == 0 || height == 0 || width == 0 {
		return
	}

	outHeight := (height+2*padH-kernelH)/strideH + 1
	outWidth := (width+2*padW-kernelW)/strideW + 1

	// Process each batch, channel, and output position
	for b := 0; b < batchSize; b++ {
		batchOffset := b * channels * height * width
		dstBatchOffset := b * channels * outHeight * outWidth

		for c := 0; c < channels; c++ {
			channelOffset := batchOffset + c*height*width
			dstChannelOffset := dstBatchOffset + c*outHeight*outWidth

			for outH := 0; outH < outHeight; outH++ {
				for outW := 0; outW < outWidth; outW++ {
					startH := outH*strideH - padH
					startW := outW*strideW - padW

					var sum float32
					var count int

					for kh := 0; kh < kernelH; kh++ {
						for kw := 0; kw < kernelW; kw++ {
							inH := startH + kh
							inW := startW + kw

							if inH >= 0 && inH < height && inW >= 0 && inW < width {
								idx := channelOffset + inH*width + inW
								sum += src[idx]
								count++
							}
						}
					}

					// Store average
					dstIdx := dstChannelOffset + outH*outWidth + outW
					if count > 0 {
						dst[dstIdx] = sum / float32(count)
					} else {
						dst[dstIdx] = 0
					}
				}
			}
		}
	}
}

// AvgPool2DBackward performs backward pass for 2D average pooling.
// gradInput: output gradient [batchSize, channels, inHeight, inWidth]. The slice
// is cleared before gradients are accumulated.
// gradOutput: input gradient [batchSize, channels, outHeight, outWidth]
// batchSize, channels, inHeight, inWidth: input dimensions
// outHeight, outWidth: output dimensions
// kernelH, kernelW, strideH, strideW, padH, padW: pooling parameters
// Routes gradient equally to all in-bounds input positions in each pooling window, divided by their count
// (the kernel area when the window does not reach into the padding).
func AvgPool2DBackward(
	gradInput, gradOutput []float32,
	batchSize, channels, inHeight, inWidth int,
	outHeight, outWidth int,
	kernelH, kernelW, strideH, strideW, padH, padW int,
) {
	if batchSize == 0 || channels == 0 || inHeight == 0 || inWidth == 0 {
		return
	}

	gradTotal := batchSize * channels * inHeight * inWidth
	for i := 0; i < gradTotal && i < len(gradInput); i++ {
		gradInput[i] = 0
	}

	// Process each batch, channel, and output position
	for b := 0; b < batchSize; b++ {
		batchOffset := b * channels * inHeight * inWidth
		gradOutputBatchOffset := b * channels * outHeight * outWidth

		for c := 0; c < channels; c++ {
			channelOffset := batchOffset + c*inHeight*inWidth
			gradOutputChannelOffset := gradOutputBatchOffset + c*outHeight*outWidth

			for outH := 0; outH < outHeight; outH++ {
				for outW := 0; outW < outWidth; outW++ {
					gradOutputIdx := gradOutputChannelOffset + outH*outWidth + outW
					gradVal := gradOutput[gradOutputIdx]

					startH := outH*strideH - padH
					startW := outW*strideW - padW

					// Count valid positions in the pooling window to mirror forward averaging
					var count int
					for kh := 0; kh < kernelH; kh++ {
						for kw := 0; kw < kernelW; kw++ {
							inH := startH + kh
							inW := startW + kw
							if inH >= 0 && inH < inHeight && inW >= 0 && inW < inWidth {
								count++
							}
						}
					}

					if count == 0 {
						continue
					}

					gradPerPosition := gradVal / float32(count)

					for kh := 0; kh < kernelH; kh++ {
						for kw := 0; kw < kernelW; kw++ {
							inH := startH + kh
							inW := startW + kw

							if inH >= 0 && inH < inHeight && inW >= 0 && inW < inWidth {
								idx := channelOffset + inH*inWidth + inW
								gradInput[idx] += gradPerPosition
							}
						}
					}
				}
			}
		}
	}
}

// GlobalAvgPool2D performs global average pooling
// dst: output [batchSize, channels]
// src: input [batchSize, channels, height, width]
func GlobalAvgPool2D(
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

			var sum float32
			count := height * width

			for h := 0; h < height; h++ {
				for w := 0; w < width; w++ {
					idx := channelOffset + h*width + w
					sum += src[idx]
				}
			}

			// Store average
			dstIdx := dstBatchOffset + c
			dst[dstIdx] = sum / float32(count)
		}
	}
}

// AdaptiveAvgPool2D performs adaptive average pooling to a fixed output size
// dst: output [batchSize, channels, outHeight, outWidth]
// src: input [batchSize, channels, height, width]
// This divides the input into approximately equal regions and averages each region
func AdaptiveAvgPool2D(
	dst, src []float32,
	batchSize, channels, height, width, outHeight, outWidth int,
) {
	if batchSize == 0 || channels == 0 || height == 0 || width == 0 || outHeight == 0 || outWidth == 0 {
		return
	}

	// Process each batch, channel, and output position
	for b := 0; b < batchSize; b++ {
		batchOffset := b * channels * height * width
		dstBatchOffset := b * channels * outHeight * outWidth

		for c := 0; c < channels; c++ {
			channelOffset := batchOffset + c*height*width
			dstChannelOffset := dstBatchOffset + c*outHeight*outWidth

			for outH := 0; outH < outHeight; outH++ {
				for outW := 0; outW < outWidth; outW++ {
					// Calculate the region in input to average
					// We divide the input evenly across output positions
					hStart := (outH * height) / outHeight
					hEnd := ((outH + 1) * height) / outHeight
					wStart := (outW * width) / outWidth
					wEnd := ((outW + 1) * width) / outWidth

					var sum float32
					count := 0

					for h := hStart; h < hEnd; h++ {
						for w := wStart; w < wEnd; w++ {
							idx := channelOffset + h*width + w
							sum += src[idx]
							count++
						}
					}

					// Store average
					dstIdx := dstChannelOffset + outH*outWidth + outW
					if count > 0 {
						dst[dstIdx] = sum / float32(count)
					} else {
						dst[dstIdx] = 0
					}
				}
			}
		}
	}
}

// AvgPool1D performs 1D average pooling on batched input
// dst: output [batchSize, channels, outLength]
// src: input [batchSize, channels, length]
// outLength = (length + 2*padding - kernelLen) / stride + 1
func AvgPool1D(
	dst, src []float32,
	batchSize, channels, length int,
	kernelLen, stride, padding int,
) {
	if batchSize == 0 || channels == 0 || length == 0 {
		return
	}

	outLength := (length+2*padding-kernelLen)/stride + 1

	// Process each batch, channel, and output position
	for b := 0; b < batchSize; b++ {
		batchOffset := b * channels * length
		dstBatchOffset := b * channels * outLength

		for c := 0; c < channels; c++ {
			channelOffset := batchOffset + c*length
			dstChannelOffset := dstBatchOffset + c*outLength

			for outL := 0; outL < outLength; outL++ {
				startL := outL*stride - padding

				var sum float32
				var count int

				for kl := 0; kl < kernelLen; kl++ {
					inL := startL + kl

					if inL >= 0 && inL < length {
						idx := channelOffset + inL
						sum += src[idx]
						count++
					}
				}

				// Store average
				dstIdx := dstChannelOffset + outL
				if count > 0 {
					dst[dstIdx] = sum / float32(count)
				} else {
					dst[dstIdx] = 0
				}
			}
		}
	}
}

// AvgPool3D performs 3D average pooling on batched input
// dst: output [batchSize, channels, outDepth, outHeight, outWidth]
// src: input [batchSize, channels, depth, height, width]
// outDepth = (depth + 2*padD - kernelD) / strideD + 1
// outHeight = (height + 2*padH - kernelH) / strideH + 1
// outWidth = (width + 2*padW - kernelW) / strideW + 1
func AvgPool3D(
	dst, src []float32,
	batchSize, channels, depth, height, width int,
	kernelD, kernelH, kernelW, strideD, strideH, strideW, padD, padH, padW int,
) {
	if batchSize == 0 || channels == 0 || depth == 0 || height == 0 || width == 0 {
		return
	}

	outDepth := (depth+2*padD-kernelD)/strideD + 1
	outHeight := (height+2*padH-kernelH)/strideH + 1
	outWidth := (width+2*padW-kernelW)/strideW + 1

	// Process each batch, channel, and output position
	for b := 0; b < batchSize; b++ {
		batchOffset := b * channels * depth * height * width
		dstBatchOffset := b * channels * outDepth * outHeight * outWidth

		for c := 0; c < channels; c++ {
			channelOffset := batchOffset + c*depth*height*width
			dstChannelOffset := dstBatchOffset + c*outDepth*outHeight*outWidth

			for outD := 0; outD < outDepth; outD++ {
				for outH := 0; outH < outHeight; outH++ {
					for outW := 0; outW < outWidth; outW++ {
						startD := outD*strideD - padD
						startH := outH*strideH - padH
						startW := outW*strideW - padW

						var sum float32
						var count int

						for kd := 0; kd < kernelD; kd++ {
							for kh := 0; kh < kernelH; kh++ {
								for kw := 0; kw < kernelW; kw++ {
									inD := startD + kd
									inH := startH + kh
									inW := startW + kw

									if inD >= 0 && inD < depth && inH >= 0 && inH < height && inW >= 0 && inW < width {
										idx := channelOffset + inD*height*width + inH*width + inW
										sum += src[idx]
										count++
									}
								}
							}
						}

						// Store average
						dstIdx := dstChannelOffset + outD*outHeight*outWidth + outH*outWidth + outW
						if count > 0 {
							dst[dstIdx] = sum / float32(count)
						} else {
							dst[dstIdx] = 0
						}
					}
				}
			}
		}
	}
}
