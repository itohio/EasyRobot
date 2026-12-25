// Max pooling: 1-D, 2-D (with indices and backward) and 3-D.

package fp32

// MaxPool2D performs 2D max pooling on batched input
// dst: output [batchSize, channels, outHeight, outWidth]
// src: input [batchSize, channels, height, width]
// outHeight = (height + 2*padH - kernelH) / strideH + 1
// outWidth = (width + 2*padW - kernelW) / strideW + 1
func MaxPool2D(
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
					// Calculate input window position
					startH := outH*strideH - padH
					startW := outW*strideW - padW

					// Find max in window
					maxVal := float32(-1e30)
					for kh := 0; kh < kernelH; kh++ {
						for kw := 0; kw < kernelW; kw++ {
							inH := startH + kh
							inW := startW + kw

							if inH >= 0 && inH < height && inW >= 0 && inW < width {
								idx := channelOffset + inH*width + inW
								val := src[idx]
								if val > maxVal {
									maxVal = val
								}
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

// MaxPool2DWithIndices performs 2D max pooling and stores indices of max elements
// dst: output [batchSize, channels, outHeight, outWidth]
// indices: output indices [batchSize, channels, outHeight, outWidth] as int32 (linear indices into src)
// src: input [batchSize, channels, height, width]
// outHeight = (height + 2*padH - kernelH) / strideH + 1
// outWidth = (width + 2*padW - kernelW) / strideW + 1
// Indices are stored as linear indices into the flattened input tensor for efficient backward pass
func MaxPool2DWithIndices(
	dst, src []float32,
	indices []int32,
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
		indicesBatchOffset := b * channels * outHeight * outWidth

		for c := 0; c < channels; c++ {
			channelOffset := batchOffset + c*height*width
			dstChannelOffset := dstBatchOffset + c*outHeight*outWidth
			indicesChannelOffset := indicesBatchOffset + c*outHeight*outWidth

			for outH := 0; outH < outHeight; outH++ {
				for outW := 0; outW < outWidth; outW++ {
					// Calculate input window position
					startH := outH*strideH - padH
					startW := outW*strideW - padW

					// Find max in window and store index
					maxVal := float32(-1e30)
					maxIdx := int32(-1)
					for kh := 0; kh < kernelH; kh++ {
						for kw := 0; kw < kernelW; kw++ {
							inH := startH + kh
							inW := startW + kw

							if inH >= 0 && inH < height && inW >= 0 && inW < width {
								idx := channelOffset + inH*width + inW
								val := src[idx]
								if val > maxVal {
									maxVal = val
									maxIdx = int32(idx)
								}
							}
						}
					}

					// Store max value and index
					dstIdx := dstChannelOffset + outH*outWidth + outW
					dst[dstIdx] = maxVal
					indicesIdx := indicesChannelOffset + outH*outWidth + outW
					indices[indicesIdx] = maxIdx
				}
			}
		}
	}
}

// MaxPool2DBackward performs backward pass for 2D max pooling.
// gradInput: output gradient [batchSize, channels, inHeight, inWidth]. The slice
// is cleared before gradients are accumulated so callers do not need to
// pre-initialize pooled buffers.
// gradOutput: input gradient [batchSize, channels, outHeight, outWidth]
// indices: indices from forward pass [batchSize, channels, outHeight, outWidth] as int32
// src: original input [batchSize, channels, inHeight, inWidth] (used to resolve ties when multiple positions have same max)
// batchSize, channels, inHeight, inWidth: input dimensions
// outHeight, outWidth: output dimensions
// kernelH, kernelW, strideH, strideW, padH, padW: pooling parameters
// Routes gradients to input positions that produced the maximum value during forward pass.
// If multiple positions had the same max value, the gradient is divided equally among them.
func MaxPool2DBackward(
	gradInput, gradOutput []float32,
	indices []int32,
	src []float32,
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
		indicesBatchOffset := b * channels * outHeight * outWidth

		for c := 0; c < channels; c++ {
			channelOffset := batchOffset + c*inHeight*inWidth
			gradOutputChannelOffset := gradOutputBatchOffset + c*outHeight*outWidth
			indicesChannelOffset := indicesBatchOffset + c*outHeight*outWidth

			for outH := 0; outH < outHeight; outH++ {
				for outW := 0; outW < outWidth; outW++ {
					// Get output gradient value
					gradOutputIdx := gradOutputChannelOffset + outH*outWidth + outW
					gradVal := gradOutput[gradOutputIdx]

					// Get index from forward pass
					indicesIdx := indicesChannelOffset + outH*outWidth + outW
					maxIdx := indices[indicesIdx]

					if maxIdx >= 0 {
						// Get max value from original input to identify all positions with same value
						maxVal := src[maxIdx]

						// Calculate input window position
						startH := outH*strideH - padH
						startW := outW*strideW - padW

						// Count how many input positions had the max value (for tie-breaking)
						maxCount := 0
						for kh := 0; kh < kernelH; kh++ {
							for kw := 0; kw < kernelW; kw++ {
								inH := startH + kh
								inW := startW + kw

								if inH >= 0 && inH < inHeight && inW >= 0 && inW < inWidth {
									idx := channelOffset + inH*inWidth + inW
									val := src[idx]
									// Use epsilon for floating point comparison
									epsilon := float32(1e-6)
									diff := val - maxVal
									if diff > -epsilon && diff < epsilon {
										maxCount++
									}
								}
							}
						}

						// Route gradient equally to all positions that had the max value
						if maxCount > 0 {
							gradPerPosition := gradVal / float32(maxCount)
							for kh := 0; kh < kernelH; kh++ {
								for kw := 0; kw < kernelW; kw++ {
									inH := startH + kh
									inW := startW + kw

									if inH >= 0 && inH < inHeight && inW >= 0 && inW < inWidth {
										idx := channelOffset + inH*inWidth + inW
										val := src[idx]
										// Use epsilon for floating point comparison
										epsilon := float32(1e-6)
										diff := val - maxVal
										if diff > -epsilon && diff < epsilon {
											gradInput[idx] += gradPerPosition
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}
}

// MaxPool1D performs 1D max pooling on batched input
// dst: output [batchSize, channels, outLength]
// src: input [batchSize, channels, length]
// outLength = (length + 2*padding - kernelLen) / stride + 1
func MaxPool1D(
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
				// Calculate input window position
				startL := outL*stride - padding

				// Find max in window
				maxVal := float32(-1e30)
				for kl := 0; kl < kernelLen; kl++ {
					inL := startL + kl

					if inL >= 0 && inL < length {
						idx := channelOffset + inL
						val := src[idx]
						if val > maxVal {
							maxVal = val
						}
					}
				}

				// Store max
				dstIdx := dstChannelOffset + outL
				dst[dstIdx] = maxVal
			}
		}
	}
}

// MaxPool3D performs 3D max pooling on batched input
// dst: output [batchSize, channels, outDepth, outHeight, outWidth]
// src: input [batchSize, channels, depth, height, width]
// outDepth = (depth + 2*padD - kernelD) / strideD + 1
// outHeight = (height + 2*padH - kernelH) / strideH + 1
// outWidth = (width + 2*padW - kernelW) / strideW + 1
func MaxPool3D(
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
						// Calculate input window position
						startD := outD*strideD - padD
						startH := outH*strideH - padH
						startW := outW*strideW - padW

						// Find max in window
						maxVal := float32(-1e30)
						for kd := 0; kd < kernelD; kd++ {
							for kh := 0; kh < kernelH; kh++ {
								for kw := 0; kw < kernelW; kw++ {
									inD := startD + kd
									inH := startH + kh
									inW := startW + kw

									if inD >= 0 && inD < depth && inH >= 0 && inH < height && inW >= 0 && inW < width {
										idx := channelOffset + inD*height*width + inH*width + inW
										val := src[idx]
										if val > maxVal {
											maxVal = val
										}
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
