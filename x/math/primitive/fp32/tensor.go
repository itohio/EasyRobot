package fp32

// Im2Col converts image patches to columns for GEMM-based convolution
// This is used to convert convolution operations to matrix multiplication
// im: input image [batchSize, channels, height, width] in row-major layout
// col: output columns [batchSize*outHeight*outWidth, channels*kernelH*kernelW]
// The output format is optimized for matrix multiplication
func Im2Col(
	col, im []float32,
	batchSize, channels int,
	height, width int,
	kernelH, kernelW int,
	padH, padW int,
	strideH, strideW int,
) {
	if batchSize == 0 || channels == 0 || height == 0 || width == 0 {
		return
	}

	// Calculate output dimensions
	outHeight := (height+2*padH-kernelH)/strideH + 1
	outWidth := (width+2*padW-kernelW)/strideW + 1
	channelKernelSize := kernelH * kernelW
	channelsKernelSize := channels * channelKernelSize

	// Index for output column
	colIdx := 0

	// For each batch
	for b := 0; b < batchSize; b++ {
		batchOffset := b * channels * height * width

		// For each output position (outH, outW)
		for outH := 0; outH < outHeight; outH++ {
			inTop := outH*strideH - padH
			for outW := 0; outW < outWidth; outW++ {
				inLeft := outW*strideW - padW

				dstBase := colIdx
				colIdx += channelsKernelSize

				// Use a fast path when the kernel window is fully inside
				if inTop >= 0 && inTop+kernelH <= height && inLeft >= 0 && inLeft+kernelW <= width {
					for c := 0; c < channels; c++ {
						channelOffset := batchOffset + c*height*width
						srcStart := channelOffset + inTop*width + inLeft
						dstChannel := dstBase + c*channelKernelSize

						for kh := 0; kh < kernelH; kh++ {
							srcRow := srcStart + kh*width
							dstRow := dstChannel + kh*kernelW
							copy(col[dstRow:dstRow+kernelW], im[srcRow:srcRow+kernelW])
						}
					}
					continue
				}

				// For each channel
				for c := 0; c < channels; c++ {
					channelOffset := batchOffset + c*height*width
					dstChannel := dstBase + c*channelKernelSize

					// For each kernel position
					for kh := 0; kh < kernelH; kh++ {
						dstRow := dstChannel + kh*kernelW
						inH := inTop + kh

						if inH < 0 || inH >= height {
							for kw := 0; kw < kernelW; kw++ {
								col[dstRow+kw] = 0
							}
							continue
						}

						rowOffset := channelOffset + inH*width
						for kw := 0; kw < kernelW; kw++ {
							inW := inLeft + kw
							if inW >= 0 && inW < width {
								col[dstRow+kw] = im[rowOffset+inW]
							} else {
								col[dstRow+kw] = 0
							}
						}
					}
				}
			}
		}
	}
}

// Col2Im converts columns back to image (inverse of Im2Col)
// col: input columns [batchSize*outHeight*outWidth, channels*kernelH*kernelW]
// im: output image [batchSize, channels, height, width] in row-major layout
// This function zeroes the destination slice before accumulating values so
// callers can safely reuse pooled buffers without manual clearing.
func Col2Im(
	im, col []float32,
	batchSize, channels int,
	height, width int,
	kernelH, kernelW int,
	padH, padW int,
	strideH, strideW int,
) {
	if batchSize == 0 || channels == 0 || height == 0 || width == 0 {
		return
	}

	total := batchSize * channels * height * width
	for i := 0; i < total && i < len(im); i++ {
		im[i] = 0
	}

	// Calculate output dimensions
	outHeight := (height+2*padH-kernelH)/strideH + 1
	outWidth := (width+2*padW-kernelW)/strideW + 1
	channelKernelSize := kernelH * kernelW
	channelsKernelSize := channels * channelKernelSize

	// Index for input column
	colIdx := 0

	// For each batch
	for b := 0; b < batchSize; b++ {
		batchOffset := b * channels * height * width

		// For each output position (outH, outW)
		for outH := 0; outH < outHeight; outH++ {
			inTop := outH*strideH - padH
			for outW := 0; outW < outWidth; outW++ {
				inLeft := outW*strideW - padW

				srcBase := colIdx
				colIdx += channelsKernelSize

				// Fast path: entire kernel fits within the bounds
				if inTop >= 0 && inTop+kernelH <= height && inLeft >= 0 && inLeft+kernelW <= width {
					for c := 0; c < channels; c++ {
						channelOffset := batchOffset + c*height*width
						dstStart := channelOffset + inTop*width + inLeft
						srcChannel := srcBase + c*channelKernelSize

						for kh := 0; kh < kernelH; kh++ {
							dstRow := dstStart + kh*width
							srcRow := srcChannel + kh*kernelW
							for kw := 0; kw < kernelW; kw++ {
								im[dstRow+kw] += col[srcRow+kw]
							}
						}
					}
					continue
				}

				// For each channel
				for c := 0; c < channels; c++ {
					channelOffset := batchOffset + c*height*width
					srcChannel := srcBase + c*channelKernelSize

					// For each kernel position
					for kh := 0; kh < kernelH; kh++ {
						srcRow := srcChannel + kh*kernelW
						inH := inTop + kh

						if inH < 0 || inH >= height {
							continue
						}

						rowOffset := channelOffset + inH*width
						for kw := 0; kw < kernelW; kw++ {
							inW := inLeft + kw
							if inW >= 0 && inW < width {
								im[rowOffset+inW] += col[srcRow+kw]
							}
						}
					}
				}
			}
		}
	}
}

// Conv2D performs 2D convolution with batched input by direct nested loops (no Im2Col, no GEMM)
// output: [batchSize, outChannels, outHeight, outWidth]
// input: [batchSize, inChannels, inHeight, inWidth]
// weights: [outChannels, inChannels, kernelH, kernelW]
// bias: optional bias [outChannels] (can be nil)
func Conv2D(
	output, input, weights []float32,
	batchSize, inChannels, outChannels int,
	inHeight, inWidth int,
	outHeight, outWidth int,
	kernelH, kernelW int,
	strideH, strideW int,
	padH, padW int,
	bias []float32,
) {
	// Direct convolution implementation - optimized for performance
	// This avoids the massive memory allocation and inefficient GEMM operations of Im2Col+GEMM

	for b := 0; b < batchSize; b++ {
		for oc := 0; oc < outChannels; oc++ {
			for oh := 0; oh < outHeight; oh++ {
				for ow := 0; ow < outWidth; ow++ {
					// Calculate output position
					outIdx := b*outChannels*outHeight*outWidth +
						oc*outHeight*outWidth +
						oh*outWidth + ow

					sum := float32(0.0)

					// Convolution kernel loop
					for kh := 0; kh < kernelH; kh++ {
						for kw := 0; kw < kernelW; kw++ {
							// Input position with padding
							ih := oh*strideH + kh - padH
							iw := ow*strideW + kw - padW

							// Skip if outside input bounds
							if ih < 0 || ih >= inHeight || iw < 0 || iw >= inWidth {
								continue
							}

							// Sum over input channels
							for ic := 0; ic < inChannels; ic++ {
								// Input index
								inIdx := b*inChannels*inHeight*inWidth +
									ic*inHeight*inWidth +
									ih*inWidth + iw

								// Weight index
								weightIdx := oc*inChannels*kernelH*kernelW +
									ic*kernelH*kernelW +
									kh*kernelW + kw

								sum += input[inIdx] * weights[weightIdx]
							}
						}
					}

					// Add bias if provided
					if bias != nil {
						sum += bias[oc]
					}

					output[outIdx] = sum
				}
			}
		}
	}
}

// Conv2DKernelGrad computes kernel gradients for 2D convolution
// input: [batchSize, inChannels, inHeight, inWidth]
// outputGrad: [batchSize, outChannels, outHeight, outWidth]
// kernelGrad: [outChannels, inChannels, kernelH, kernelW] (output)
func Conv2DKernelGrad(
	kernelGrad, input, outputGrad []float32,
	batchSize, inChannels, outChannels int,
	inHeight, inWidth int,
	outHeight, outWidth int,
	kernelH, kernelW int,
	strideH, strideW int,
	padH, padW int,
) {
	// Direct kernel gradient computation - much more efficient than Im2Col + GEMM
	// This avoids the massive memory allocation and inefficient GEMM operations

	// Initialize kernel gradients to zero
	kernelSize := outChannels * inChannels * kernelH * kernelW
	for i := 0; i < kernelSize; i++ {
		kernelGrad[i] = 0.0
	}

	for b := 0; b < batchSize; b++ {
		for oc := 0; oc < outChannels; oc++ {
			for oh := 0; oh < outHeight; oh++ {
				for ow := 0; ow < outWidth; ow++ {
					// Get output gradient value
					gradIdx := b*outChannels*outHeight*outWidth +
						oc*outHeight*outWidth +
						oh*outWidth + ow
					gradVal := outputGrad[gradIdx]

					// Convolution kernel loop for gradient accumulation
					for kh := 0; kh < kernelH; kh++ {
						for kw := 0; kw < kernelW; kw++ {
							// Input position with padding
							ih := oh*strideH + kh - padH
							iw := ow*strideW + kw - padW

							// Skip if outside input bounds
							if ih < 0 || ih >= inHeight || iw < 0 || iw >= inWidth {
								continue
							}

							// Accumulate gradients over input channels
							for ic := 0; ic < inChannels; ic++ {
								// Input index
								inIdx := b*inChannels*inHeight*inWidth +
									ic*inHeight*inWidth +
									ih*inWidth + iw

								// Kernel gradient index
								kernelIdx := oc*inChannels*kernelH*kernelW +
									ic*kernelH*kernelW +
									kh*kernelW + kw

								kernelGrad[kernelIdx] += input[inIdx] * gradVal
							}
						}
					}
				}
			}
		}
	}
}

// Conv1DKernelGrad computes kernel gradients for 1D convolution
// input: [batchSize, inChannels, inLength]
// outputGrad: [batchSize, outChannels, outLength]
// kernelGrad: [outChannels, inChannels, kernelLen] (output)
func Conv1DKernelGrad(
	kernelGrad, input, outputGrad []float32,
	batchSize, inChannels, outChannels int,
	inLength, outLength int,
	kernelLen int,
	stride, padding int,
) {
	if batchSize == 0 || inChannels == 0 || outChannels == 0 {
		return
	}

	kernelSize := inChannels * kernelLen
	im2colSize := batchSize * outLength

	// Allocate temporary buffers
	inputIm2Col := Pool.Get(im2colSize * kernelSize)
	defer Pool.Put(inputIm2Col)
	outputGradFlat := Pool.Get(im2colSize * outChannels)
	defer Pool.Put(outputGradFlat)

	// Step 1: Convert input to columns using Im2Col (treating as 2D with width=1)
	Im2Col(inputIm2Col, input, batchSize, inChannels, inLength, 1,
		kernelLen, 1, padding, 0, stride, 1)

	// Step 2: Flatten output gradient to matrix format
	// outputGrad: [batchSize, outChannels, outLength] -> [outChannels, batchSize*outLength]
	// (the left matrix of step 3 is outChannels x im2colSize, row-major, leading dimension im2colSize)
	for b := 0; b < batchSize; b++ {
		for outL := 0; outL < outLength; outL++ {
			for oc := 0; oc < outChannels; oc++ {
				srcIdx := b*outChannels*outLength +
					oc*outLength + outL
				dstIdx := oc*im2colSize + b*outLength + outL
				outputGradFlat[dstIdx] = outputGrad[srcIdx]
			}
		}
	}

	// Step 3: Compute kernel gradients using GEMM:
	// kernelGrad[outChannels, kernelSize] = outputGradFlat[outChannels, im2colSize] * inputIm2Col[im2colSize, kernelSize]
	Gemm_NN(kernelGrad, outputGradFlat, inputIm2Col,
		kernelSize,  // ldC
		im2colSize,  // ldA
		kernelSize,  // ldB
		outChannels, // M
		kernelSize,  // N
		im2colSize,  // K
		1.0,         // alpha
		0.0,         // beta
	)
}
