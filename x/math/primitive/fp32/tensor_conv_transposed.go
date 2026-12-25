// Transposed convolutions: 2-D, 2-D with output padding and 3-D.

package fp32

// Conv2DTransposed performs transposed 2D convolution (deconvolution)
// This is the inverse operation of Conv2D
// output: [batchSize, outChannels, outHeight, outWidth]
// input: [batchSize, inChannels, inHeight, inWidth]
// weights: [inChannels, outChannels, kernelH, kernelW] (transposed from Conv2D)
func Conv2DTransposed(
	output, input, weights []float32,
	batchSize, inChannels, outChannels int,
	inHeight, inWidth int,
	outHeight, outWidth int,
	kernelH, kernelW int,
	strideH, strideW int,
	padH, padW int,
	bias []float32,
) {
	if batchSize == 0 || inChannels == 0 || outChannels == 0 {
		return
	}

	// Initialize output to zero
	outputSize := batchSize * outChannels * outHeight * outWidth
	for i := 0; i < outputSize; i++ {
		output[i] = 0
	}

	// For each batch
	for b := 0; b < batchSize; b++ {
		batchInOffset := b * inChannels * inHeight * inWidth
		batchOutOffset := b * outChannels * outHeight * outWidth

		// For each input channel
		for ic := 0; ic < inChannels; ic++ {
			icOffset := batchInOffset + ic*inHeight*inWidth

			// For each output channel
			for oc := 0; oc < outChannels; oc++ {
				ocOffset := batchOutOffset + oc*outHeight*outWidth

				// Get weights for this filter: [inChannels, outChannels, kernelH, kernelW]
				// weights[ic][oc][kh][kw]
				weightOffset := ic*outChannels*kernelH*kernelW +
					oc*kernelH*kernelW

				// For each input position
				for inH := 0; inH < inHeight; inH++ {
					for inW := 0; inW < inWidth; inW++ {
						// Calculate corresponding output position
						outH := inH*strideH - padH
						outW := inW*strideW - padW

						// Get input value
						inIdx := icOffset + inH*inWidth + inW
						inVal := input[inIdx]

						// Apply kernel
						for kh := 0; kh < kernelH; kh++ {
							for kw := 0; kw < kernelW; kw++ {
								// Calculate output position
								oh := outH + kh
								ow := outW + kw

								// Check bounds
								if oh >= 0 && oh < outHeight && ow >= 0 && ow < outWidth {
									// Get weight
									weightIdx := weightOffset + kh*kernelW + kw
									weight := weights[weightIdx]

									// Accumulate to output
									outIdx := ocOffset + oh*outWidth + ow
									output[outIdx] += inVal * weight
								}
							}
						}
					}
				}
			}
		}
	}

	// Add bias if provided
	if bias != nil {
		for b := 0; b < batchSize; b++ {
			for oc := 0; oc < outChannels; oc++ {
				biasVal := bias[oc]
				ocOffset := b*outChannels*outHeight*outWidth + oc*outHeight*outWidth
				for outH := 0; outH < outHeight; outH++ {
					for outW := 0; outW < outWidth; outW++ {
						outIdx := ocOffset + outH*outWidth + outW
						output[outIdx] += biasVal
					}
				}
			}
		}
	}
}

// Conv2DTransposedWithOutputPadding performs transposed 2D convolution with output padding
// This extends Conv2DTransposed to support output padding, which is useful in some GAN architectures
// where the output size needs fine-grained control.
// output: [batchSize, outChannels, outHeight, outWidth]
// input: [batchSize, inChannels, inHeight, inWidth]
// weights: [inChannels, outChannels, kernelH, kernelW]
// outputPadH, outputPadW: additional padding applied to output dimensions
func Conv2DTransposedWithOutputPadding(
	output, input, weights []float32,
	batchSize, inChannels, outChannels int,
	inHeight, inWidth int,
	outHeight, outWidth int,
	kernelH, kernelW int,
	strideH, strideW int,
	padH, padW int,
	outputPadH, outputPadW int,
	bias []float32,
) {
	if batchSize == 0 || inChannels == 0 || outChannels == 0 {
		return
	}

	// Initialize output to zero
	outputSize := batchSize * outChannels * outHeight * outWidth
	for i := 0; i < outputSize; i++ {
		output[i] = 0
	}

	// For each batch
	for b := 0; b < batchSize; b++ {
		batchInOffset := b * inChannels * inHeight * inWidth
		batchOutOffset := b * outChannels * outHeight * outWidth

		// For each input channel
		for ic := 0; ic < inChannels; ic++ {
			icOffset := batchInOffset + ic*inHeight*inWidth

			// For each output channel
			for oc := 0; oc < outChannels; oc++ {
				ocOffset := batchOutOffset + oc*outHeight*outWidth

				// Get weights for this filter: [inChannels, outChannels, kernelH, kernelW]
				weightOffset := ic*outChannels*kernelH*kernelW + oc*kernelH*kernelW

				// For each input position
				for inH := 0; inH < inHeight; inH++ {
					for inW := 0; inW < inWidth; inW++ {
						// Calculate corresponding output position with output padding
						outH := inH*strideH - padH + outputPadH
						outW := inW*strideW - padW + outputPadW

						// Get input value
						inIdx := icOffset + inH*inWidth + inW
						inVal := input[inIdx]

						// Apply kernel
						for kh := 0; kh < kernelH; kh++ {
							for kw := 0; kw < kernelW; kw++ {
								// Calculate output position
								oh := outH + kh
								ow := outW + kw

								// Check bounds (output padding may cause positions outside valid range)
								if oh >= 0 && oh < outHeight && ow >= 0 && ow < outWidth {
									// Get weight
									weightIdx := weightOffset + kh*kernelW + kw
									weight := weights[weightIdx]

									// Accumulate to output
									outIdx := ocOffset + oh*outWidth + ow
									output[outIdx] += inVal * weight
								}
							}
						}
					}
				}
			}
		}
	}

	// Add bias if provided
	if bias != nil {
		for b := 0; b < batchSize; b++ {
			for oc := 0; oc < outChannels; oc++ {
				biasVal := bias[oc]
				ocOffset := b*outChannels*outHeight*outWidth + oc*outHeight*outWidth
				for outH := 0; outH < outHeight; outH++ {
					for outW := 0; outW < outWidth; outW++ {
						outIdx := ocOffset + outH*outWidth + outW
						output[outIdx] += biasVal
					}
				}
			}
		}
	}
}

// Conv3DTransposed performs transposed 3D convolution (deconvolution)
// This is the inverse operation of Conv3D, extended to 3D spatial dimensions.
// dst: output [batchSize, outChannels, outDepth, outHeight, outWidth]
// src: input [batchSize, inChannels, inDepth, inHeight, inWidth]
// kernel: transposed kernels [inChannels, outChannels, kernelD, kernelH, kernelW]
// bias: bias terms [outChannels] (optional, can be nil)
func Conv3DTransposed(
	dst, src, kernel, bias []float32,
	batchSize, inChannels, outChannels int,
	inDepth, inHeight, inWidth int,
	outDepth, outHeight, outWidth int,
	kernelD, kernelH, kernelW int,
	strideD, strideH, strideW int,
	padD, padH, padW int,
) {
	if batchSize == 0 || inChannels == 0 || outChannels == 0 {
		return
	}

	// Initialize output to zero
	outputSize := batchSize * outChannels * outDepth * outHeight * outWidth
	for i := 0; i < outputSize; i++ {
		dst[i] = 0
	}

	// For each batch
	for b := 0; b < batchSize; b++ {
		batchInOffset := b * inChannels * inDepth * inHeight * inWidth
		batchOutOffset := b * outChannels * outDepth * outHeight * outWidth

		// For each input channel
		for ic := 0; ic < inChannels; ic++ {
			icOffset := batchInOffset + ic*inDepth*inHeight*inWidth

			// For each output channel
			for oc := 0; oc < outChannels; oc++ {
				ocOffset := batchOutOffset + oc*outDepth*outHeight*outWidth

				// Get weights for this filter: [inChannels, outChannels, kernelD, kernelH, kernelW]
				weightOffset := ic*outChannels*kernelD*kernelH*kernelW + oc*kernelD*kernelH*kernelW

				// For each input position
				for inD := 0; inD < inDepth; inD++ {
					for inH := 0; inH < inHeight; inH++ {
						for inW := 0; inW < inWidth; inW++ {
							// Calculate corresponding output position
							outD := inD*strideD - padD
							outH := inH*strideH - padH
							outW := inW*strideW - padW

							// Get input value
							inIdx := icOffset + inD*inHeight*inWidth + inH*inWidth + inW
							inVal := src[inIdx]

							// Apply kernel
							for kd := 0; kd < kernelD; kd++ {
								for kh := 0; kh < kernelH; kh++ {
									for kw := 0; kw < kernelW; kw++ {
										// Calculate output position
										od := outD + kd
										oh := outH + kh
										ow := outW + kw

										// Check bounds
										if od >= 0 && od < outDepth && oh >= 0 && oh < outHeight && ow >= 0 && ow < outWidth {
											// Get weight
											weightIdx := weightOffset + kd*kernelH*kernelW + kh*kernelW + kw
											weight := kernel[weightIdx]

											// Accumulate to output
											outIdx := ocOffset + od*outHeight*outWidth + oh*outWidth + ow
											dst[outIdx] += inVal * weight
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

	// Add bias if provided
	if bias != nil {
		for b := 0; b < batchSize; b++ {
			for oc := 0; oc < outChannels; oc++ {
				biasVal := bias[oc]
				ocOffset := b*outChannels*outDepth*outHeight*outWidth + oc*outDepth*outHeight*outWidth
				for outD := 0; outD < outDepth; outD++ {
					for outH := 0; outH < outHeight; outH++ {
						for outW := 0; outW < outWidth; outW++ {
							outIdx := ocOffset + outD*outHeight*outWidth + outH*outWidth + outW
							dst[outIdx] += biasVal
						}
					}
				}
			}
		}
	}
}
