package layers

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/nn/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
	tensorTypes "github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// Dense parameter indices (use standard types.ParamWeights, types.ParamBiases from base)

// Dense represents a fully connected (linear) layer.
type Dense struct {
	Base
	inFeatures  int
	outFeatures int
	hasBias     bool
	// Pre-allocated scratch tensor for backward pass optimization (single sample case)
	gradInput2D tensorTypes.Tensor // For [1, inFeatures] intermediate in backward pass
	// Pre-allocated bias tensor reshaped for batch case: [1, outFeatures] view of bias, reused across forward passes
	biasReshaped tensorTypes.Tensor // Reshaped bias [outFeatures] -> [1, outFeatures] (view, no allocation)
	// Pre-allocated broadcasted bias tensor for batch case: [batch, outFeatures]
	biasBroadcast tensorTypes.Tensor // For [batch, outFeatures] broadcasted bias
}

// NewDense creates a new Dense layer with the given input and output features.
// Weight initialization is not handled here - weights must be set externally.
// Accepts Base Option types.
func NewDense(inFeatures, outFeatures int, opts ...Option) (*Dense, error) {
	if inFeatures <= 0 {
		return nil, fmt.Errorf("Dense: inFeatures must be positive, got %d", inFeatures)
	}
	if outFeatures <= 0 {
		return nil, fmt.Errorf("Dense: outFeatures must be positive, got %d", outFeatures)
	}

	// Create Base without options first
	base := NewBase("dense")

	dense := &Dense{
		Base:        base,
		inFeatures:  inFeatures,
		outFeatures: outFeatures,
		hasBias:     true, // Always create bias by default
	}

	// Parse options first to get data type (if specified) and any pre-set weights/biases
	dense.Base.ParseOptions(opts...)

	// Initialize parameters using Parameter.Init()
	// This will use provided weights/biases if set via options, or initialize with XavierUniform
	dtype := dense.Base.DataType()

	// Initialize weights parameter
	dense.Base.initParam(types.ParamWeights)
	weightParam, _ := dense.Base.Parameter(types.ParamWeights)
	weightParam.Init(dtype, tensor.NewShape(inFeatures, outFeatures), types.ParamWeights, inFeatures, outFeatures, dense.Base.rng, dense.Base.CanLearn())
	dense.Base.SetParam(types.ParamWeights, weightParam)

	// Initialize bias parameter
	dense.Base.initParam(types.ParamBiases)
	biasParam, _ := dense.Base.Parameter(types.ParamBiases)
	biasParam.Init(dtype, tensor.NewShape(outFeatures), types.ParamBiases, 1, outFeatures, dense.Base.rng, dense.Base.CanLearn())
	dense.Base.SetParam(types.ParamBiases, biasParam)

	return dense, nil
}

// Init initializes the layer, creating internal computation tensors.
func (d *Dense) Init(inputShape shape.Shape) error {
	if d == nil {
		return fmt.Errorf("Dense.Init: nil layer")
	}

	// Validate input shape matches inFeatures
	if len(inputShape) == 1 {
		if inputShape[0] != d.inFeatures {
			return fmt.Errorf("Dense.Init: input shape %v incompatible with inFeatures %d", inputShape, d.inFeatures)
		}
	} else if len(inputShape) == 2 {
		if inputShape[1] != d.inFeatures {
			return fmt.Errorf("Dense.Init: input shape %v incompatible with inFeatures %d", inputShape, d.inFeatures)
		}
	} else {
		return fmt.Errorf("Dense.Init: input must be 1D or 2D, got %dD", len(inputShape))
	}

	// Compute output shape
	var outputShape shape.Shape
	if len(inputShape) == 1 {
		outputShape = tensor.NewShape(d.outFeatures)
	} else {
		outputShape = tensor.NewShape(inputShape[0], d.outFeatures)
	}

	// Allocate output tensor
	outputSize := 1
	for _, dim := range outputShape {
		outputSize *= dim
	}
	d.Base.AllocOutput(outputShape, outputSize)

	// Pre-allocate bias tensors for batch case (only if 2D input and has bias)
	if len(inputShape) == 2 && d.hasBias {
		batchSize := inputShape[0]

		// Reshape bias to [1, outFeatures] once (creates view, no allocation)
		biasParam, ok := d.Base.Parameter(types.ParamBiases)
		if ok && !tensor.IsNil(biasParam.Data) {
			d.biasReshaped = biasParam.Data.Reshape(nil, tensor.NewShape(1, d.outFeatures))
		}

		// Pre-allocate broadcasted bias tensor: [batch, outFeatures]
		biasBroadcastShape := tensor.NewShape(batchSize, d.outFeatures)
		dtype := d.Base.DataType()
		d.biasBroadcast = tensor.New(dtype, biasBroadcastShape)
	}

	return nil
}

// Forward computes the forward pass: output = input @ weight + bias.
// Computes directly into pre-allocated output tensor.
func (d *Dense) Forward(input tensorTypes.Tensor) (tensorTypes.Tensor, error) {
	if d == nil {
		return nil, fmt.Errorf("Dense.Forward: nil layer")
	}

	if tensor.IsNil(input) {
		return nil, fmt.Errorf("Dense.Forward: empty input")
	}

	// Store input
	d.Base.StoreInput(input)

	// Get pre-allocated output tensor
	output := d.Base.Output()
	if tensor.IsNil(output) {
		return nil, fmt.Errorf("Dense.Forward: output not allocated, must call Init first")
	}

	// Compute linear transformation directly into output tensor
	// output = input @ weight + bias
	weightParam, ok := d.Base.Parameter(types.ParamWeights)
	if !ok || tensor.IsNil(weightParam.Data) {
		return nil, fmt.Errorf("Dense.Forward: weight parameter not initialized")
	}
	var biasParam tensorTypes.Tensor
	if d.hasBias {
		biasParamVal, ok := d.Base.Parameter(types.ParamBiases)
		if ok && !tensor.IsNil(biasParamVal.Data) {
			biasParam = biasParamVal.Data
		}
	}
	if err := d.computeLinear(input, weightParam.Data, biasParam, output); err != nil {
		return nil, fmt.Errorf("Dense.Forward: Linear operation failed: %w", err)
	}

	// Store output
	d.Base.StoreOutput(output)
	return output, nil
}

// computeLinear computes output = input @ weight + bias directly into output tensor.
// Uses weight's data type for all operations. Input and output must have compatible data types.
func (d *Dense) computeLinear(input tensorTypes.Tensor, weight tensorTypes.Tensor, bias tensorTypes.Tensor, output tensorTypes.Tensor) error {
	inputShape := input.Shape()
	weightShape := weight.Shape()
	outFeatures := weightShape[1]

	if len(inputShape) == 1 {
		// Single sample: [inFeatures] → [outFeatures]
		// output = input @ weight = weight^T @ input
		// Use tensors directly - they already have the correct shapes
		output.MatVecMulTransposed(output, weight, input, 1.0, 0.0)

		if bias.Shape().Rank() > 0 {
			biasShape := bias.Shape()
			if len(biasShape) == 1 && biasShape[0] == outFeatures {
				output.AddScaled(output, bias, 1.0)
			}
		}
	} else if len(inputShape) == 2 {
		// Batch: [batch, inFeatures] → [batch, outFeatures]
		// Use MatMul: output = input @ weight
		input.MatMul(output, weight)

		if bias.Shape().Rank() > 0 {
			biasShape := bias.Shape()
			if len(biasShape) == 1 && biasShape[0] == outFeatures {
				// Add bias: use pre-reshaped bias [1, outFeatures] (from Init, no allocation),
				// broadcast to [batch, outFeatures] using pre-allocated tensor (no allocation),
				// then add directly (shapes match, no allocation)
				if !tensor.IsNil(d.biasReshaped) && !tensor.IsNil(d.biasBroadcast) {
					d.biasReshaped.BroadcastTo(d.biasBroadcast, output.Shape())
					output.AddScaled(output, d.biasBroadcast, 1.0)
				}
			}
		}
	}

	return nil
}

// Backward computes gradients w.r.t. input, weight, and bias.
// Uses stored input/output from Forward pass.
func (d *Dense) Backward(gradOutput tensorTypes.Tensor) (tensorTypes.Tensor, error) {
	if d == nil {
		return nil, fmt.Errorf("Dense.Backward: nil layer")
	}

	if tensor.IsNil(gradOutput) {
		return nil, fmt.Errorf("Dense.Backward: empty gradOutput")
	}

	input := d.Base.Input()
	if tensor.IsNil(input) {
		return nil, fmt.Errorf("Dense.Backward: input not stored, must call Forward first")
	}

	output := d.Base.Output()
	if tensor.IsNil(output) {
		return nil, fmt.Errorf("Dense.Backward: output not stored, must call Forward first")
	}

	inputPtr := input

	// Compute gradient w.r.t. weight: gradWeight = gradOutput^T @ input
	// For batch: gradWeight = sum over batch of (input^T @ gradOutput)
	// For single sample: gradWeight = input^T @ gradOutput
	inputShape := inputPtr.Shape()
	if len(inputShape) == 1 {
		// Single sample: [inFeatures]
		// gradWeight shape: [inFeatures, outFeatures]
		// gradWeight = input^T @ gradOutput
		// Only compute gradients if CanLearn is true
		weightParam, ok := d.Base.Parameter(types.ParamWeights)
		if !ok || tensor.IsNil(weightParam.Data) {
			return nil, fmt.Errorf("Dense.Backward: weight parameter not initialized")
		}
		weightDtype := weightParam.Data.DataType()
		if d.Base.CanLearn() && weightParam.RequiresGrad {
			if tensor.IsNil(weightParam.Grad) {
				weightParam.Grad = tensor.New(weightDtype, tensor.NewShape(d.inFeatures, d.outFeatures))
			}
			// Use MatMulTransposed: gradWeight = input^T @ gradOutput
			// Reshape input and gradOutput to 2D for matrix operations
			inputReshaped := input.Reshape(nil, tensor.NewShape(1, d.inFeatures))
			gradReshaped := gradOutput.Reshape(nil, tensor.NewShape(1, d.outFeatures))
			inputReshaped.MatMulTransposed(weightParam.Grad, gradReshaped, true, false)
			d.Base.SetParam(types.ParamWeights, weightParam)
		}

		// Compute gradient w.r.t. bias: gradBias = gradOutput
		// Only compute gradients if CanLearn is true
		if d.hasBias {
			biasParam, ok := d.Base.Parameter(types.ParamBiases)
			if d.Base.CanLearn() && ok && !tensor.IsNil(biasParam.Data) && biasParam.RequiresGrad {
				if tensor.IsNil(biasParam.Grad) {
					biasParam.Grad = tensor.New(weightDtype, tensor.NewShape(d.outFeatures))
				}
				// Copy gradOutput directly (same shape) - Copy replaces the destination
				biasParam.Grad.Copy(gradOutput)
				d.Base.SetParam(types.ParamBiases, biasParam)
			}
		}

		// Compute gradient w.r.t. input: gradInput = gradOutput @ weight^T
		// Use gradOutput's data type to match incoming gradient
		// Reshape gradOutput to [1, outFeatures] for matrix multiplication
		gradReshaped := gradOutput.Reshape(nil, tensor.NewShape(1, d.outFeatures))
		// Result will be [1, inFeatures], need to reshape to [inFeatures]
		// Use pre-allocated gradInput2D if available
		if tensor.IsNil(d.gradInput2D) || !d.gradInput2D.Shape().Equal(tensor.NewShape(1, d.inFeatures)) {
			d.gradInput2D = tensor.New(gradOutput.DataType(), tensor.NewShape(1, d.inFeatures))
		}
		gradReshaped.MatMulTransposed(d.gradInput2D, weightParam.Data, false, true)
		// Use Base.Grad() for final gradInput if available, otherwise create new
		gradInput := d.Base.Grad()
		if tensor.IsNil(gradInput) {
			gradInput = tensor.New(gradOutput.DataType(), tensor.NewShape(d.inFeatures))
		}
		// Reshape back to 1D using Reshape with dst
		d.gradInput2D.Reshape(gradInput, tensor.NewShape(d.inFeatures))
		if d.Base.CanLearn() {
			d.Base.SetParam(types.ParamWeights, weightParam)
		}
		d.Base.StoreGrad(gradInput)
		return gradInput, nil
	} else if len(inputShape) == 2 {
		// Batch case: [batch, inFeatures]
		batchSize := inputShape[0]

		// Compute gradient w.r.t. weight: sum over batch of (input^T @ gradOutput)
		// Use MatMulTransposed: gradWeight = input^T @ gradOutput (accumulated over batch)
		// Only compute gradients if CanLearn is true
		weightParam, ok := d.Base.Parameter(types.ParamWeights)
		if !ok || tensor.IsNil(weightParam.Data) {
			return nil, fmt.Errorf("Dense.Backward: weight parameter not initialized")
		}
		weightDtype := weightParam.Data.DataType()
		if d.Base.CanLearn() && weightParam.RequiresGrad {
			if tensor.IsNil(weightParam.Grad) {
				weightParam.Grad = tensor.New(weightDtype, tensor.NewShape(d.inFeatures, d.outFeatures))
			}
			// input^T @ gradOutput: transpose input, no transpose on gradOutput
			// Use tensors directly - they already have the correct shapes
			inputPtr.MatMulTransposed(weightParam.Grad, gradOutput, true, false)
			d.Base.SetParam(types.ParamWeights, weightParam)
		}

		// Compute gradient w.r.t. bias: sum over batch of gradOutput
		// Only compute gradients if CanLearn is true
		if d.hasBias {
			biasParam, ok := d.Base.Parameter(types.ParamBiases)
			if d.Base.CanLearn() && ok && !tensor.IsNil(biasParam.Data) && biasParam.RequiresGrad {
				if tensor.IsNil(biasParam.Grad) {
					biasParam.Grad = tensor.New(weightDtype, tensor.NewShape(d.outFeatures))
				}
				// Sum gradOutput over batch dimension using tensor operations
				summed := gradOutput.Sum(biasParam.Grad, []int{0}) // Sum over batch dimension (axis 0)
				// Copy summed values to bias gradient
				biasParam.Grad = summed
				d.Base.SetParam(types.ParamBiases, biasParam)
			}
		}

		// Compute gradient w.r.t. input: gradInput = gradOutput @ weight^T
		// Use gradOutput's data type to match incoming gradient
		// Use Base.Grad() if available, otherwise create new
		gradInput := d.Base.Grad()
		if tensor.IsNil(gradInput) || !gradInput.Shape().Equal(tensor.NewShape(batchSize, d.inFeatures)) {
			gradInput = tensor.New(gradOutput.DataType(), tensor.NewShape(batchSize, d.inFeatures))
		}
		// gradOutput @ weight^T: no transpose on gradOutput, transpose weight
		gradOutput.MatMulTransposed(gradInput, weightParam.Data, false, true)
		d.Base.StoreGrad(gradInput)
		return gradInput, nil
	}

	return nil, fmt.Errorf("Dense.Backward: unsupported input shape: %v", inputPtr.Shape())
}

// OutputShape returns the output shape for given input shape.
func (d *Dense) OutputShape(inputShape shape.Shape) (shape.Shape, error) {
	if d == nil {
		return nil, fmt.Errorf("Dense.OutputShape: nil layer")
	}

	if len(inputShape) == 1 {
		if inputShape[0] != d.inFeatures {
			return nil, fmt.Errorf("Dense.OutputShape: input shape %v incompatible with inFeatures %d", inputShape, d.inFeatures)
		}
		return tensor.NewShape(d.outFeatures), nil
	} else if len(inputShape) == 2 {
		if inputShape[1] != d.inFeatures {
			return nil, fmt.Errorf("Dense.OutputShape: input shape %v incompatible with inFeatures %d", inputShape, d.inFeatures)
		}
		return tensor.NewShape(inputShape[0], d.outFeatures), nil
	}
	return nil, fmt.Errorf("Dense.OutputShape: input must be 1D or 2D, got %dD", len(inputShape))
}

// Weight returns the weight parameter tensor.
func (d *Dense) Weight() tensorTypes.Tensor {
	if d == nil {
		// Return empty tensor instead of nil to match test expectations
		return tensor.Empty(tensor.DTFP32)
	}
	weightParam := d.Base.Weights()
	if tensor.IsNil(weightParam.Data) {
		return tensor.Empty(tensor.DTFP32)
	}
	return weightParam.Data
}

// Bias returns the bias parameter tensor.
func (d *Dense) Bias() tensorTypes.Tensor {
	if d == nil || !d.hasBias {
		// Return empty tensor instead of nil to match test expectations
		return tensor.Empty(tensor.DTFP32)
	}
	biasParam := d.Base.Biases()
	if tensor.IsNil(biasParam.Data) {
		return tensor.Empty(tensor.DTFP32)
	}
	return biasParam.Data
}

// SetWeight sets the weight parameter tensor.
func (d *Dense) SetWeight(weight tensorTypes.Tensor) error {
	if d == nil {
		return fmt.Errorf("Dense.SetWeight: nil layer")
	}
	if tensor.IsNil(weight) {
		return fmt.Errorf("Dense.SetWeight: empty weight tensor")
	}
	// Validate shape matches expected
	if weight.Shape().Rank() != 2 {
		return fmt.Errorf("Dense.SetWeight: weight must be 2D, got %dD", weight.Shape().Rank())
	}
	weightShape := weight.Shape()
	if weightShape[0] != d.inFeatures || weightShape[1] != d.outFeatures {
		return fmt.Errorf("Dense.SetWeight: weight shape %v doesn't match expected [%d, %d]",
			weightShape, d.inFeatures, d.outFeatures)
	}
	weightParam, ok := d.Base.Parameter(types.ParamWeights)
	if !ok || tensor.IsNil(weightParam.Data) {
		return fmt.Errorf("Dense.SetWeight: weight parameter not initialized")
	}
	// Preserve Grad when setting new weight, but update RequiresGrad based on CanLearn
	weightParam.Data = weight
	weightParam.RequiresGrad = d.Base.CanLearn()
	d.Base.SetParam(types.ParamWeights, weightParam)

	// Ensure bias data type matches weight data type
	if d.hasBias {
		biasParam, ok := d.Base.Parameter(types.ParamBiases)
		if ok && !tensor.IsNil(biasParam.Data) && biasParam.Data.Shape() != nil && biasParam.Data.DataType() != weight.DataType() {
			// Recreate bias with matching data type and Xavier initialization
			biasShape := biasParam.Data.Shape()
			biasParam.Data = tensor.XavierUniform(weight.DataType(), biasShape, 1, d.outFeatures, d.Base.rng)
			d.Base.SetParam(types.ParamBiases, biasParam)
		}
	}
	return nil
}

// SetBias sets the bias parameter tensor.
func (d *Dense) SetBias(bias tensorTypes.Tensor) error {
	if d == nil {
		return fmt.Errorf("Dense.SetBias: nil layer")
	}
	if !d.hasBias {
		return fmt.Errorf("Dense.SetBias: layer has no bias")
	}
	if tensor.IsNil(bias) {
		return fmt.Errorf("Dense.SetBias: empty bias tensor")
	}
	// Validate shape matches expected
	biasShape := bias.Shape()
	if biasShape.Rank() != 1 || biasShape[0] != d.outFeatures {
		return fmt.Errorf("Dense.SetBias: bias shape %v doesn't match expected [%d]",
			biasShape, d.outFeatures)
	}
	// Validate bias data type matches weight data type
	weightParam, ok := d.Base.Parameter(types.ParamWeights)
	if !ok || tensor.IsNil(weightParam.Data) {
		return fmt.Errorf("Dense.SetBias: weight parameter not initialized")
	}
	if bias.DataType() != weightParam.Data.DataType() {
		return fmt.Errorf("Dense.SetBias: bias data type %v doesn't match weight data type %v",
			bias.DataType(), weightParam.Data.DataType())
	}
	biasParam, ok := d.Base.Parameter(types.ParamBiases)
	if !ok || tensor.IsNil(biasParam.Data) {
		return fmt.Errorf("Dense.SetBias: bias parameter not initialized")
	}
	// Preserve Grad when setting new bias, but update RequiresGrad based on CanLearn
	biasParam.Data = bias
	biasParam.RequiresGrad = d.Base.CanLearn()
	d.Base.SetParam(types.ParamBiases, biasParam)
	return nil
}
