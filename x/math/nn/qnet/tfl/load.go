package tfl

import (
	"github.com/itohio/EasyRobot/x/math/nn/qnet"
	"github.com/itohio/EasyRobot/x/math/primitive/qi8"
)

// Load converts the first subgraph of an int8 or uint8 TFLite model into a
// qnet graph that reproduces TFLite's reference kernels: Conv2D, depthwise
// and Add use qi8.RoundTFLite; FullyConnected uses qi8.RoundExact, because
// TFLite's FULLY_CONNECTED kernel rounds once, half away from zero
// (established against the LiteRT interpreter, see qi8/testdata/README.md);
// multipliers are computed from the float32 scales the way TFLite does, and
// fused activation ranges use TFLite's float32 rounding.
//
// uint8 models (TF's "quant" exports: uint8 per-tensor activations and
// asymmetric per-tensor uint8 weights) load as int8 by subtracting 128 from
// every value and zero point, which is exact: the weights' zero point
// becomes Layer.WZP, the uint8 average pool's rounding Layer.TiesUp, and
// multipliers use TFLite's uint8 form (sIn·sW in float32). The caller feeds
// the graph input as x − 128 and reads uint8 outputs as y + 128. uint8 is
// accepted on CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, AVERAGE_POOL_2D,
// MAX_POOL_2D, RESHAPE, SOFTMAX, CONCATENATION and LOGISTIC (each checked
// against the interpreter); an operator mixing int8 and uint8 tensors,
// uint8 on any other operator and per-channel uint8 weights are refused
// with the tensor named.
//
// int8 weights alias b (no copy), so b must stay alive and unchanged while
// the graph is used; it can live in flash. uint8 weights are converted into
// a copy. Bias aliases b when 4-byte aligned on a little-endian machine
// (copied otherwise); requantisation multipliers and the transposed weights
// of a channel-multiplier depthwise layer are allocated.
//
// Supported operators: CONV_2D, DEPTHWISE_CONV_2D (multiplier 1, or an
// input with one channel and any multiplier, which becomes a Conv2D),
// FULLY_CONNECTED, AVERAGE_POOL_2D and MAX_POOL_2D (no fused activation),
// RESHAPE, SOFTMAX, ADD (same shapes), MUL (same shapes, or the smaller
// operand per channel, per pixel (H×W×1) or scalar), LOGISTIC, MEAN (over H and W of a rank-4
// tensor), CONCATENATION (any non-batch axis, inputs quantised as the
// output; uint8 inputs quantised otherwise are rescaled as TFLite does, see
// qnet.Layer.Rescale), PAD and PADV2 (constant paddings, no batch padding),
// RESIZE_NEAREST_NEIGHBOR and RESIZE_BILINEAR (rank 4), LEAKY_RELU,
// TRANSPOSE (rank 2–4, constant permutation keeping the batch axis first),
// QUANTIZE (int8 → int8 becomes a Requantize layer) and DEQUANTIZE. A constant int8 operand of ADD, MUL or
// CONCATENATION becomes a Const layer (not for the first operator). A float
// or uint8 graph input quantised by the first operator (QUANTIZE), and
// DEQUANTIZEs producing graph outputs, and int8 → uint8 QUANTIZEs producing
// graph outputs with the same scale and the zero point + 128, are cut: the
// graph then takes the int8 input quantised as Layers[0].InQ and returns
// int8 outputs quantised as their layers' OutQ; the caller converts (for a
// cut uint8 output: add 128). Tensors must be int8 or uint8
// as above (bias int32) with per-tensor activation quantisation, symmetric
// int8 weights (per-channel or per-tensor) and batch 1; one input and one or more
// outputs (Graph.Outputs in the model's order, nil when the only output is
// the last layer), the last operator's among them. Anything else returns an
// *OpError naming the operator (it wraps ErrUnsupported), or ErrFormat for a
// malformed file.
func Load(b []byte) (qnet.Graph, error) {
	m, err := Open(b)
	if err != nil {
		return qnet.Graph{}, err
	}
	c := newConverter(m, false)
	return c.run()
}

// newConverter returns the converter of m; detect is LoadDetection's. Its
// layers are allocated once, with the operator count as the capacity: an
// operator makes at most one layer in the models tried (YOLOX-nano: 1,207
// operators, 1,204 layers), and a slice that grows by doubling ends in a block
// of twice the size while the half-size one is live, which a fragmented MCU
// heap cannot always find. Should an operator ever make two, append grows the
// slice as usual.
func newConverter(m *Model, detect bool) converter {
	return converter{m: m, layers: make([]qnet.Layer, 0, m.ops.n), prod: make(map[int]int), detect: detect}
}

type converter struct {
	m      *Model
	layers []qnet.Layer
	prod   map[int]int // tensor index → producing layer (−1: graph input)
	op     int
	opName string
	// detect (LoadDetection) cuts the graph at TFLite_Detection_PostProcess:
	// cutOuts are then its input tensors (the graph outputs), pp the rest.
	detect  bool
	cutOuts []int
	pp      PostProcess
}

func (c *converter) fail(reason string) error {
	return &OpError{Index: c.op, Op: c.opName, Reason: reason}
}

func (c *converter) run() (qnet.Graph, error) {
	m := c.m
	if m.inputs.n != 1 || m.outputs.n < 1 {
		return qnet.Graph{}, c.failSubgraph("need exactly one input and at least one output")
	}
	c.prod[int(m.f.vecI32(m.inputs, 0))] = -1
	if err := c.convertOperators(); err != nil {
		return qnet.Graph{}, err
	}
	outs, err := c.outputLayers()
	if err != nil {
		return qnet.Graph{}, err
	}
	g := qnet.Graph{Layers: c.layers}
	if len(outs) > 1 || outs[0] != len(c.layers)-1 {
		g.Outputs = outs
	}
	if layer, err := g.Check(); err != nil {
		c.op, c.opName = layer, "SUBGRAPH"
		if layer >= 0 {
			c.opName = g.Layers[layer].Kind.String()
		}
		return qnet.Graph{}, c.fail("converted layer is invalid: " + err.Error())
	}
	return g, m.f.err
}

// failSubgraph is fail for a problem of the subgraph rather than of an operator.
func (c *converter) failSubgraph(reason string) error {
	c.op, c.opName = -1, "SUBGRAPH"
	return c.fail(reason)
}

// convertOperators converts the operators in order. In detection mode the
// post-process operator must come last; it is cut, not converted.
func (c *converter) convertOperators() error {
	m := c.m
	for i := range m.ops.n {
		o, err := m.operator(i)
		if err != nil {
			return err
		}
		c.op, c.opName = i, o.name()
		if c.detect && string(o.custom) == postProcessOp {
			if i != m.ops.n-1 {
				return c.fail("must be the last operator")
			}
			return c.postProcess(&o)
		}
		if err := c.convert(&o); err != nil {
			return err
		}
	}
	return nil
}

// outputLayers returns the index of the layer producing each graph output: the
// cut tensors in detection mode, the subgraph outputs otherwise. Every output
// must come from an operator and the last layer must be one of them.
func (c *converter) outputLayers() ([]int, error) {
	m := c.m
	outT := c.cutOuts
	if c.detect && outT == nil {
		return nil, c.failSubgraph("no " + postProcessOp + " operator")
	}
	if !c.detect {
		outT = make([]int, m.outputs.n)
		for k := range outT {
			outT[k] = int(m.f.vecI32(m.outputs, k))
		}
	}
	outs := make([]int, len(outT))
	lastIsOut := false
	for k := range outs {
		p, ok := c.prod[outT[k]]
		if !ok || p < 0 {
			return nil, c.failSubgraph("every graph output must be produced by an operator")
		}
		outs[k] = p
		lastIsOut = lastIsOut || p == len(c.layers)-1
	}
	if !lastIsOut {
		return nil, c.failSubgraph("the last operator's output must be a graph output")
	}
	return outs, nil
}

// isOutput reports whether tensor idx is a graph output.
func (c *converter) isOutput(idx int) bool {
	for k := range c.m.outputs.n {
		if int(c.m.f.vecI32(c.m.outputs, k)) == idx {
			return true
		}
	}
	return false
}

// act is an activation tensor input of an operator.
type act struct {
	shape qi8.Shape
	q     qnet.Quant
	from  int // producing layer (−1: graph input)
}

// emit appends l (reading the producers in from) and records its output.
func (c *converter) emit(l qnet.Layer, outIdx int, from ...int) error {
	n := len(c.layers)
	if len(from) == 1 && from[0] == n-1 && n > 0 {
		l.From = nil // sequential default
	} else if n == 0 && len(from) == 1 && from[0] == -1 {
		l.From = nil
	} else {
		l.From = append([]int(nil), from...)
	}
	if out, err := l.OutShape(); err != nil || out != l.Out {
		return c.fail("output shape does not match the operator's geometry")
	}
	c.layers = append(c.layers, l)
	c.prod[outIdx] = n
	return nil
}

func (c *converter) convert(o *operator) error {
	if len(o.custom) > 0 {
		return c.fail("custom operators are not supported")
	}
	if err := c.dtype(o); err != nil {
		return err
	}
	switch o.code {
	case opConv2D:
		return c.conv(o, false)
	case opDepthwiseConv2D:
		return c.conv(o, true)
	case opFullyConnected:
		return c.fc(o)
	case opAveragePool2D, opMaxPool2D:
		return c.pool(o)
	case opReshape:
		return c.reshape(o)
	case opSoftmax:
		return c.softmax(o)
	case opAdd:
		return c.add(o)
	case opLogistic:
		return c.logistic(o)
	case opMul:
		return c.mul(o)
	case opMean:
		return c.mean(o)
	case opQuantize:
		return c.quantize(o)
	case opDequantize:
		return c.dequantize(o)
	case opConcatenation:
		return c.concat(o)
	case opPad, opPadV2:
		return c.pad(o)
	case opResizeNearest, opResizeBilinear:
		return c.resize(o)
	case opLeakyRelu:
		return c.leakyRelu(o)
	case opTranspose:
		return c.transpose(o)
	}
	return c.fail("operator not supported")
}
