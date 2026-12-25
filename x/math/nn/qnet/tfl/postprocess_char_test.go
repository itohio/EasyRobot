package tfl

import (
	"encoding/binary"
	"errors"
	"math"
	"slices"
	"testing"
)

// flexKV is one entry of a FlexBuffers map: an int, a float or a bool.
type flexKV struct {
	key  string
	kind int // flexInt, flexFloat or flexBool
	val  float64
}

// flexMapBytes encodes kvs as a FlexBuffers map with every offset, length and value 8 bytes wide.
func flexMapBytes(kvs []flexKV) []byte {
	var b []byte
	u64 := func(v uint64) { b = binary.LittleEndian.AppendUint64(b, v) }
	keyPos := make([]int, len(kvs))
	for i, kv := range kvs {
		keyPos[i] = len(b)
		b = append(b, kv.key...)
		b = append(b, 0)
	}
	u64(uint64(len(kvs))) // keys vector length
	keys := len(b)
	for i := range kvs {
		u64(uint64(len(b) - keyPos[i]))
	}
	keysOff := len(b)
	u64(uint64(keysOff - keys)) // map: offset back to the keys
	u64(8)                      // keys byte width
	u64(uint64(len(kvs)))
	p := len(b)
	for _, kv := range kvs {
		switch kv.kind {
		case flexFloat:
			u64(math.Float64bits(kv.val))
		default:
			u64(uint64(int64(kv.val)))
		}
	}
	for _, kv := range kvs {
		b = append(b, byte(kv.kind<<2|3))
	}
	root := len(b)
	u64(uint64(root - p))
	b = append(b, byte(flexMap<<2|3), 8)
	return b
}

// ssdOptions are the options of a valid post-process operator.
func ssdOptions(drop ...string) []flexKV {
	all := []flexKV{
		{"max_detections", flexInt, 7}, {"max_classes_per_detection", flexInt, 2}, {"num_classes", flexInt, 3},
		{"nms_score_threshold", flexFloat, 0.25}, {"nms_iou_threshold", flexFloat, 0.5},
		{"y_scale", flexFloat, 10}, {"x_scale", flexFloat, 11}, {"h_scale", flexFloat, 5}, {"w_scale", flexFloat, 6},
	}
	var out []flexKV
	for _, kv := range all {
		if !slices.Contains(drop, kv.key) {
			out = append(out, kv)
		}
	}
	return out
}

type detectSpec struct {
	opts     []flexKV
	rawOpts  []byte // used instead of opts when not nil
	anchors  []byte
	aShape   []int32
	aType    uint8
	aScale   []float32
	aZP      []int64
	boxes    int32 // number of boxes n; the encodings and scores hold 4n values, so num_classes must be 3
	inputs   int   // operator inputs, 3 when 0
	trailing bool  // a Reshape after the post-process operator
}

func floatBytes(v ...float32) []byte {
	var b []byte
	for _, f := range v {
		b = binary.LittleEndian.AppendUint32(b, math.Float32bits(f))
	}
	return b
}

func buildDetect(s detectSpec) []byte {
	b := newMB()
	n := s.boxes
	if n == 0 {
		n = 2
	}
	in := b.act([]int32{1, 4 * n}, 0.1, -3)
	shape := int32(b.tensor("s", []int32{3}, typeInt32, b.buffer(le32(1, n, 4)), nil, nil, 0))
	bx := b.act([]int32{1, n, 4}, 0.1, -3)
	sc := b.act([]int32{1, n, 4}, 0.1, -3)
	b.op(opReshape, []int32{in, shape}, []int32{bx}, optReshape, optsReshape([]int32{1, n, 4}))
	b.op(opReshape, []int32{in, shape}, []int32{sc}, optReshape, optsReshape([]int32{1, n, 4}))
	aShape, aType := s.aShape, s.aType
	if aShape == nil {
		aShape = []int32{n, 4}
	}
	anchors := s.anchors
	if anchors == nil {
		anchors = floatBytes(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
	}
	at := int32(b.tensor("anchors", aShape, aType, b.buffer(anchors), s.aScale, s.aZP, 0))
	out := int32(b.tensor("o", []int32{1}, typeFloat32, b.buffer(nil), nil, nil, 0))
	ins := []int32{bx, sc, at}
	if s.inputs != 0 {
		ins = ins[:s.inputs]
	}
	oi := b.op(32, ins, []int32{out}, 0, nil)
	raw := s.rawOpts
	if raw == nil {
		opts := s.opts
		if opts == nil {
			opts = ssdOptions()
		}
		raw = flexMapBytes(opts)
	}
	b.opcodeTable(32).str(opcodeCustom, postProcessOp)
	b.opTable(oi).vecU8(operatorCustomOpts, raw, 1)
	if s.trailing {
		b.op(opReshape, []int32{out, shape}, []int32{sc}, optReshape, optsReshape([]int32{1, n, 4}))
	}
	b.io([]int32{in}, []int32{out})
	return b.bytes()
}

func TestPostProcessCharacterisation(t *testing.T) {
	// float32 anchors, default detections per class, fast NMS
	g, pp, err := LoadDetection(buildDetect(detectSpec{}))
	if err != nil {
		t.Fatal(err)
	}
	want := PostProcess{
		Anchors:       []float32{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8},
		MaxDetections: 7, MaxClassesPerDetection: 2, DetectionsPerClass: 100, NumClasses: 3,
		ScoreThreshold: 0.25, IoUThreshold: 0.5, YScale: 10, XScale: 11, HScale: 5, WScale: 6,
	}
	if !postProcessEqual(pp, want) {
		t.Errorf("post-process %+v, want %+v", pp, want)
	}
	// the graph stops before the operator: its two activation inputs are the outputs
	if len(g.Layers) != 2 || !slices.Equal(g.Outputs, []int{0, 1}) {
		t.Errorf("%d layers, outputs %v, want 2 layers and outputs [0 1]", len(g.Layers), g.Outputs)
	}

	// detections_per_class and use_regular_nms are read when present
	opts := append(ssdOptions(), flexKV{"detections_per_class", flexInt, 9}, flexKV{"use_regular_nms", flexBool, 1})
	_, pp, err = LoadDetection(buildDetect(detectSpec{opts: opts}))
	if err != nil || pp.DetectionsPerClass != 9 || !pp.RegularNMS {
		t.Errorf("optional options: %v, per class %d regular %v, want 9 and true", err, pp.DetectionsPerClass, pp.RegularNMS)
	}

	// uint8 anchors are dequantised as (q - zp) * scale in float32
	_, pp, err = LoadDetection(buildDetect(detectSpec{
		anchors: []byte{10, 20, 30, 255, 0, 5, 128, 129}, aType: typeUInt8, aScale: []float32{0.5}, aZP: []int64{10},
	}))
	if err != nil {
		t.Fatal(err)
	}
	if want := []float32{0, 5, 10, 122.5, -5, -2.5, 59, 59.5}; !slices.Equal(pp.Anchors, want) {
		t.Errorf("uint8 anchors %v, want %v", pp.Anchors, want)
	}
}

func postProcessEqual(a, b PostProcess) bool {
	return slices.Equal(a.Anchors, b.Anchors) && a.MaxDetections == b.MaxDetections &&
		a.MaxClassesPerDetection == b.MaxClassesPerDetection && a.DetectionsPerClass == b.DetectionsPerClass &&
		a.NumClasses == b.NumClasses && a.ScoreThreshold == b.ScoreThreshold && a.IoUThreshold == b.IoUThreshold &&
		a.YScale == b.YScale && a.XScale == b.XScale && a.HScale == b.HScale && a.WScale == b.WScale && a.RegularNMS == b.RegularNMS
}

func TestPostProcessRefusals(t *testing.T) {
	for _, c := range []struct {
		name   string
		spec   detectSpec
		format bool   // ErrFormat rather than an OpError
		reason string // of the OpError
	}{
		{"two inputs", detectSpec{inputs: 2}, false, "need box encodings, class scores and anchors"},
		{"options not a map", detectSpec{rawOpts: []byte{1, 2, 3, 4}}, false, "custom options are not a FlexBuffers map"},
		{"no options", detectSpec{rawOpts: []byte{}}, false, "custom options are not a FlexBuffers map"},
		{"missing y_scale", detectSpec{opts: ssdOptions("y_scale")}, false, "missing option y_scale"},
		{"first of two missing", detectSpec{opts: ssdOptions("w_scale", "max_detections")}, false, "missing option max_detections"},
		{"zero detections", detectSpec{opts: replaceOpt(ssdOptions(), "max_detections", 0)}, false, "max_detections, max_classes_per_detection and num_classes must be positive"},
		{"zero classes per detection", detectSpec{opts: replaceOpt(ssdOptions(), "max_classes_per_detection", 0)}, false, "max_detections, max_classes_per_detection and num_classes must be positive"},
		{"zero num_classes", detectSpec{opts: replaceOpt(ssdOptions(), "num_classes", 0)}, false, "max_detections, max_classes_per_detection and num_classes must be positive"},
		{"anchors not [n,4]", detectSpec{aShape: []int32{2, 3}, anchors: floatBytes(1, 2, 3, 4, 5, 6)}, false, "anchors must be a constant [boxes, 4] tensor"},
		{"scores do not match", detectSpec{opts: replaceOpt(ssdOptions(), "num_classes", 2)}, false, "box encodings [boxes, 4] and class scores [boxes, 1 + num_classes] do not match the anchors"},
		{"boxes do not match", detectSpec{boxes: 3, aShape: []int32{2, 4}}, false, "box encodings [boxes, 4] and class scores [boxes, 1 + num_classes] do not match the anchors"},
		{"float32 anchors short", detectSpec{anchors: floatBytes(1, 2, 3, 4, 5, 6, 7)}, true, ""},
		{"uint8 anchors without quantisation", detectSpec{aType: typeUInt8, anchors: make([]byte, 8)}, false, "uint8 anchors need the data and one scale and zero point"},
		{"uint8 anchors short", detectSpec{aType: typeUInt8, anchors: make([]byte, 7), aScale: []float32{1}, aZP: []int64{0}}, false, "uint8 anchors need the data and one scale and zero point"},
		{"int32 anchors", detectSpec{aType: typeInt32, anchors: make([]byte, 32)}, false, `tensor "anchors": anchors must be float32 or uint8`},
		{"not the last operator", detectSpec{trailing: true}, false, "must be the last operator"},
	} {
		_, _, err := LoadDetection(buildDetect(c.spec))
		if c.format {
			if !errors.Is(err, ErrFormat) {
				t.Errorf("%s: %v, want ErrFormat", c.name, err)
			}
			continue
		}
		var oe *OpError
		if !errors.As(err, &oe) || oe.Reason != c.reason {
			t.Errorf("%s: %v, want an OpError with reason %q", c.name, err, c.reason)
		}
	}
}

func replaceOpt(kvs []flexKV, key string, v float64) []flexKV {
	out := slices.Clone(kvs)
	for i := range out {
		if out[i].key == key {
			out[i].val = v
		}
	}
	return out
}
