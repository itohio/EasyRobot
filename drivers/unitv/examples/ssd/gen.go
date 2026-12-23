//go:build !unitv

package main

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/itohio/EasyRobot/x/devices/k210/kpu"
	"github.com/itohio/EasyRobot/x/devices/k210/kpu/compile"
	"github.com/itohio/EasyRobot/x/devices/k210/kpu/kgraph"
	"github.com/itohio/EasyRobot/x/math/nn/qnet"
	"github.com/itohio/EasyRobot/x/math/nn/qnet/tfl"
	"github.com/itohio/EasyRobot/x/vision/detect/ssd"
)

// anchorTolerance is the largest difference accepted between the model's
// stored anchors and the generator's: the export stores them as uint8 in
// steps of 0.00645, so up to half a step, plus float32 rounding.
const anchorTolerance = 0.0033

var errNotSSD = errors.New("ssd: not an SSD-MobileNetV1 detection graph (boxes and scores outputs, each a concatenation of reshaped head convolutions)")

// headMaps returns the feature maps (H, W) of g's box heads, in the order
// the boxes output concatenates them: output 0 is a Reshape of a Concat of
// Reshapes of the head convolutions.
func headMaps(g *qnet.Graph) ([][2]int, error) {
	if g.NumOutputs() != 2 {
		return nil, errNotSSD
	}
	prev := func(i int) int {
		if f := g.Layers[i].From; len(f) > 0 {
			return f[0]
		}
		return i - 1
	}
	i := g.Outputs[0]
	if g.Layers[i].Kind == qnet.Reshape {
		i = prev(i)
	}
	if i < 0 || g.Layers[i].Kind != qnet.Concat {
		return nil, errNotSSD
	}
	var maps [][2]int
	for _, r := range g.Layers[i].From {
		if r < 0 || g.Layers[r].Kind != qnet.Reshape {
			return nil, errNotSSD
		}
		c := prev(r)
		if c < 0 || g.Layers[c].Kind != qnet.Conv2D {
			return nil, errNotSSD
		}
		maps = append(maps, [2]int{g.Layers[c].Out.H, g.Layers[c].Out.W})
	}
	return maps, nil
}

// buildModel compiles the detection graph g (as tfl.LoadDetection returns
// it, with its post-process pp) for a size×size input on the KPU and
// returns the kgraph file the board runs: the graph on its trained sampling
// grid (compile.ResizeAligned), the KPU segments' kmodels, the CPU layers'
// tables, and the extras "anchors" (the trained anchors of the cells that
// remain, ssd.CropAnchors) and "ssd" (the box scales y, x, h, w and the NMS
// IoU threshold). The model's stored anchors must be the SSD-MobileNetV1
// generator's for its head maps.
func buildModel(g *qnet.Graph, pp tfl.PostProcess, size int) ([]byte, error) {
	trained, err := headMaps(g)
	if err != nil {
		return nil, err
	}
	cfg := ssd.MobileNetV1Anchors(trained)
	full, err := ssd.Anchors(cfg)
	if err != nil {
		return nil, err
	}
	if len(full) != len(pp.Anchors) {
		return nil, fmt.Errorf("ssd: the model stores %d anchors, the SSD-MobileNetV1 generator gives %d for its head maps %v", len(pp.Anchors)/4, len(full)/4, trained)
	}
	for i := range full {
		if d := math.Abs(float64(full[i] - pp.Anchors[i])); d > anchorTolerance {
			return nil, fmt.Errorf("ssd: the model's anchors are not the SSD-MobileNetV1 generator's (value %d: %v, generated %v)", i, pp.Anchors[i], full[i])
		}
	}
	r, err := compile.ResizeAligned(g, size, size)
	if err != nil {
		return nil, err
	}
	kept, err := headMaps(r)
	if err != nil {
		return nil, err
	}
	in := g.Layers[0].In
	anchors, err := ssd.CropAnchors(cfg, [2]int{in.H, in.W}, [2]int{size, size}, kept)
	if err != nil {
		return nil, err
	}
	// The heads run right after the feature map they read, so that the KPU
	// segments chain in KPU memory instead of uploading it again.
	r, _, err = compile.Schedule(r)
	if err != nil {
		return nil, err
	}
	be, err := compile.CompileWith(r, kpu.SharedEmulated(), compile.Options{Chain: true, Widen: true})
	if err != nil {
		return nil, err
	}
	return be.File(r,
		kgraph.Extra{Tag: "anchors", Data: kgraph.Float32s(anchors)},
		kgraph.Extra{Tag: "ssd", Data: kgraph.Float32s([]float32{pp.YScale, pp.XScale, pp.HScale, pp.WScale, pp.IoUThreshold})})
}

// inputSize is the side of the square input the board runs: 256 rows is the
// KPU's limit for a layer's input.
const inputSize = 256

// generate writes the board build's inputs into dir: model.kgraph from the
// TFLite detection model, input.i8 from a raw 256×256×3 uint8 RGB image
// (x − 128, the graph's int8 input), and data_unitv.c, which links both
// into the program's read-only data, the model at a 128-byte-aligned
// address.
func generate(modelPath, imagePath, dir string) error {
	b, err := os.ReadFile(modelPath)
	if err != nil {
		return err
	}
	g, pp, err := tfl.LoadDetection(b)
	if err != nil {
		return err
	}
	file, err := buildModel(&g, pp, inputSize)
	if err != nil {
		return err
	}
	img, err := os.ReadFile(imagePath)
	if err != nil {
		return err
	}
	if len(img) != inputSize*inputSize*3 {
		return fmt.Errorf("%s: %d bytes, want %d (%d×%d×3)", imagePath, len(img), inputSize*inputSize*3, inputSize, inputSize)
	}
	for i := range img {
		img[i] ^= 0x80
	}
	abs, err := filepath.Abs(dir)
	if err != nil {
		return err
	}
	if err := writeInputs(abs, file, img); err != nil {
		return err
	}
	fmt.Printf("ssd: %s %d B (from %d B), %s %d B, %s\n", filepath.Join(abs, modelFile), len(file), len(b), inputFile, len(img), dataFile)
	return nil
}

// The files -gen writes into the example's directory.
const (
	modelFile = "model.kgraph"
	inputFile = "input.i8"
	dataFile  = "data_unitv.c"
)

// regenerate is what a failed check tells the user to do.
const regenerate = "run -gen again (drivers/unitv/examples/ssd/README.md, step 3)"

// writeInputs writes model.kgraph, input.i8 and data_unitv.c into the
// absolute directory abs.
func writeInputs(abs string, model, input []byte) error {
	if strings.ContainsAny(abs, "\"\\\n") {
		return fmt.Errorf("%s: the path goes into a C string; it must not contain quotes or backslashes", abs)
	}
	modelPath, inputPath := filepath.Join(abs, modelFile), filepath.Join(abs, inputFile)
	if err := os.WriteFile(modelPath, model, 0o644); err != nil {
		return err
	}
	if err := os.WriteFile(inputPath, input, 0o644); err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(abs, dataFile), []byte(dataC(modelPath, inputPath, model, input)), 0o644)
}

// dataC returns data_unitv.c for the model and the input at the given
// absolute paths: it links both into the program's read-only data, the model
// at a 128-byte-aligned address. TinyGo does not see the files .incbin reads,
// and a change in a C comment does not reach its cache (the cached object is
// keyed by what the compiler emits), so the SHA-256 of both files are
// assembler comments inside the __asm__ block: new contents change the
// program's assembly, and the build is made again.
func dataC(modelPath, inputPath string, model, input []byte) string {
	return fmt.Sprintf(`// Code generated by the ssd example's -gen; DO NOT EDIT.

//go:build unitv

// The model file and the test input, linked once into read-only data. The
// KPU fetches weights from 128-byte-aligned addresses, so the model starts
// on one.
__asm__(
	"# sha256 of %s: %x\n"
	"# sha256 of %s: %x\n"
	".section .rodata.ssd_model,\"a\",@progbits\n"
	".balign 128\n"
	".globl ssd_model\n"
	"ssd_model:\n"
	".incbin \"%s\"\n"
	".globl ssd_model_end\n"
	"ssd_model_end:\n"
	".balign 16\n"
	".globl ssd_input\n"
	"ssd_input:\n"
	".incbin \"%s\"\n"
	".globl ssd_input_end\n"
	"ssd_input_end:\n"
);
`, modelFile, sha256.Sum256(model), inputFile, sha256.Sum256(input), modelPath, inputPath)
}

// checkGenerated reports whether the files in dir are the ones -gen wrote:
// data_unitv.c is the text dataC gives for the model and the input there.
func checkGenerated(dir string) error {
	abs, err := filepath.Abs(dir)
	if err != nil {
		return err
	}
	modelPath, inputPath := filepath.Join(abs, modelFile), filepath.Join(abs, inputFile)
	var files [3][]byte
	for i, path := range [...]string{modelPath, inputPath, filepath.Join(abs, dataFile)} {
		if files[i], err = os.ReadFile(path); err != nil {
			return fmt.Errorf("%w: %s", err, regenerate)
		}
	}
	if string(files[2]) != dataC(modelPath, inputPath, files[0], files[1]) {
		return fmt.Errorf("%s was written for other %s or %s, or for another directory: %s", dataFile, modelFile, inputFile, regenerate)
	}
	return nil
}
