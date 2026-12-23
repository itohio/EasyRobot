package tfl

import (
	"os"
	"testing"
)

// The loader appends the layers to one slice. On the K210 (TinyGo doubles a
// slice's capacity) the last growth of YOLOX-nano's 1,204 layers asked for a
// block of twice the layers' size and, with the earlier one still live while
// it is copied, ended in "out of memory" in a fragmented heap. The slice is
// allocated once, with the operator count as its capacity (no operator makes
// more than one layer in these models).
func TestLayersAreAllocatedOnce(t *testing.T) {
	for _, name := range []string{"opsnet", "ssdtail", "u8net", "yoloxtail"} {
		b, err := os.ReadFile("testdata/" + name + ".tflite")
		if err != nil {
			t.Fatal(err)
		}
		m, err := Open(b)
		if err != nil {
			t.Fatal(err)
		}
		var layers int
		var capacity int
		if name == "ssdtail" {
			g, _, err := LoadDetection(b)
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			layers, capacity = len(g.Layers), cap(g.Layers)
		} else {
			g, err := Load(b)
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			layers, capacity = len(g.Layers), cap(g.Layers)
		}
		if layers > m.ops.n {
			t.Fatalf("%s: %d layers from %d operators: the test's premise does not hold", name, layers, m.ops.n)
		}
		if capacity != m.ops.n {
			t.Errorf("%s: the layers' capacity is %d, want the operator count %d (one allocation, no growth; %d layers)", name, capacity, m.ops.n, layers)
		}
	}
}
