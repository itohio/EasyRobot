package gdma

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// gate runs scripts/check-dma-owner.sh on a tree of the given files (path -> source) and returns its exit code and output. The tree always has the
// three owners' directories, each with one file; CHECK_DMA_MIN_FILES lowers the script's "too few files to mean anything" guard for it.
func gate(t *testing.T, files map[string]string) (int, string) {
	t.Helper()
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("python3 not found")
	}
	root := t.TempDir()
	all := map[string]string{
		"x/devices/dma/a.go":          "package dma\n",
		"x/devices/pio/a.go":          "package pio\n",
		"x/devices/esp32s3/gdma/a.go": "package gdma\n",
		"drivers/x/ok.go":             "package x\n",
	}
	for p, s := range files {
		all[p] = s
	}
	for p, s := range all {
		full := filepath.Join(root, filepath.FromSlash(p))
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(s), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	script, err := filepath.Abs("../../../../scripts/check-dma-owner.sh")
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("bash", script, root)
	cmd.Env = append(os.Environ(), "CHECK_DMA_MIN_FILES=1")
	out, err := cmd.CombinedOutput()
	if ee, ok := err.(*exec.ExitError); ok {
		return ee.ExitCode(), string(out)
	}
	if err != nil {
		t.Fatal(err)
	}
	return 0, string(out)
}

// The S3 controller has one owner too: a file outside x/devices/esp32s3/gdma that names its registers, its clock gate or its base address fails.
func TestGateFailsOnAGDMARegisterOutsideGdma(t *testing.T) {
	for name, src := range map[string]string{
		"register":    "package x\nvar _ = esp.DMA.IN_CONF0_CH1\n",
		"field":       "package x\nconst _ = esp.DMA_IN_LINK_CH_INLINK_START\n",
		"clock gate":  "package x\nfunc f() { esp.SYSTEM.SetPERIP_CLK_EN1_DMA_CLK_EN(1) }\n",
		"reset":       "package x\nconst _ = esp.SYSTEM_PERIP_RST_EN1_DMA_RST\n",
		"base":        "package x\nconst base = 0x6003f000\n",
		"underscored": "package x\nconst base = 0x6003_F000\n",
	} {
		code, out := gate(t, map[string]string{"drivers/x/bad.go": src})
		if code != 1 || !strings.Contains(out, "drivers/x/bad.go") || !strings.Contains(out, "x/devices/esp32s3/gdma") {
			t.Errorf("%s: exit %d, output %q: want exit 1 naming the file and the owner", name, code, out)
		}
	}
}

func TestGatePassesWithoutOne(t *testing.T) {
	code, out := gate(t, map[string]string{
		"drivers/x/ok2.go":            "package x\n// esp.DMA in a comment is not a use\n/* nor esp.DMA_IN_LINK_CH_INLINK_START in a block comment */\n",
		"x/devices/esp32s3/gdma/b.go": "package gdma\nvar _ = esp.DMA.IN_CONF0_CH1\n", // the owner itself may
	})
	if code != 0 {
		t.Fatalf("exit %d, output %q, want 0", code, out)
	}
}
