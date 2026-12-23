package v4l2

import (
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// The reader is a device: it may import the standard library, golang.org/x/sys/unix and x/devices, and nothing of
// an application. In particular no media pipeline type (mjpeg) and no module of fpv-arena.
func TestPackageHoldsNoApplicationImports(t *testing.T) {
	files, err := filepath.Glob("*.go")
	if err != nil || len(files) == 0 {
		t.Fatalf("no Go files found: %v", err)
	}
	fset := token.NewFileSet()
	checked := 0
	for _, name := range files {
		if strings.HasSuffix(name, "_test.go") {
			continue
		}
		src, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		f, err := parser.ParseFile(fset, name, src, parser.ImportsOnly)
		if err != nil {
			t.Fatal(err)
		}
		checked++
		for _, imp := range f.Imports {
			path, _ := strconv.Unquote(imp.Path.Value)
			if strings.Contains(path, "mjpeg") || strings.Contains(path, "fpv-arena") {
				t.Errorf("%s imports %s", name, path)
			}
			if strings.Contains(path, ".") && path != "golang.org/x/sys/unix" && !strings.HasPrefix(path, "github.com/itohio/EasyRobot/x/devices") {
				t.Errorf("%s imports %s: only golang.org/x/sys/unix and x/devices are allowed outside the standard library", name, path)
			}
		}
	}
	if checked == 0 {
		t.Fatal("no non-test source files: nothing was checked")
	}
}
