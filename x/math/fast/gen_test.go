//go:build fastgen

package fast

import (
	"bytes"
	"os"
	"testing"
)

// TestWriteTables is what go generate runs: it rewrites tables_gen.go.
func TestWriteTables(t *testing.T) {
	if err := os.WriteFile("tables_gen.go", tablesSource(), 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestTablesCurrent fails when tables_gen.go is not what the generator writes now.
func TestTablesCurrent(t *testing.T) {
	got, err := os.ReadFile("tables_gen.go")
	if err != nil {
		t.Fatal(err)
	}
	if want := tablesSource(); !bytes.Equal(got, want) {
		t.Errorf("tables_gen.go is out of date: run go generate ./x/math/fast")
	}
}
