package i2s

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"strings"
	"testing"
)

// The port reads the system clock and writes none of it. This parses every non-test source file of the package, whatever its build tags (the
// code that touches the chip is TinyGo-only and does not compile on the host), and fails on a reference to a clock or PLL register of the
// chip (rp.CLOCKS*, rp.PLL_*, rp.XOSC*, rp.ROSC*, rp.RESETS_RESET_PLL*) or to sysclock.Set.
//
// What it proves: no source file of x/devices/i2s names those registers or calls the setter. What it does not prove: that nothing here moves
// the clock by another route (a pointer into the register block, a call into a package that does); the registers' only writers are in
// package sysclock, and the divider arithmetic (Config.Resolve) is pure and tested on its own.
func TestThePortWritesNoSystemClockState(t *testing.T) {
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatal(err)
	}
	checked := 0
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(token.NewFileSet(), name, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		checked++
		ast.Inspect(f, func(n ast.Node) bool {
			sel, ok := n.(*ast.SelectorExpr)
			if !ok {
				return true
			}
			pkg, ok := sel.X.(*ast.Ident)
			if !ok {
				return true
			}
			switch pkg.Name {
			case "rp":
				for _, p := range []string{"CLOCKS", "PLL_", "XOSC", "ROSC", "RESETS_RESET_PLL"} {
					if strings.HasPrefix(sel.Sel.Name, p) {
						t.Errorf("%s: rp.%s is a system clock register", name, sel.Sel.Name)
					}
				}
			case "sysclock":
				if sel.Sel.Name == "Set" {
					t.Errorf("%s: sysclock.Set: the program sets the system clock, the port does not", name)
				}
			}
			return true
		})
	}
	if checked < 8 { // the package has more than this many source files: a wrong directory would make the check vacuous
		t.Fatalf("parsed %d source files", checked)
	}
}
