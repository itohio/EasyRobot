// Package layercheck holds the import-layer rule of the repository as a test.
//
// Every package belongs to a group (x/<name> under x/, otherwise its first
// path element; internal/<name> under internal/) and every group to a layer. An import must point to the same
// layer or a lower one, and the group graph must have no cycle. The layers,
// bottom up, are the ones in ux/easyrobot/arch/V3/V3-DELAYER.md section 3.
package layercheck

import (
	"encoding/json"
	"fmt"
	"os/exec"
	"sort"
	"strings"
	"testing"
)

const module = "github.com/itohio/EasyRobot"

// layers maps a group to its layer; a lower number is lower in the stack.
var layers = map[string]int{
	"types": 0, "x/types": 0, "x/buffer": 0, "x/chain": 0, "x/iter": 0, "x/workers": 0, "x/crypto": 0,
	"x/math":       1,
	"x/devices":    2,
	"x/marshaller": 3, "x/vision": 3, "x/knowledge": 3,
	"drivers": 4,
	"cmd":     5, "docs": 5,
	// Each internal package is its own group, since they differ: layercheck is a test with no importers; graphopt holds only
	// interfaces and no imports, which x/math/graph and the packages built on it implement, so it sits at the bottom.
	"internal/layercheck": 5, "internal/graphopt": 0,
}

// excluded importers are not checked. drivers/lidar has not compiled since
// 20e28caf; the owner: leave it until the lidar work on rp2040.
var excluded = []string{"drivers/lidar"}

type pkg struct {
	ImportPath string
	Imports    []string
}

type edge struct{ From, To string }

func group(path string) string {
	rel := strings.TrimPrefix(path, module+"/")
	parts := strings.Split(rel, "/")
	if (parts[0] == "x" || parts[0] == "internal") && len(parts) > 1 {
		return parts[0] + "/" + parts[1]
	}
	return parts[0]
}

func skipped(path string) bool {
	rel := strings.TrimPrefix(path, module+"/")
	for _, e := range excluded {
		if rel == e || strings.HasPrefix(rel, e+"/") {
			return true
		}
	}
	return false
}

// check returns the import edges that point up a layer, the groups it could
// not place, and the strongly connected sets of two or more groups.
func check(pkgs []pkg) (red []edge, unknown []string, cycles [][]string) {
	inRepo := func(p string) bool { return p == module || strings.HasPrefix(p, module+"/") }
	seenUnknown := map[string]bool{}
	graph := map[string]map[string]bool{}
	for _, p := range pkgs {
		if !inRepo(p.ImportPath) || skipped(p.ImportPath) {
			continue
		}
		from := group(p.ImportPath)
		if _, ok := layers[from]; !ok && !seenUnknown[from] {
			seenUnknown[from] = true
			unknown = append(unknown, from)
		}
		for _, imp := range p.Imports {
			if !inRepo(imp) {
				continue
			}
			to := group(imp)
			if _, ok := layers[to]; !ok && !seenUnknown[to] {
				seenUnknown[to] = true
				unknown = append(unknown, to)
			}
			lf, okf := layers[from]
			lt, okt := layers[to]
			if okf && okt && lf < lt {
				red = append(red, edge{p.ImportPath, imp})
			}
			if from != to {
				if graph[from] == nil {
					graph[from] = map[string]bool{}
				}
				graph[from][to] = true
			}
		}
	}
	sort.Slice(red, func(i, j int) bool {
		if red[i].From != red[j].From {
			return red[i].From < red[j].From
		}
		return red[i].To < red[j].To
	})
	sort.Strings(unknown)
	return red, unknown, scc(graph)
}

// scc returns the strongly connected sets with two or more groups (Tarjan).
func scc(graph map[string]map[string]bool) [][]string {
	nodes := map[string]bool{}
	for a, m := range graph {
		nodes[a] = true
		for b := range m {
			nodes[b] = true
		}
	}
	names := make([]string, 0, len(nodes))
	for n := range nodes {
		names = append(names, n)
	}
	sort.Strings(names)

	index, low := map[string]int{}, map[string]int{}
	on := map[string]bool{}
	var stack []string
	var out [][]string
	next := 0
	var visit func(v string)
	visit = func(v string) {
		index[v], low[v] = next, next
		next++
		stack = append(stack, v)
		on[v] = true
		succ := make([]string, 0, len(graph[v]))
		for w := range graph[v] {
			succ = append(succ, w)
		}
		sort.Strings(succ)
		for _, w := range succ {
			if _, seen := index[w]; !seen {
				visit(w)
				low[v] = min(low[v], low[w])
			} else if on[w] {
				low[v] = min(low[v], index[w])
			}
		}
		if low[v] == index[v] {
			var comp []string
			for {
				w := stack[len(stack)-1]
				stack = stack[:len(stack)-1]
				on[w] = false
				comp = append(comp, w)
				if w == v {
					break
				}
			}
			if len(comp) > 1 {
				sort.Strings(comp)
				out = append(out, comp)
			}
		}
	}
	for _, n := range names {
		if _, seen := index[n]; !seen {
			visit(n)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i][0] < out[j][0] })
	return out
}

func listPackages(t *testing.T) []pkg {
	t.Helper()
	root, err := exec.Command("go", "list", "-m", "-f", "{{.Dir}}").Output()
	if err != nil {
		t.Fatalf("go list -m: %v", err)
	}
	cmd := exec.Command("go", "list", "-e", "-json=ImportPath,Imports", "./...")
	cmd.Dir = strings.TrimSpace(string(root))
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("go list ./...: %v", err)
	}
	var pkgs []pkg
	dec := json.NewDecoder(strings.NewReader(string(out)))
	for dec.More() {
		var p pkg
		if err := dec.Decode(&p); err != nil {
			t.Fatalf("decode go list output: %v", err)
		}
		pkgs = append(pkgs, p)
	}
	return pkgs
}

func TestLayers(t *testing.T) {
	red, unknown, cycles := check(listPackages(t))
	for _, g := range unknown {
		t.Errorf("group %q has no layer: add it to layers", g)
	}
	for _, e := range red {
		t.Errorf("upward import: %s (layer %d) imports %s (layer %d)",
			e.From, layers[group(e.From)], e.To, layers[group(e.To)])
	}
	for _, c := range cycles {
		t.Errorf("group cycle: %s", strings.Join(c, " <-> "))
	}
	if t.Failed() {
		t.Log(fmt.Sprintf("%d upward imports, %d group cycles", len(red), len(cycles)))
	}
}

// TestCheckFindsAnUpwardImportAndACycle keeps the checker honest: a layer rule
// that finds nothing must not be a checker that cannot find.
func TestCheckFindsAnUpwardImportAndACycle(t *testing.T) {
	p := func(path string, imports ...string) pkg {
		for i := range imports {
			imports[i] = module + "/" + imports[i]
		}
		return pkg{ImportPath: module + "/" + path, Imports: imports}
	}
	red, unknown, cycles := check([]pkg{
		p("x/iter", "x/math/shape"),
		p("x/math/shape"),
		p("x/math/tensor", "x/iter"),
		p("drivers/lidar", "cmd/display/destination"),
		p("drivers/uart", "cmd/display/destination"),
		p("cmd/display/destination"),
		p("tools/gen"),
	})
	if len(red) != 2 || red[0] != (edge{module + "/drivers/uart", module + "/cmd/display/destination"}) ||
		red[1] != (edge{module + "/x/iter", module + "/x/math/shape"}) {
		t.Errorf("red = %v, want the x/iter->x/math/shape and drivers/uart->cmd edges (drivers/lidar is excluded)", red)
	}
	if len(cycles) != 1 || strings.Join(cycles[0], ",") != "x/iter,x/math" {
		t.Errorf("cycles = %v, want [[x/iter x/math]]", cycles)
	}
	if len(unknown) != 1 || unknown[0] != "tools" {
		t.Errorf("unknown = %v, want [tools]", unknown)
	}
}

// TestInternalOptInPackageIsBelowX: x/math may import internal/graphopt (the opt-in interfaces of x/math/graph), and an
// internal package that is not placed is reported.
func TestInternalOptInPackageIsBelowX(t *testing.T) {
	p := func(path string, imports ...string) pkg {
		for i := range imports {
			imports[i] = module + "/" + imports[i]
		}
		return pkg{ImportPath: module + "/" + path, Imports: imports}
	}
	red, unknown, cycles := check([]pkg{p("x/math/graph", "internal/graphopt"), p("internal/graphopt"), p("internal/other")})
	if len(red) != 0 || len(cycles) != 0 || len(unknown) != 1 || unknown[0] != "internal/other" {
		t.Errorf("red = %v, unknown = %v, cycles = %v; want only internal/other unplaced", red, unknown, cycles)
	}
}
