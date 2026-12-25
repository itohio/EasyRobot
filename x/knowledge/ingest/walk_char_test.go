package ingest

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func walkTree(t *testing.T, root string, src Source, opts ...Option) *walker {
	t.Helper()
	src.Root = root
	ing := New(newStore(t), src, append(testOptions(), opts...)...)
	w := &walker{ing: ing, root: root}
	if err := w.walk(context.Background()); err != nil {
		t.Fatal(err)
	}
	return w
}

func entryLines(w *walker) []string {
	var out []string
	for _, e := range w.entries {
		out = append(out, fmt.Sprintf("%s id=%s scope=%q kind=%s size=%d abs=%v", e.rel, e.id, e.scope, e.kind, e.size, strings.HasSuffix(e.abs, filepath.FromSlash(e.rel))))
	}
	return out
}

func buildWalkTree(t *testing.T) string {
	t.Helper()
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	for rel, content := range map[string]string{
		".gitignore":         "ignored.md\nbuild/\n",
		"a.md":               "# A\n",
		"ignored.md":         "# I\n",
		"top.go":             "package top\n",
		"readme.txt":         "no chunker",
		"big.md":             "# Big\n" + strings.Repeat("x", 200),
		"exact.md":           "# E\n" + strings.Repeat("x", 96), // 100 bytes, the cap
		"over.md":            "# O\n" + strings.Repeat("x", 97), // 101 bytes
		"x.gen.md":           "# generated\n",
		"sub/.gitignore":     "local.md\n",
		"sub/b.md":           "# B\n",
		"sub/local.md":       "# L\n",
		"sub/deeper/c.md":    "# C\n",
		"sub/id_rsa.md":      "# not a key but named like one\n",
		"build/x.md":         "# built\n",
		"node_modules/y.md":  "# y\n",
		"vendor/v.md":        "# v\n",
		".hidden/z.md":       "# z\n",
		".env":               "A=1\n",
		"keys/server.pem":    "pem\n",
		"keys/ok.md":         "# ok\n",
		"other/outside.md":   "# outside\n",
		"other/ok/inside.md": "# inside\n",
	} {
		writeFile(t, root, rel, content)
	}
	outside := filepath.Join(t.TempDir(), "elsewhere.md")
	if err := os.WriteFile(outside, []byte("# E\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	for link, target := range map[string]string{
		"link.md":        "a.md",       // a file link inside the root
		"keys/secret.md": "server.pem", // a link whose target is a secret
		"sub/outside.md": outside,      // a target outside the root
		"dangling.md":    "nothing.md", // a target that does not exist
		"dirlink.md":     "sub",        // a link to a directory
	} {
		if err := os.Symlink(target, filepath.Join(root, link)); err != nil {
			t.Skipf("symlinks: %v", err)
		}
	}
	return root
}

// The accepted files, in walk order, and what was counted on the way: ignored (.gitignore at the root and in a
// directory), excluded, dot, vendor and node_modules entries are dropped silently; secrets are counted; a file over the
// size cap (101 bytes against 100; one of 100 is kept) is counted as skipped; links are followed only to files under the root.
func TestWalkerDirCharacterisation(t *testing.T) {
	root := buildWalkTree(t)
	w := walkTree(t, root, Source{Exclude: []string{"*.gen.md", "other/ok"}}, WithMaxSize(100))
	want := []string{
		`a.md id=a.md scope="" kind=md size=4 abs=true`,
		`exact.md id=exact.md scope="" kind=md size=100 abs=true`,
		`keys/ok.md id=keys/ok.md scope="keys" kind=md size=5 abs=true`,
		`link.md id=link.md scope="" kind=md size=4 abs=true`,
		`other/outside.md id=other/outside.md scope="other" kind=md size=10 abs=true`,
		`sub/b.md id=sub/b.md scope="sub" kind=md size=4 abs=true`,
		`sub/deeper/c.md id=sub/deeper/c.md scope="sub" kind=md size=4 abs=true`,
		`top.go id=top.go scope="" kind=go size=12 abs=true`,
	}
	if got := entryLines(w); !slices.Equal(got, want) {
		t.Errorf("entries:\n got  %q\n want %q", got, want)
	}
	// .env, keys/server.pem, sub/id_rsa.md and the link keys/secret.md to the .pem
	if w.secrets != 4 || w.skipped != 2 || len(w.failed) != 0 || len(w.errs) != 0 {
		t.Errorf("secrets %d skipped %d failed %v errors %v, want 4, 2, none, none", w.secrets, w.skipped, w.failed, w.errs)
	}
	for _, e := range w.entries {
		if e.mtime.IsZero() || e.chunker == nil {
			t.Errorf("%s: mtime %v chunker %v", e.rel, e.mtime, e.chunker)
		}
	}
	// the link keeps its own path, not its target's
	for _, e := range w.entries {
		if e.rel == "link.md" && e.abs != filepath.Join(root, "link.md") {
			t.Errorf("link entry abs %q, want the link's own path", e.abs)
		}
	}
}

// A directory that cannot be read is recorded (and covers its path) while the rest of the walk goes on.
func TestWalkerDirUnreadableDirectoryIsRecorded(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root reads everything")
	}
	root := buildWalkTree(t)
	locked := filepath.Join(root, "sub", "deeper")
	if err := os.Chmod(locked, 0); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.Chmod(locked, 0o755) })
	w := walkTree(t, root, Source{}, WithMaxSize(100))
	if !slices.Equal(w.failed, []string{"sub/deeper"}) || len(w.errs) != 1 ||
		!strings.HasPrefix(w.errs[0].Error(), `ingest: read dir "sub/deeper": `) || !errors.Is(w.errs[0], os.ErrPermission) {
		t.Errorf("failed %v errors %v", w.failed, w.errs)
	}
	if !w.covers("sub/deeper/c.md") || w.covers("sub/b.md") {
		t.Errorf("covers: deeper %v, sibling %v, want true and false", w.covers("sub/deeper/c.md"), w.covers("sub/b.md"))
	}
	if got := entryLines(w); !slices.ContainsFunc(got, func(l string) bool { return strings.HasPrefix(l, "sub/b.md ") }) {
		t.Errorf("the rest of the walk did not go on: %q", got)
	}
}

func TestWalkerDirStopsOnCancel(t *testing.T) {
	root := buildWalkTree(t)
	ing := New(newStore(t), Source{Root: root}, testOptions()...)
	w := &walker{ing: ing, root: root}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := w.walk(ctx); !errors.Is(err, context.Canceled) {
		t.Errorf("walk of a cancelled context: %v, want context.Canceled", err)
	}
	if len(w.entries) != 0 {
		t.Errorf("%d entries after cancel, want none", len(w.entries))
	}
}
