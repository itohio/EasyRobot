//go:build !tinygo

package storage

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// stage opens path writable through f and sets its content.
func stage(t *testing.T, f *TarFactory, path, content string) {
	t.Helper()
	st, err := f.Factory()(path, false)
	if err != nil {
		t.Fatal(err)
	}
	if err := st.Grow(int64(len(content))); err != nil {
		t.Fatal(err)
	}
	r, err := st.Map(0, int64(len(content)))
	if err != nil {
		t.Fatal(err)
	}
	copy(r.Bytes(), content)
	r.Unmap()
	if err := st.Close(); err != nil {
		t.Fatal(err)
	}
}

// listTar returns "name=content" for every entry in archive order, and whether the file is gzip.
func listTar(t *testing.T, path string) ([]string, bool) {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	isGzip := len(raw) > 1 && raw[0] == 0x1f && raw[1] == 0x8b
	var r io.Reader = bytes.NewReader(raw)
	if isGzip {
		zr, err := gzip.NewReader(r)
		if err != nil {
			t.Fatal(err)
		}
		r = zr
	}
	tr := tar.NewReader(r)
	var out []string
	for {
		h, err := tr.Next()
		if err == io.EOF {
			return out, isGzip
		}
		if err != nil {
			t.Fatal(err)
		}
		b, _ := io.ReadAll(tr)
		out = append(out, h.Name+"="+string(b))
	}
}

func dirNames(t *testing.T, dir string) string {
	t.Helper()
	es, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	var n []string
	for _, e := range es {
		n = append(n, e.Name())
	}
	return strings.Join(n, ",")
}

func TestTarCommitCharacterisation(t *testing.T) {
	join := func(v []string) string { return strings.Join(v, ";") }
	// an entry that is not in the archive yet is named after its whole path, without the leading slash
	entryOf := func(dir, name string) string { return strings.TrimPrefix(filepath.Join(dir, name), "/") }

	t.Run("nothing dirty does not touch the archive", func(t *testing.T) {
		dir := t.TempDir()
		f := NewTarMap(filepath.Join(dir, "a.tar"))
		if err := f.Commit(); err != nil {
			t.Fatal(err)
		}
		if got := dirNames(t, dir); got != "" {
			t.Errorf("dir = %q", got)
		}
		if err := NewTarMap("").Commit(); err != nil {
			t.Errorf("empty archive path with nothing dirty: %v", err)
		}
	})
	t.Run("a dirty entry needs an archive path", func(t *testing.T) {
		f := NewTarMap("")
		stage(t, f, "/x/nodes.graph", "data")
		err := f.Commit()
		if err == nil || err.Error() != "tar storage: archive path is required for commit" {
			t.Fatalf("err = %v", err)
		}
		if len(f.dirty) != 1 {
			t.Errorf("dirty entries after the refusal = %d, want 1", len(f.dirty))
		}
	})
	t.Run("new plain archive", func(t *testing.T) {
		dir := t.TempDir()
		f := NewTarMap(filepath.Join(dir, "a.tar"))
		stage(t, f, filepath.Join(dir, "nodes.graph"), "NODES")
		if err := f.Commit(); err != nil {
			t.Fatal(err)
		}
		names, gz := listTar(t, filepath.Join(dir, "a.tar"))
		if join(names) != entryOf(dir, "nodes.graph")+"=NODES" || gz {
			t.Errorf("entries %v gzip=%v", names, gz)
		}
		if got := dirNames(t, dir); got != "a.tar" {
			t.Errorf("dir = %q: no temp file may stay", got)
		}
		if len(f.dirty) != 0 || len(f.pathIndex) != 0 {
			t.Errorf("dirty %d pathIndex %d after commit", len(f.dirty), len(f.pathIndex))
		}
		if err := f.Commit(); err != nil {
			t.Errorf("second commit: %v", err)
		}
	})
	for _, gz := range []bool{false, true} {
		name := "existing plain archive keeps its other entries first and replaces the dirty one"
		if gz {
			name = "existing gzip archive stays gzip, same rules"
		}
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			ar := filepath.Join(dir, "a.tar")
			writeTarArchive(t, ar, gz, map[string][]byte{"only.graph": []byte("KEEP")})
			f := NewTarMap(ar)
			stage(t, f, filepath.Join(dir, "nodes.graph"), "NEW")
			if err := f.Commit(); err != nil {
				t.Fatal(err)
			}
			names, gotGz := listTar(t, ar)
			if join(names) != "only.graph=KEEP;"+entryOf(dir, "nodes.graph")+"=NEW" || gotGz != gz {
				t.Errorf("entries %v gzip=%v", names, gotGz)
			}
		})
	}
	t.Run("a replaced entry is dropped from the copy", func(t *testing.T) {
		dir := t.TempDir()
		ar := filepath.Join(dir, "a.tar")
		writeTarArchive(t, ar, false, map[string][]byte{"nodes.graph": []byte("OLD")})
		f := NewTarMap(ar)
		stage(t, f, filepath.Join(dir, "nodes.graph"), "NEW")
		if err := f.Commit(); err != nil {
			t.Fatal(err)
		}
		if names, _ := listTar(t, ar); join(names) != "nodes.graph=NEW" {
			t.Errorf("entries %v", names)
		}
	})
	t.Run("unreadable existing archive fails and leaves it and the dir untouched", func(t *testing.T) {
		dir := t.TempDir()
		ar := filepath.Join(dir, "a.tar")
		junk := bytes.Repeat([]byte("not a tar archive at all "), 40)
		f := NewTarMap(ar)
		stage(t, f, filepath.Join(dir, "nodes.graph"), "NEW")
		if err := os.WriteFile(ar, junk, 0o600); err != nil {
			t.Fatal(err)
		}
		err := f.Commit()
		if err == nil || !strings.HasPrefix(err.Error(), "tar storage: failed to read archive:") {
			t.Fatalf("err = %v", err)
		}
		if got, _ := os.ReadFile(ar); !bytes.Equal(got, junk) {
			t.Error("archive changed")
		}
		if got := dirNames(t, dir); got != "a.tar" {
			t.Errorf("dir = %q", got)
		}
		if len(f.dirty) != 1 {
			t.Errorf("dirty = %d, want 1 (retry possible)", len(f.dirty))
		}
	})
	t.Run("temp file cannot be created", func(t *testing.T) {
		dir := t.TempDir()
		f := NewTarMap(filepath.Join(dir, "a.tar"))
		stage(t, f, filepath.Join(dir, "nodes.graph"), "x")
		f.tempDir = filepath.Join(dir, "missing")
		err := f.Commit()
		if err == nil || !strings.HasPrefix(err.Error(), "tar storage: failed to create temp archive:") {
			t.Fatalf("err = %v", err)
		}
	})
	t.Run("archive path is a directory: fails on format detection and removes the temp file", func(t *testing.T) {
		dir := t.TempDir()
		ar := filepath.Join(dir, "a.tar")
		f := NewTarMap(ar)
		stage(t, f, filepath.Join(dir, "nodes.graph"), "x")
		if err := os.Mkdir(ar, 0o700); err != nil {
			t.Fatal(err)
		}
		err := f.Commit()
		if err == nil || !strings.HasPrefix(err.Error(), "tar storage: failed to read archive header:") {
			t.Fatalf("err = %v", err)
		}
		if got := dirNames(t, dir); got != "a.tar" {
			t.Errorf("dir = %q, want only the directory", got)
		}
	})
}
