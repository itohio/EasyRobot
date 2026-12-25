//go:build !tinygo

package storage

import (
	"io"
	"path/filepath"
	"testing"

	"github.com/itohio/EasyRobot/x/marshaller/types"
)

// A read-only request for a path that was already opened for writing reads what was written (the entry is not in the
// archive yet), but it cannot grow or write: the storage it gets honours readOnly like the file storage does.
func TestTarReadOnlyRequestForAWritableEntryReadsButCannotWrite(t *testing.T) {
	dir := t.TempDir()
	factory := NewTarMap(filepath.Join(dir, "a.tar")).Factory()
	path := filepath.Join(dir, "x.bin")

	w, err := factory(path, false)
	if err != nil {
		t.Fatalf("writable open: %v", err)
	}
	if err := w.Grow(5); err != nil {
		t.Fatalf("Grow: %v", err)
	}
	wv, err := w.(types.ReaderWriterSeekerStorage).ReaderWriterSeeker()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := wv.Write([]byte("hello")); err != nil {
		t.Fatalf("Write: %v", err)
	}

	r, err := factory(path, true)
	if err != nil {
		t.Fatalf("read-only open: %v", err)
	}
	rv, err := r.(types.ReaderWriterSeekerStorage).ReaderWriterSeeker()
	if err != nil {
		t.Fatal(err)
	}
	got, err := io.ReadAll(rv)
	if err != nil || string(got) != "hello" {
		t.Fatalf("read %q, %v; want hello", got, err)
	}
	if err := r.Grow(16); err == nil {
		t.Error("Grow on a read-only storage succeeded")
	}
	if _, err := rv.Seek(0, io.SeekStart); err != nil {
		t.Fatal(err)
	}
	if _, err := rv.Write([]byte("J")); err == nil {
		t.Error("Write on a read-only storage succeeded")
	}
	size, err := w.Size()
	if err != nil || size != 5 {
		t.Errorf("the writable storage has size %d, %v; want 5", size, err)
	}
}
