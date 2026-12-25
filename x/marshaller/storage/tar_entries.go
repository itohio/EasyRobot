//go:build !tinygo

// Locating and loading tar entries: names, gzip detection, offsets, existing files and candidates.

package storage

import (
	"archive/tar"
	"compress/gzip"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"os"
	"path"
	"path/filepath"
	"strings"

	"github.com/itohio/EasyRobot/x/marshaller/types"
)

func normalizeTarEntry(name string) string {
	clean := path.Clean(strings.TrimLeft(strings.TrimSpace(name), "/"))
	clean = strings.TrimPrefix(clean, "./")
	if clean == "." {
		return ""
	}
	return clean
}

func detectGzip(file *os.File) (bool, error) {
	var magic [2]byte
	if _, err := file.ReadAt(magic[:], 0); err != nil {
		if errors.Is(err, io.EOF) {
			return false, nil
		}
		return false, fmt.Errorf("tar storage: failed to read archive header: %w", err)
	}
	return magic[0] == 0x1f && magic[1] == 0x8b, nil
}

func loadGzipEntry(file *os.File, entryNames []string) ([]byte, string, error) {
	if _, err := file.Seek(0, io.SeekStart); err != nil {
		return nil, "", fmt.Errorf("tar storage: failed to rewind archive: %w", err)
	}

	gzipReader, err := gzip.NewReader(file)
	if err != nil {
		return nil, "", fmt.Errorf("tar storage: failed to open gzip stream: %w", err)
	}
	defer gzipReader.Close()

	tarReader := tar.NewReader(gzipReader)
	candidates := makeCandidateSet(entryNames)

	for {
		header, err := tarReader.Next()
		if err == io.EOF {
			return nil, "", fs.ErrNotExist
		}
		if err != nil {
			return nil, "", fmt.Errorf("tar storage: failed to read tar header: %w", err)
		}

		if !header.FileInfo().Mode().IsRegular() {
			continue
		}

		normalized := normalizeTarEntry(header.Name)
		if _, ok := candidates[normalized]; !ok {
			continue
		}

		if header.Size > int64(math.MaxInt) {
			return nil, "", fmt.Errorf("tar storage: entry %s too large (%d bytes) to materialize in memory", header.Name, header.Size)
		}

		data := make([]byte, header.Size)
		if _, err := io.ReadFull(tarReader, data); err != nil {
			return nil, "", fmt.Errorf("tar storage: failed to read entry %s: %w", header.Name, err)
		}
		return data, normalized, nil
	}
}

type countingReader struct {
	r io.Reader
	n int64
}

func (c *countingReader) Read(p []byte) (int, error) {
	n, err := c.r.Read(p)
	c.n += int64(n)
	return n, err
}

func locateTarEntry(file *os.File, entryNames []string) (int64, int64, string, error) {
	if _, err := file.Seek(0, io.SeekStart); err != nil {
		return 0, 0, "", fmt.Errorf("tar storage: failed to rewind archive: %w", err)
	}

	counter := &countingReader{r: file}
	tarReader := tar.NewReader(counter)
	candidates := makeCandidateSet(entryNames)

	for {
		header, err := tarReader.Next()
		if err == io.EOF {
			return 0, 0, "", fs.ErrNotExist
		}
		if err != nil {
			return 0, 0, "", fmt.Errorf("tar storage: failed to read tar header: %w", err)
		}

		if !header.FileInfo().Mode().IsRegular() {
			continue
		}

		dataOffset := counter.n
		normalized := normalizeTarEntry(header.Name)
		if _, ok := candidates[normalized]; ok {
			return dataOffset, header.Size, normalized, nil
		}

		// Skip entry payload to advance to the next header.
		if _, err := io.Copy(io.Discard, tarReader); err != nil {
			return 0, 0, "", fmt.Errorf("tar storage: failed to skip entry: %w", err)
		}
	}
}

func openExistingFile(path string, readOnly bool) (types.MappedStorage, error) {
	if _, err := os.Stat(path); err != nil {
		return nil, err
	}

	var flags int
	if readOnly {
		flags = os.O_RDONLY
	} else {
		flags = os.O_RDWR
	}

	file, err := os.OpenFile(path, flags, 0644)
	if err != nil {
		return nil, err
	}

	storage, err := newFileStorage(file, readOnly)
	if err != nil {
		file.Close()
		return nil, err
	}
	return storage, nil
}

func entryCandidates(path string) []string {
	var candidates []string

	if normalized := normalizeTarEntry(filepath.ToSlash(path)); normalized != "" {
		candidates = append(candidates, normalized)
	}

	if base := normalizeTarEntry(filepath.Base(path)); base != "" {
		duplicate := len(candidates) > 0 && candidates[len(candidates)-1] == base
		if !duplicate {
			candidates = append(candidates, base)
		}
	}

	return candidates
}

func makeCandidateSet(entries []string) map[string]struct{} {
	set := make(map[string]struct{}, len(entries))
	for _, entry := range entries {
		if entry == "" {
			continue
		}
		set[entry] = struct{}{}
	}
	return set
}
