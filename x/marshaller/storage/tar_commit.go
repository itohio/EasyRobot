//go:build !tinygo

// Writing the archive back: Commit, dirty snapshot, rewriting entries and reading existing ones.

package storage

import (
	"archive/tar"
	"compress/gzip"
	"errors"
	"fmt"
	"io"
	"os"
)

// Commit rewrites the archive: it copies the entries that are not being written and writes each writable buffer as its
// entry, into a temporary file next to the archive (gzip-compressed if the current archive is), then renames it over
// the archive. It returns nil when nothing was written to and an error when the archive path is empty; on success the
// written entries are forgotten, so a later request for their paths reads the archive again.
func (f *TarFactory) Commit() error {
	dirtyEntries, dirtyMap, err := f.snapshotDirty()
	if err != nil || len(dirtyEntries) == 0 {
		return err
	}

	tempFile, err := os.CreateTemp(f.tempDir, "tar-archive-*")
	if err != nil {
		return fmt.Errorf("tar storage: failed to create temp archive: %w", err)
	}
	tempPath := tempFile.Name()

	if err := f.writeArchive(tempFile, dirtyEntries, dirtyMap); err != nil {
		os.Remove(tempPath)
		return err
	}
	if err := os.Rename(tempPath, f.archivePath); err != nil {
		os.Remove(tempPath)
		return fmt.Errorf("tar storage: failed to finalize archive: %w", err)
	}

	f.mu.Lock()
	for _, entry := range dirtyEntries {
		delete(f.pathIndex, entry.logicalPath)
		delete(f.dirty, entry.entryName)
	}
	f.mu.Unlock()

	return nil
}

// snapshotDirty returns the dirty entries as a slice and by name; none when nothing is dirty.
func (f *TarFactory) snapshotDirty() ([]*writableEntry, map[string]*writableEntry, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.dirty) == 0 {
		return nil, nil, nil
	}
	if f.archivePath == "" {
		return nil, nil, fmt.Errorf("tar storage: archive path is required for commit")
	}
	entries := make([]*writableEntry, 0, len(f.dirty))
	byName := make(map[string]*writableEntry, len(f.dirty))
	for name, entry := range f.dirty {
		entries = append(entries, entry)
		byName[name] = entry
	}
	return entries, byName, nil
}

// writeArchive writes the existing archive's other entries, then the dirty ones, to tempFile in the
// archive's current format (gzip or plain) and closes it; on error tempFile is closed too.
func (f *TarFactory) writeArchive(tempFile *os.File, entries []*writableEntry, byName map[string]*writableEntry) (err error) {
	defer func() {
		if err != nil {
			tempFile.Close()
		}
	}()

	isGzip, err := f.currentArchiveIsGzip()
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}

	var writer io.Writer = tempFile
	var gzipWriter *gzip.Writer
	if isGzip {
		gzipWriter = gzip.NewWriter(tempFile)
		writer = gzipWriter
	}
	tw := tar.NewWriter(writer)

	err = f.copyExistingEntries(tw, byName)
	for i := 0; err == nil && i < len(entries); i++ {
		err = entries[i].buffer.writeToTar(tw, entries[i].entryName)
	}
	if err != nil {
		tw.Close()
		if gzipWriter != nil {
			gzipWriter.Close()
		}
		return err
	}

	if err := tw.Close(); err != nil {
		if gzipWriter != nil {
			gzipWriter.Close()
		}
		return err
	}
	if gzipWriter != nil {
		if err := gzipWriter.Close(); err != nil {
			return err
		}
	}
	return tempFile.Close()
}

func (f *TarFactory) currentArchiveIsGzip() (bool, error) {
	if f.archivePath == "" {
		return false, os.ErrNotExist
	}

	file, err := os.Open(f.archivePath)
	if err != nil {
		return false, err
	}
	defer file.Close()

	return detectGzip(file)
}

func (f *TarFactory) copyExistingEntries(tw *tar.Writer, dirty map[string]*writableEntry) error {
	if f.archivePath == "" {
		return nil
	}

	src, err := os.Open(f.archivePath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return err
	}
	defer src.Close()

	isGzip, err := detectGzip(src)
	if err != nil {
		return err
	}

	if _, err := src.Seek(0, io.SeekStart); err != nil {
		return err
	}

	var reader io.Reader = src
	var gzipReader *gzip.Reader
	if isGzip {
		gzipReader, err = gzip.NewReader(src)
		if err != nil {
			return err
		}
		defer gzipReader.Close()
		reader = gzipReader
	}

	tr := tar.NewReader(reader)
	for {
		header, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return fmt.Errorf("tar storage: failed to read archive: %w", err)
		}

		normalized := normalizeTarEntry(header.Name)
		if _, replaced := dirty[normalized]; replaced {
			if _, err := io.Copy(io.Discard, tr); err != nil {
				return err
			}
			continue
		}

		if err := tw.WriteHeader(header); err != nil {
			return fmt.Errorf("tar storage: failed to write header: %w", err)
		}
		if _, err := io.Copy(tw, tr); err != nil {
			return fmt.Errorf("tar storage: failed to copy entry: %w", err)
		}
	}

	return nil
}

func (f *TarFactory) readArchiveEntry(entryNames []string) ([]byte, string, error) {
	if f.archivePath == "" {
		return nil, "", os.ErrNotExist
	}

	file, err := os.Open(f.archivePath)
	if err != nil {
		return nil, "", err
	}
	defer file.Close()

	isGzip, err := detectGzip(file)
	if err != nil {
		return nil, "", err
	}

	if isGzip {
		return loadGzipEntry(file, entryNames)
	}

	offset, size, matchedEntry, err := locateTarEntry(file, entryNames)
	if err != nil {
		return nil, "", err
	}

	data := make([]byte, size)
	if _, err := file.ReadAt(data, offset); err != nil {
		return nil, "", err
	}

	return data, matchedEntry, nil
}
