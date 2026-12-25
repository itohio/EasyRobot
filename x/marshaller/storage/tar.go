//go:build !tinygo

package storage

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/itohio/EasyRobot/x/marshaller/types"
)

type tarStorage struct {
	mu        sync.RWMutex
	size      int64
	readOnly  bool
	file      *os.File
	offset    int64
	regions   map[*fileRegion]struct{}
	data      []byte
	closed    bool
	entryName string
}

// TarFactory serves types.MappedStorage for paths inside a tar archive, plain or gzip-compressed. A path that exists on
// disk is opened as that file; otherwise a read-only request reads the entry from the archive, and a writable request
// gets an in-memory buffer, seeded from the entry if the archive has one, which Commit writes back.
type TarFactory struct {
	archivePath string

	mu        sync.Mutex
	dirty     map[string]*writableEntry // keyed by normalized entry name
	pathIndex map[string]string         // logical path -> entry name
	tempDir   string
}

type writableEntry struct {
	entryName   string
	logicalPath string
	buffer      *bufferStorage
}

// NewTarMap returns a TarFactory for the archive at archivePath, with surrounding spaces trimmed; the archive need not
// exist yet. Commit writes its temporary file in the directory of archivePath.
func NewTarMap(archivePath string) *TarFactory {
	return &TarFactory{
		archivePath: strings.TrimSpace(archivePath),
		dirty:       make(map[string]*writableEntry),
		pathIndex:   make(map[string]string),
		tempDir:     filepath.Dir(archivePath),
	}
}

// Factory returns the types.MappedStorageFactory of f: for a path, it opens the file on disk if there is one, else the
// archive entry (read-only) or a writable in-memory buffer for it. It returns an error for an empty path, when no entry
// name can be derived from the path, and, read-only, when the archive is not configured or has no such entry. A path
// already opened for writing is served from its buffer: writable for a writable request, a read-only view of it (Grow
// and Write fail) for a read-only one.
func (f *TarFactory) Factory() types.MappedStorageFactory {
	return f.create
}

func (f *TarFactory) create(path string, readOnly bool) (types.MappedStorage, error) {
	if entry := f.getCachedEntry(path); entry != nil {
		return entry.openStorage(readOnly)
	}

	if path == "" {
		return nil, errors.New("tar storage: path cannot be empty")
	}

	if storage, err := openExistingFile(path, readOnly); err == nil {
		return storage, nil
	} else if !errors.Is(err, os.ErrNotExist) {
		return nil, fmt.Errorf("tar storage: failed to open %s: %w", path, err)
	}

	candidates := entryCandidates(path)
	if len(candidates) == 0 {
		return nil, fmt.Errorf("tar storage: unable to derive archive entry for %s", path)
	}

	if readOnly {
		return f.openArchiveReadOnly(candidates)
	}

	entry, err := f.prepareWritableEntry(path, candidates)
	if err != nil {
		return nil, err
	}

	return entry.openStorage(false)
}

func (f *TarFactory) openArchiveReadOnly(candidates []string) (types.MappedStorage, error) {
	if f.archivePath == "" {
		return nil, fmt.Errorf("tar storage: archive not configured")
	}

	file, err := os.Open(f.archivePath)
	if err != nil {
		return nil, fmt.Errorf("tar storage: failed to open archive %s: %w", f.archivePath, err)
	}

	isGzip, err := detectGzip(file)
	if err != nil {
		file.Close()
		return nil, err
	}

	if isGzip {
		data, matchedEntry, err := loadGzipEntry(file, candidates)
		file.Close()
		if err != nil {
			return nil, err
		}
		return &tarStorage{
			size:      int64(len(data)),
			readOnly:  true,
			data:      data,
			entryName: matchedEntry,
			regions:   make(map[*fileRegion]struct{}),
		}, nil
	}

	offset, size, matchedEntry, err := locateTarEntry(file, candidates)
	if err != nil {
		file.Close()
		return nil, err
	}

	return &tarStorage{
		size:      size,
		readOnly:  true,
		file:      file,
		offset:    offset,
		entryName: matchedEntry,
		regions:   make(map[*fileRegion]struct{}),
	}, nil
}

func (f *TarFactory) prepareWritableEntry(path string, candidates []string) (*writableEntry, error) {
	entryName := candidates[0]
	var initial []byte
	if data, matched, err := f.readArchiveEntry(candidates); err == nil {
		entryName = matched
		initial = data
	} else if err != nil && !errors.Is(err, fs.ErrNotExist) && !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}

	entry := &writableEntry{
		entryName:   entryName,
		logicalPath: path,
		buffer:      newBufferStorage(initial),
	}

	f.mu.Lock()
	defer f.mu.Unlock()
	f.dirty[entry.entryName] = entry
	f.pathIndex[path] = entry.entryName

	return entry, nil
}

func (f *TarFactory) getCachedEntry(path string) *writableEntry {
	f.mu.Lock()
	defer f.mu.Unlock()
	if entryName, ok := f.pathIndex[path]; ok {
		return f.dirty[entryName]
	}
	return nil
}

// openStorage returns the entry's buffer for writing, or a read-only view of it: the same bytes, but Grow and Write fail.
func (entry *writableEntry) openStorage(readOnly bool) (types.MappedStorage, error) {
	if readOnly {
		return readOnlyBuffer{entry.buffer}, nil
	}
	return entry.buffer, nil
}
