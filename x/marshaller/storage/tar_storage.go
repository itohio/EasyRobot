//go:build !tinygo

// The mapped storage of one tar entry and its read-only view.

package storage

import (
	"errors"
	"fmt"
	"io"
	"sync"

	"github.com/itohio/EasyRobot/x/marshaller/types"
)

func (s *tarStorage) Map(offset, length int64) (types.MappedRegion, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.closed {
		return nil, errors.New("tar storage: storage is closed")
	}

	if offset < 0 || offset > s.size {
		return nil, fmt.Errorf("tar storage: invalid offset %d (size: %d)", offset, s.size)
	}

	if length == 0 {
		length = s.size - offset
	}

	if length <= 0 {
		return nil, errors.New("tar storage: cannot map empty region")
	}

	if length < 0 {
		return nil, fmt.Errorf("tar storage: invalid length %d", length)
	}

	if offset+length > s.size {
		return nil, fmt.Errorf("tar storage: region extends beyond entry (offset: %d, length: %d, size: %d)", offset, length, s.size)
	}

	if s.data != nil {
		region := &memoryRegion{
			data: s.data[offset : offset+length],
		}
		return region, nil
	}

	if s.file == nil {
		return nil, errors.New("tar storage: no backing file")
	}

	region, err := newFileRegion(s.file, s.offset+offset, length, true)
	if err != nil {
		return nil, err
	}

	if s.regions == nil {
		s.regions = make(map[*fileRegion]struct{})
	}
	s.regions[region] = struct{}{}

	return region, nil
}

func (s *tarStorage) Size() (int64, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.closed {
		return 0, errors.New("tar storage: storage is closed")
	}
	return s.size, nil
}

func (s *tarStorage) Grow(size int64) error {
	return errors.New("tar storage: grow is not supported for archive entries")
}

func (s *tarStorage) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.closed {
		return nil
	}

	var closeErr error

	for region := range s.regions {
		if region == nil {
			continue
		}
		if err := region.Unmap(); err != nil && closeErr == nil {
			closeErr = err
		}
	}
	s.regions = nil

	if s.file != nil {
		if err := s.file.Close(); err != nil && closeErr == nil {
			closeErr = err
		}
		s.file = nil
	}

	s.data = nil
	s.closed = true
	return closeErr
}

func (s *tarStorage) ReaderWriterSeeker() (io.ReadWriteSeeker, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.closed {
		return nil, errors.New("tar storage: storage is closed")
	}
	return &tarView{storage: s}, nil
}

type tarView struct {
	storage *tarStorage
	pos     int64
	mu      sync.Mutex
}

func (v *tarView) Read(p []byte) (int, error) {
	v.mu.Lock()
	defer v.mu.Unlock()

	s := v.storage
	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.closed {
		return 0, io.EOF
	}

	if v.pos >= s.size {
		return 0, io.EOF
	}

	remaining := s.size - v.pos
	toRead := int64(len(p))
	if toRead > remaining {
		toRead = remaining
	}

	if toRead == 0 {
		return 0, nil
	}

	if s.data != nil {
		copy(p, s.data[v.pos:v.pos+toRead])
	} else {
		if s.file == nil {
			return 0, fmt.Errorf("tar storage: backing file missing")
		}
		_, err := s.file.ReadAt(p[:toRead], s.offset+v.pos)
		if err != nil && !errors.Is(err, io.EOF) {
			return 0, err
		}
	}

	v.pos += toRead
	return int(toRead), nil
}

func (v *tarView) Write([]byte) (int, error) {
	return 0, errors.New("tar storage: archive entries are read-only")
}

func (v *tarView) Seek(offset int64, whence int) (int64, error) {
	v.mu.Lock()
	defer v.mu.Unlock()

	s := v.storage
	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.closed {
		return 0, fmt.Errorf("tar storage: storage is closed")
	}

	var newPos int64
	switch whence {
	case io.SeekStart:
		newPos = offset
	case io.SeekCurrent:
		newPos = v.pos + offset
	case io.SeekEnd:
		newPos = s.size + offset
	default:
		return 0, fmt.Errorf("tar storage: invalid whence: %d", whence)
	}

	if newPos < 0 {
		return 0, fmt.Errorf("tar storage: negative position: %d", newPos)
	}

	if newPos > s.size {
		return 0, fmt.Errorf("tar storage: position beyond end: %d", newPos)
	}

	v.pos = newPos
	return newPos, nil
}
