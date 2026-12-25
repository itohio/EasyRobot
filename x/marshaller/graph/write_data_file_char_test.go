package graph

import (
	"encoding/hex"
	"fmt"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func hexOf(t *testing.T, b []byte) string {
	t.Helper()
	return hex.EncodeToString(b)
}

func entry(dt DataType, name string, payload ...byte) serializedDataEntry {
	return serializedDataEntry{dataType: dt, typeName: []byte(name), payload: payload}
}

func TestWriteDataFileCharacterisation(t *testing.T) {
	newStorage := func(t *testing.T) (storage interface {
		Size() (int64, error)
	}, write func(n, e []serializedDataEntry, m *serializedDataEntry) ([]uint64, []uint64, uint64, error), dump func() []byte) {
		t.Helper()
		st, err := NewMemoryMap()("data", false)
		require.NoError(t, err)
		t.Cleanup(func() { st.Close() })
		return st, func(n, e []serializedDataEntry, m *serializedDataEntry) ([]uint64, []uint64, uint64, error) {
				return writeDataFile(st, n, e, m)
			}, func() []byte {
				sz, _ := st.Size()
				r, err := st.Map(0, sz)
				require.NoError(t, err)
				defer r.Unmap()
				return append([]byte(nil), r.Bytes()...)
			}
	}

	t.Run("nodes, edges and metadata", func(t *testing.T) {
		_, write, dump := newStorage(t)
		meta := entry(DataTypeString, "", 'm')
		n, e, m, err := write(
			[]serializedDataEntry{entry(DataTypeUint8, "", 7), entry(DataTypeProtobuf, "pkg.T", 1, 2, 3)},
			[]serializedDataEntry{entry(DataTypeBytes, "", 9, 9)},
			&meta)
		require.NoError(t, err)
		h := uint64(DataHeaderSize)
		assert.Equal(t, []uint64{h, h + 8}, n)          // 4+1+2 header + 1 payload = 8
		assert.Equal(t, []uint64{h + 8 + 7 + 5 + 3}, e) // second entry: 7 + 5 name + 3 payload
		assert.Equal(t, h+8+15+9, m)                    // edge entry: 7 + 2
		raw := dump()
		assert.Equal(t, int(h)+8+15+9+8, len(raw))
		hdr := raw[:DataHeaderSize]
		assert.Equal(t, "GRAPHDT1", string(hdr[:8]))
		body := hexOf(t, raw[DataHeaderSize:])
		assert.Equal(t,
			"01000000"+"09"+"0000"+"07"+ // uint8 7
				"03000000"+"00"+"0500"+hex.EncodeToString([]byte("pkg.T"))+"010203"+ // protobuf
				"02000000"+"01"+"0000"+"0909"+ // bytes
				"01000000"+"02"+"0000"+"6d", // string "m"
			body)
		got, err := ReadDataHeader(hdr)
		require.NoError(t, err)
		assert.EqualValues(t, 4, got.EntryCount)
	})

	t.Run("no metadata and no entries", func(t *testing.T) {
		_, write, dump := newStorage(t)
		n, e, m, err := write(nil, nil, nil)
		require.NoError(t, err)
		assert.Empty(t, n)
		assert.Empty(t, e)
		assert.Zero(t, m)
		assert.Len(t, dump(), DataHeaderSize)
	})

	t.Run("metadata only", func(t *testing.T) {
		_, write, _ := newStorage(t)
		meta := entry(DataTypeBytes, "")
		_, _, m, err := write(nil, nil, &meta)
		require.NoError(t, err)
		assert.EqualValues(t, DataHeaderSize, m)
	})

	t.Run("storage already larger is not shrunk", func(t *testing.T) {
		st, write, dump := newStorage(t)
		_, _, _, err := write([]serializedDataEntry{entry(DataTypeBytes, "", 1, 2, 3, 4, 5)}, nil, nil)
		require.NoError(t, err)
		before := len(dump())
		_, _, _, err = write([]serializedDataEntry{entry(DataTypeBytes, "")}, nil, nil)
		require.NoError(t, err)
		sz, _ := st.Size()
		assert.EqualValues(t, before, sz)
	})

	t.Run("oversize type name is refused before touching storage", func(t *testing.T) {
		st, write, _ := newStorage(t)
		_, _, _, err := write([]serializedDataEntry{{dataType: DataTypeBytes, typeName: make([]byte, math.MaxUint16+1)}}, nil, nil)
		require.EqualError(t, err, fmt.Sprintf("type name too long: %d bytes", math.MaxUint16+1))
		sz, _ := st.Size()
		assert.Zero(t, sz)
	})
}
