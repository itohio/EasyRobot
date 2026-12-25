package graph

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/itohio/EasyRobot/x/marshaller/types"
)

// edgeInfo holds edge information during marshalling.
// Note: cost is NOT stored - it's calculated via Graph.Cost() method when needed.
// Edge records only store FromID, ToID, DataOffset, and Flags.
type edgeInfo struct {
	fromID int64
	toID   int64
}

const dataEntryHeaderSize = 7 // uint32 payload length + uint8 type + uint16 type name length

type serializedDataEntry struct {
	dataType DataType
	typeName []byte
	payload  []byte
}

// writeNodeFile writes the node file to storage
func writeNodeFile(storage types.MappedStorage, nodes []capturedNode, kind graphKind) error {
	nodeCount := uint64(len(nodes))
	maxID := int64(0)
	for _, node := range nodes {
		if node.id > maxID {
			maxID = node.id
		}
	}

	// Calculate size needed
	headerSize := int64(NodeHeaderSize)
	recordsSize := int64(len(nodes)) * NodeRecordSize
	totalSize := headerSize + recordsSize

	// Grow storage if needed
	currentSize, err := storage.Size()
	if err != nil {
		return err
	}
	if totalSize > currentSize {
		if err := storage.Grow(totalSize); err != nil {
			return err
		}
	}

	// Map the entire file
	region, err := storage.Map(0, totalSize)
	if err != nil {
		return err
	}
	defer region.Unmap()

	data := region.Bytes()

	// Write header
	header := &NodeFileHeader{
		Magic:     [8]byte{'G', 'R', 'A', 'P', 'H', 'N', 'D', '1'},
		Version:   FormatVersion,
		MaxID:     maxID,
		NodeCount: nodeCount,
		// DataFileOffset and Checksum will be set later
	}
	header.Reserved[0] = graphKindToByte(kind)
	if err := WriteNodeHeader(data[0:NodeHeaderSize], header); err != nil {
		return err
	}

	// Write records
	offset := NodeHeaderSize
	for _, node := range nodes {
		record := &NodeRecord{
			ID:    node.id,
			Flags: FlagActive,
		}
		if err := WriteNodeRecord(data[offset:offset+NodeRecordSize], record); err != nil {
			return err
		}
		offset += NodeRecordSize
	}

	// Sync
	if err := region.Sync(); err != nil {
		return err
	}

	return nil
}

// writeEdgeFile writes the edge file to storage
func writeEdgeFile(storage types.MappedStorage, edges []edgeInfo, kind graphKind) error {
	edgeCount := uint64(len(edges))
	maxID := int64(0)
	for _, edge := range edges {
		if edge.fromID > maxID {
			maxID = edge.fromID
		}
		if edge.toID > maxID {
			maxID = edge.toID
		}
	}

	// Calculate size needed
	headerSize := int64(EdgeHeaderSize)
	recordsSize := int64(len(edges)) * EdgeRecordSize
	totalSize := headerSize + recordsSize

	// Grow storage if needed
	currentSize, err := storage.Size()
	if err != nil {
		return err
	}
	if totalSize > currentSize {
		if err := storage.Grow(totalSize); err != nil {
			return err
		}
	}

	// Map the entire file
	region, err := storage.Map(0, totalSize)
	if err != nil {
		return err
	}
	defer region.Unmap()

	data := region.Bytes()

	// Write header
	header := &EdgeFileHeader{
		Magic:     [8]byte{'G', 'R', 'A', 'P', 'H', 'E', 'D', '1'},
		Version:   FormatVersion,
		MaxID:     maxID,
		EdgeCount: edgeCount,
	}
	header.Reserved[0] = graphKindToByte(kind)
	if err := WriteEdgeHeader(data[0:EdgeHeaderSize], header); err != nil {
		return err
	}

	// Write records
	offset := EdgeHeaderSize
	for _, edge := range edges {
		record := &EdgeRecord{
			FromID: edge.fromID,
			ToID:   edge.toID,
			Flags:  FlagActive,
			// DataOffset will be set when writing data
		}
		if err := WriteEdgeRecord(data[offset:offset+EdgeRecordSize], record); err != nil {
			return err
		}
		offset += EdgeRecordSize
	}

	// Sync
	if err := region.Sync(); err != nil {
		return err
	}

	return nil
}

func newSerializedDataEntry(dataType DataType, typeName string, payload []byte) (serializedDataEntry, error) {
	if len(payload) > math.MaxInt32 {
		return serializedDataEntry{}, fmt.Errorf("data payload too large: %d bytes", len(payload))
	}
	entry := serializedDataEntry{
		dataType: dataType,
		payload:  make([]byte, len(payload)),
	}
	copy(entry.payload, payload)
	if typeName != "" {
		entry.typeName = []byte(typeName)
		if len(entry.typeName) > math.MaxUint16 {
			return serializedDataEntry{}, fmt.Errorf("type name too long: %d bytes", len(entry.typeName))
		}
	}
	return entry, nil
}

func writeDataFile(storage types.MappedStorage, nodeEntries, edgeEntries []serializedDataEntry, metadataEntry *serializedDataEntry) ([]uint64, []uint64, uint64, error) {
	all := append(append([]serializedDataEntry{}, nodeEntries...), edgeEntries...)
	if metadataEntry != nil {
		all = append(all, *metadataEntry)
	}
	totalSize, err := dataFileSize(all)
	if err != nil {
		return nil, nil, 0, err
	}

	region, err := mapGrown(storage, totalSize)
	if err != nil {
		return nil, nil, 0, err
	}
	defer region.Unmap()

	data := region.Bytes()
	header := &DataFileHeader{
		Magic:      [8]byte{'G', 'R', 'A', 'P', 'H', 'D', 'T', '1'},
		Version:    FormatVersion,
		EntryCount: uint64(len(all)),
	}
	if err := WriteDataHeader(data[:DataHeaderSize], header); err != nil {
		return nil, nil, 0, err
	}

	offset := int64(DataHeaderSize)
	nodeOffsets := make([]uint64, len(nodeEntries))
	edgeOffsets := make([]uint64, len(edgeEntries))
	var metadataOffset uint64
	for i, entry := range nodeEntries {
		nodeOffsets[i], offset = putDataEntry(data, offset, entry)
	}
	for i, entry := range edgeEntries {
		edgeOffsets[i], offset = putDataEntry(data, offset, entry)
	}
	if metadataEntry != nil {
		metadataOffset, _ = putDataEntry(data, offset, *metadataEntry)
	}

	if err := region.Sync(); err != nil {
		return nil, nil, 0, err
	}

	return nodeOffsets, edgeOffsets, metadataOffset, nil
}

// mapGrown grows storage to at least size bytes and maps its first size bytes.
func mapGrown(storage types.MappedStorage, size int64) (types.MappedRegion, error) {
	currentSize, err := storage.Size()
	if err != nil {
		return nil, err
	}
	if size > currentSize {
		if err := storage.Grow(size); err != nil {
			return nil, err
		}
	}
	return storage.Map(0, size)
}

// dataFileSize is the header plus the size of every entry, refusing an entry too large to encode.
func dataFileSize(entries []serializedDataEntry) (int64, error) {
	total := int64(DataHeaderSize)
	for _, entry := range entries {
		size, err := dataEntrySize(entry)
		if err != nil {
			return 0, err
		}
		total += size
	}
	return total, nil
}

// putDataEntry writes one entry (payload length, type, type-name length, type name, payload) at offset
// and returns the entry's offset and the offset after it.
func putDataEntry(data []byte, offset int64, entry serializedDataEntry) (entryOffset uint64, next int64) {
	start := int(offset)
	payloadLen := len(entry.payload)
	typeNameLen := len(entry.typeName)

	binary.LittleEndian.PutUint32(data[start:start+4], uint32(payloadLen))
	data[start+4] = byte(entry.dataType)
	binary.LittleEndian.PutUint16(data[start+5:start+7], uint16(typeNameLen))
	copy(data[start+dataEntryHeaderSize:start+dataEntryHeaderSize+typeNameLen], entry.typeName)
	copy(data[start+dataEntryHeaderSize+typeNameLen:start+dataEntryHeaderSize+typeNameLen+payloadLen], entry.payload)
	return uint64(offset), offset + int64(dataEntryHeaderSize+typeNameLen+payloadLen)
}
func dataEntrySize(entry serializedDataEntry) (int64, error) {
	if len(entry.payload) > math.MaxInt32 {
		return 0, fmt.Errorf("data payload too large: %d bytes", len(entry.payload))
	}
	if len(entry.typeName) > math.MaxUint16 {
		return 0, fmt.Errorf("type name too long: %d bytes", len(entry.typeName))
	}
	return int64(dataEntryHeaderSize + len(entry.typeName) + len(entry.payload)), nil
}

func updateNodeRecordDataOffset(storage types.MappedStorage, index int, dataOffset uint64) error {
	// Calculate exact size needed: header + all records up to and including this one
	requiredSize := int64(NodeHeaderSize) + int64(index+1)*NodeRecordSize
	region, err := storage.Map(0, requiredSize)
	if err != nil {
		return err
	}
	defer region.Unmap()

	data := region.Bytes()
	recordOffset := int64(NodeHeaderSize) + int64(index)*NodeRecordSize
	if recordOffset+NodeRecordSize > int64(len(data)) {
		return fmt.Errorf("node record %d out of bounds: offset %d, data len %d", index, recordOffset+NodeRecordSize, len(data))
	}
	recordBytes := data[recordOffset : recordOffset+NodeRecordSize]
	record, err := ReadNodeRecord(recordBytes)
	if err != nil {
		return fmt.Errorf("read node record %d: %w", index, err)
	}
	record.DataOffset = dataOffset
	if err := WriteNodeRecord(recordBytes, record); err != nil {
		return fmt.Errorf("write node record %d: %w", index, err)
	}
	if err := region.Sync(); err != nil {
		return fmt.Errorf("sync node record %d: %w", index, err)
	}
	return nil
}

func updateNodeHeaderDataOffset(storage types.MappedStorage, dataOffset uint64) error {
	region, err := storage.Map(0, NodeHeaderSize)
	if err != nil {
		return err
	}
	defer region.Unmap()

	header, err := ReadNodeHeader(region.Bytes())
	if err != nil {
		return err
	}
	header.DataFileOffset = dataOffset
	if err := WriteNodeHeader(region.Bytes(), header); err != nil {
		return err
	}
	return region.Sync()
}

func updateEdgeHeaderDataOffset(storage types.MappedStorage, dataOffset uint64) error {
	region, err := storage.Map(0, EdgeHeaderSize)
	if err != nil {
		return err
	}
	defer region.Unmap()

	header, err := ReadEdgeHeader(region.Bytes())
	if err != nil {
		return err
	}
	header.DataFileOffset = dataOffset
	if err := WriteEdgeHeader(region.Bytes(), header); err != nil {
		return err
	}
	return region.Sync()
}

func updateEdgeRecordDataOffset(storage types.MappedStorage, index int, dataOffset uint64) error {
	if dataOffset > math.MaxUint32 {
		return fmt.Errorf("edge data offset %d exceeds uint32 capacity", dataOffset)
	}
	// Calculate exact size needed: header + all records up to and including this one
	requiredSize := int64(EdgeHeaderSize) + int64(index+1)*EdgeRecordSize
	region, err := storage.Map(0, requiredSize)
	if err != nil {
		return err
	}
	defer region.Unmap()

	data := region.Bytes()
	recordOffset := int64(EdgeHeaderSize) + int64(index)*EdgeRecordSize
	if recordOffset+EdgeRecordSize > int64(len(data)) {
		return fmt.Errorf("edge record %d out of bounds: offset %d, data len %d", index, recordOffset+EdgeRecordSize, len(data))
	}
	recordBytes := data[recordOffset : recordOffset+EdgeRecordSize]
	record, err := ReadEdgeRecord(recordBytes)
	if err != nil {
		return fmt.Errorf("read edge record %d: %w", index, err)
	}
	record.DataOffset = uint32(dataOffset)
	if err := WriteEdgeRecord(recordBytes, record); err != nil {
		return fmt.Errorf("write edge record %d: %w", index, err)
	}
	if err := region.Sync(); err != nil {
		return fmt.Errorf("sync edge record %d: %w", index, err)
	}
	return nil
}
