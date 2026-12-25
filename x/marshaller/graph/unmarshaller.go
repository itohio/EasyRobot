package graph

import (
	"fmt"
	"io"

	marshalpb "github.com/itohio/EasyRobot/types/marshaller"
	"github.com/itohio/EasyRobot/x/marshaller/types"
)

// GraphUnmarshaller implements types.Unmarshaller for graph storage.
type GraphUnmarshaller struct {
	storageFactory types.MappedStorageFactory
	opts           types.Options
	cfg            config
}

// NewUnmarshaller creates a new graph unmarshaller.
func NewUnmarshaller(storageFactory types.MappedStorageFactory, opts ...types.Option) (*GraphUnmarshaller, error) {
	u := &GraphUnmarshaller{
		storageFactory: storageFactory,
		opts:           types.Options{},
		cfg:            config{mirror: true},
	}

	for _, opt := range opts {
		opt.Apply(&u.opts)
	}

	_, u.cfg = applyOptions(u.opts, u.cfg, opts)
	u.cfg.readOnly = true

	return u, nil
}

// Format returns the format name.
func (u *GraphUnmarshaller) Format() string {
	return "graph"
}

// Unmarshal loads a graph from storage.
func (u *GraphUnmarshaller) Unmarshal(r io.Reader, dst any, opts ...types.Option) error {
	if dst == nil {
		return types.NewError("unmarshal", "graph", "dst cannot be nil", nil)
	}

	_, localCfg := applyOptions(u.opts, u.cfg, opts)

	storages, err := u.openStorages(localCfg)
	if err != nil {
		return err
	}
	storedGraph, meta, err := loadStoredGraph(storages, localCfg)
	if err != nil {
		return err
	}
	return assignStoredGraph(dst, storedGraph, meta, localCfg)
}

// openStorages opens the node, edge and data storages read-only, in that order. If one fails to open the ones opened
// are closed and the error is returned as an unmarshal error.
func (u *GraphUnmarshaller) openStorages(cfg config) ([]types.MappedStorage, error) {
	var storages []types.MappedStorage
	for _, f := range []struct{ what, path string }{
		{"node", cfg.nodePath}, {"edge", cfg.edgePath}, {"data", cfg.dataPath},
	} {
		s, err := u.storageFactory(f.path, true)
		if err != nil {
			closeStorages(storages)
			return nil, types.NewError("unmarshal", "graph", fmt.Sprintf("failed to open %s storage: %v", f.what, err), err)
		}
		storages = append(storages, s)
	}
	return storages, nil
}

// loadStoredGraph reads the node and edge headers and the graph metadata, checks the protobuf types in the data
// storage and builds the stored graph over the three storages (node, edge, data). On an error it closes the storages
// and returns it as an unmarshal error; on success the stored graph owns them. The metadata is nil when the file has
// none.
func loadStoredGraph(storages []types.MappedStorage, cfg config) (*StoredGraph, *marshalpb.GraphMetadata, error) {
	nodeStorage, edgeStorage, dataStorage := storages[0], storages[1], storages[2]
	fail := func(err error) (*StoredGraph, *marshalpb.GraphMetadata, error) {
		closeStorages(storages)
		return nil, nil, types.NewError("unmarshal", "graph", err.Error(), err)
	}

	nodeHeader, err := readNodeFileHeader(nodeStorage)
	if err != nil {
		return fail(err)
	}
	edgeHeader, err := readEdgeFileHeader(edgeStorage)
	if err != nil {
		return fail(err)
	}

	graphKind := graphKindFromByte(nodeHeader.Reserved[0])
	metadataOffset := nodeHeader.DataFileOffset
	if metadataOffset == 0 {
		metadataOffset = edgeHeader.DataFileOffset
	}
	meta, err := readGraphMetadata(dataStorage, metadataOffset)
	if err != nil {
		return fail(err)
	}
	if meta != nil {
		graphKind = graphKindFromProtoKind(meta.GetKind())
	}

	if err := validateProtobufTypes(dataStorage, cfg.registeredTypes); err != nil {
		return fail(err)
	}

	storedGraph, err := newStoredGraph(nodeStorage, edgeStorage, dataStorage, cfg.registeredTypes, graphKind)
	if err != nil {
		closeStorages(storages)
		return nil, nil, types.NewError("unmarshal", "graph", fmt.Sprintf("failed to load stored graph: %v", err), err)
	}
	return storedGraph, meta, nil
}

// assignStoredGraph stores into dst, a *StoredGraph, *StoredTree, *StoredDecisionTree or *StoredExpressionGraph, the
// stored graph or the view of it the destination needs. Any other destination, or a destination whose metadata is
// missing, is an unmarshal error and the stored graph is closed.
func assignStoredGraph(dst any, storedGraph *StoredGraph, meta *marshalpb.GraphMetadata, cfg config) error {
	fail := func(err error) error {
		storedGraph.Close()
		return types.NewError("unmarshal", "graph", err.Error(), err)
	}

	switch target := dst.(type) {
	case *StoredGraph:
		*target = *storedGraph
	case *StoredTree:
		tree, err := newStoredTree(storedGraph, meta)
		if err != nil {
			return fail(err)
		}
		*target = *tree
	case *StoredDecisionTree:
		dTree, err := newStoredDecisionTree(storedGraph, meta, cfg)
		if err != nil {
			return fail(err)
		}
		*target = *dTree
	case *StoredExpressionGraph:
		expr, err := newStoredExpressionGraph(storedGraph, meta, cfg)
		if err != nil {
			return fail(err)
		}
		*target = *expr
	default:
		storedGraph.Close()
		return types.NewError("unmarshal", "graph", "unsupported destination type", nil)
	}
	return nil
}

func closeStorages(storages []types.MappedStorage) {
	for _, s := range storages {
		if s != nil {
			_ = s.Close()
		}
	}
}
