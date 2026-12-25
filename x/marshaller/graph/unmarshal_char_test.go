package graph

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	graphlib "github.com/itohio/EasyRobot/x/math/graph"
	"github.com/itohio/EasyRobot/x/math/mat"
)

// closeCounter wraps a storage and counts its Close calls.
type closeCounter struct {
	types.MappedStorage
	closed *int
}

func (s closeCounter) Close() error {
	*s.closed++
	return s.MappedStorage.Close()
}

// countingFactory opens through inner, counts opens and closes, and fails the failAt-th open (1-based; 0 never).
func countingFactory(inner types.MappedStorageFactory, failAt int, opens, closed *int) types.MappedStorageFactory {
	return func(path string, readOnly bool) (types.MappedStorage, error) {
		*opens++
		if *opens == failAt {
			return nil, errors.New("boom")
		}
		s, err := inner(path, readOnly)
		if err != nil {
			return nil, err
		}
		return closeCounter{s, closed}, nil
	}
}

// writeSmallGraph marshals a 2x2 matrix graph to three files in a temp dir and returns the options that name them.
func writeSmallGraph(t *testing.T) (opts []types.Option, dir string) {
	t.Helper()
	dir = t.TempDir()
	opts = []types.Option{
		WithPath(filepath.Join(dir, "nodes.graph")),
		WithEdgesPath(filepath.Join(dir, "edges.graph")),
		WithLabelsPath(filepath.Join(dir, "data.graph")),
	}
	m := mat.New(2, 2)
	m[0][0], m[0][1], m[1][0], m[1][1] = 1, 2, 3, 4
	mar, err := NewMarshaller(NewFileMap(), opts...)
	require.NoError(t, err)
	require.NoError(t, mar.Marshal(nil, &graphlib.MatrixGraph{Matrix: m, Obstacle: -1}))
	return opts, dir
}

// Unmarshal's error texts, and how many of the three storages it closes on each failure (a storage it opened is closed
// by it unless a stored graph took it over, and a stored graph closes all three).
func TestUnmarshalCharacterisation(t *testing.T) {
	opts, _ := writeSmallGraph(t)

	cases := []struct {
		name       string
		failAt     int
		dst        any
		wantErr    string
		wantOpens  int
		wantClosed int
	}{
		{"nil destination", 0, nil, "marshaller: unmarshal(graph): dst cannot be nil: <nil>", 0, 0},
		{"node storage fails to open", 1, &StoredGraph{}, "marshaller: unmarshal(graph): failed to open node storage: boom: boom", 1, 0},
		{"edge storage fails to open", 2, &StoredGraph{}, "marshaller: unmarshal(graph): failed to open edge storage: boom: boom", 2, 1},
		{"data storage fails to open", 3, &StoredGraph{}, "marshaller: unmarshal(graph): failed to open data storage: boom: boom", 3, 2},
		{"unsupported destination", 0, new(int), "marshaller: unmarshal(graph): unsupported destination type: <nil>", 3, 3},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			var opens, closed int
			u, err := NewUnmarshaller(countingFactory(NewFileMap(), c.failAt, &opens, &closed), opts...)
			require.NoError(t, err)
			err = u.Unmarshal(nil, c.dst)
			require.Error(t, err)
			assert.Equal(t, c.wantErr, err.Error())
			assert.Equal(t, c.wantOpens, opens, "storages opened")
			assert.Equal(t, c.wantClosed, closed, "storages closed")
		})
	}
}

// A node file that is not a graph file fails at the header, naming the node file; the edge file likewise; both
// release all three storages.
func TestUnmarshalHeaderErrorsCloseEveryStorage(t *testing.T) {
	for _, victim := range []struct{ name, opt string }{{"nodes.graph", "node"}, {"edges.graph", "edge"}} {
		t.Run(victim.opt, func(t *testing.T) {
			opts, dir := writeSmallGraph(t)
			path := filepath.Join(dir, victim.name)
			require.NoError(t, os.WriteFile(path, make([]byte, 128), 0o644))
			var opens, closed int
			u, err := NewUnmarshaller(countingFactory(NewFileMap(), 0, &opens, &closed), opts...)
			require.NoError(t, err)
			err = u.Unmarshal(nil, &StoredGraph{})
			require.Error(t, err)
			assert.Contains(t, err.Error(), "marshaller: unmarshal(graph): failed to read "+victim.opt+" header: invalid "+victim.opt+" file magic: expected ")
			assert.Equal(t, 3, opens, "storages opened")
			assert.Equal(t, 3, closed, "storages closed")
		})
	}
}

// The destination decides what is built from the stored graph; a graph written without the metadata a destination
// needs is refused with that destination's error, after which the stored graph (so the three storages) is closed.
func TestUnmarshalDestinationErrors(t *testing.T) {
	opts, _ := writeSmallGraph(t)
	for _, c := range []struct {
		name string
		dst  any
		want string
	}{
		{"tree", &StoredTree{}, "marshaller: unmarshal(graph): tree metadata missing: tree metadata missing"},
		{"decision tree", &StoredDecisionTree{}, "marshaller: unmarshal(graph): decision tree metadata missing: decision tree metadata missing"},
		{"expression graph", &StoredExpressionGraph{}, "marshaller: unmarshal(graph): expression metadata missing: expression metadata missing"},
	} {
		t.Run(c.name, func(t *testing.T) {
			var opens, closed int
			u, err := NewUnmarshaller(countingFactory(NewFileMap(), 0, &opens, &closed), opts...)
			require.NoError(t, err)
			err = u.Unmarshal(nil, c.dst)
			require.Error(t, err)
			assert.Equal(t, c.want, err.Error())
			assert.Equal(t, 3, closed, "storages closed")
		})
	}
}

// A tree written by the marshaller reads back into a *StoredTree, which keeps the storages open until closed.
func TestUnmarshalTreeDestination(t *testing.T) {
	dir := t.TempDir()
	opts := []types.Option{
		WithPath(filepath.Join(dir, "n")), WithEdgesPath(filepath.Join(dir, "e")), WithLabelsPath(filepath.Join(dir, "d")),
	}
	tree := graphlib.NewGenericDecisionTree[string, float32, int, string]("root")
	tree.AddChild(tree.RootIdx(), "leaf")
	mar, err := NewMarshaller(NewFileMap(), opts...)
	require.NoError(t, err)
	require.NoError(t, mar.Marshal(nil, tree))

	var opens, closed int
	u, err := NewUnmarshaller(countingFactory(NewFileMap(), 0, &opens, &closed), opts...)
	require.NoError(t, err)
	var st StoredTree
	require.NoError(t, u.Unmarshal(nil, &st))
	assert.Equal(t, 0, closed, "the storages stay open for the stored tree")
	assert.NotNil(t, st.Root())
	assert.Equal(t, 2, st.GetHeight(), "the root and its one child")
	require.NoError(t, st.Close())
	assert.Equal(t, 3, closed)
}
