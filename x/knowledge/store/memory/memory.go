// Package memory is an in-process knowledge.Store: an inverted index per
// lexical field scored with BM25 exactly like SQLite FTS5, typed adjacency maps with a per-source
// edge index, and a catalog map, all behind one RWMutex. Nothing persists;
// the index is rebuilt from the source files on start.
package memory

import (
	"context"
	"sync"

	"github.com/itohio/EasyRobot/x/knowledge"
	"github.com/itohio/EasyRobot/x/knowledge/internal/storeutil"
)

// BM25 parameters.
const (
	k1 = 1.2
	b  = 0.75
)

const numFields = storeutil.NumFields

// termFreq holds the frequency of one term in each lexical field.
type termFreq [numFields]int32

type docRec struct {
	doc    knowledge.Doc
	chunks []knowledge.ChunkID // ordered by Ord, then ID
}

type chunkRec struct {
	chunk knowledge.Chunk
	lens  [numFields]int32 // token count per field
	terms []string         // unique terms, to unindex
}

type edgeKey struct {
	from, to knowledge.NodeID
	kind     knowledge.EdgeKind
	source   knowledge.DocID
}

func (k edgeKey) edge(w float32) knowledge.Edge {
	return knowledge.Edge{From: k.from, To: k.to, Kind: k.kind, Weight: w, Source: k.source}
}

type keySet = map[edgeKey]struct{}

// Store is an in-memory knowledge.Store. It is safe for concurrent use;
// writers are serialised and readers never observe a partial write.
type Store struct {
	mu     sync.RWMutex
	closed bool
	gen    uint64

	docs   map[knowledge.DocID]*docRec
	chunks map[knowledge.ChunkID]*chunkRec

	postings map[string]map[knowledge.ChunkID]termFreq
	totalLen int64 // tokens over all fields of all chunks

	edges    map[edgeKey]float32
	out      map[knowledge.NodeID]keySet
	in       map[knowledge.NodeID]keySet
	bySource map[knowledge.DocID]keySet
}

var _ knowledge.Store = (*Store)(nil)

// New returns an empty store.
func New() *Store {
	return &Store{
		docs:     map[knowledge.DocID]*docRec{},
		chunks:   map[knowledge.ChunkID]*chunkRec{},
		postings: map[string]map[knowledge.ChunkID]termFreq{},
		edges:    map[edgeKey]float32{},
		out:      map[knowledge.NodeID]keySet{},
		in:       map[knowledge.NodeID]keySet{},
		bySource: map[knowledge.DocID]keySet{},
	}
}

// Close releases the index. Further calls return knowledge.ErrClosed;
// closing twice is harmless.
func (s *Store) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil
	}
	s.closed = true
	s.docs, s.chunks, s.postings, s.edges = nil, nil, nil, nil
	s.out, s.in, s.bySource = nil, nil, nil
	return nil
}

func (s *Store) rlock(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	s.mu.RLock()
	if s.closed {
		s.mu.RUnlock()
		return knowledge.ErrClosed
	}
	return nil
}

func (s *Store) lock(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return knowledge.ErrClosed
	}
	return nil
}

// --- Catalog ---

// --- LexicalIndex ---

// --- GraphStore ---

// --- Writer ---

// --- internals; callers hold the write lock ---
