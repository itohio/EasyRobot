// Catalog reads: documents, listing, generation and chunks.

package memory

import (
	"cmp"
	"context"
	"iter"
	"slices"

	"github.com/itohio/EasyRobot/x/knowledge"
	"github.com/itohio/EasyRobot/x/knowledge/internal/storeutil"
)

// GetDoc returns the catalog entry of id.
func (s *Store) GetDoc(ctx context.Context, id knowledge.DocID) (knowledge.Doc, bool, error) {
	if err := s.rlock(ctx); err != nil {
		return knowledge.Doc{}, false, err
	}
	defer s.mu.RUnlock()
	r, ok := s.docs[id]
	if !ok {
		return knowledge.Doc{}, false, nil
	}
	return storeutil.CloneDoc(r.doc), true, nil
}

// ListDocs yields a snapshot of all documents sorted by ID. The lock is
// not held while yielding, so the loop body may call the store.
func (s *Store) ListDocs(ctx context.Context) iter.Seq2[knowledge.Doc, error] {
	return func(yield func(knowledge.Doc, error) bool) {
		if err := s.rlock(ctx); err != nil {
			yield(knowledge.Doc{}, err)
			return
		}
		docs := make([]knowledge.Doc, 0, len(s.docs))
		for _, r := range s.docs {
			docs = append(docs, storeutil.CloneDoc(r.doc))
		}
		s.mu.RUnlock()
		slices.SortFunc(docs, func(a, b knowledge.Doc) int { return cmp.Compare(a.ID, b.ID) })
		for _, d := range docs {
			if !yield(d, nil) {
				return
			}
		}
	}
}

// Generation returns the number of committed writes since New.
func (s *Store) Generation(ctx context.Context) (uint64, error) {
	if err := s.rlock(ctx); err != nil {
		return 0, err
	}
	defer s.mu.RUnlock()
	return s.gen, nil
}

// GetChunk returns the chunk with id.
func (s *Store) GetChunk(ctx context.Context, id knowledge.ChunkID) (knowledge.Chunk, bool, error) {
	if err := s.rlock(ctx); err != nil {
		return knowledge.Chunk{}, false, err
	}
	defer s.mu.RUnlock()
	r, ok := s.chunks[id]
	if !ok {
		return knowledge.Chunk{}, false, nil
	}
	return storeutil.CloneChunk(r.chunk), true, nil
}

// DocChunks returns the chunks of doc ordered by Ord.
func (s *Store) DocChunks(ctx context.Context, doc knowledge.DocID) ([]knowledge.Chunk, error) {
	if err := s.rlock(ctx); err != nil {
		return nil, err
	}
	defer s.mu.RUnlock()
	r, ok := s.docs[doc]
	if !ok {
		return nil, nil
	}
	out := make([]knowledge.Chunk, len(r.chunks))
	for i, id := range r.chunks {
		out[i] = storeutil.CloneChunk(s.chunks[id].chunk)
	}
	return out, nil
}
