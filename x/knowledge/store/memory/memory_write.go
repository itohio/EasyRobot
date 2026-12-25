// Document writes: PutDoc, DeleteDoc, MoveDoc and TouchDoc.

package memory

import (
	"cmp"
	"context"
	"fmt"
	"slices"
	"time"

	"github.com/itohio/EasyRobot/x/knowledge"
	"github.com/itohio/EasyRobot/x/knowledge/internal/storeutil"
)

// PutDoc replaces the document, all its chunks and all edges it asserts.
func (s *Store) PutDoc(ctx context.Context, in knowledge.DocUpdate) error {
	u, err := storeutil.Normalize(in)
	if err != nil {
		return fmt.Errorf("memory: put %q: %w", in.Doc.ID, err)
	}
	if err := s.lock(ctx); err != nil {
		return err
	}
	defer s.mu.Unlock()
	id := u.Doc.ID
	for _, c := range u.Chunks {
		if r, ok := s.chunks[c.ID]; ok && r.chunk.Doc != id {
			return fmt.Errorf("memory: put %q: chunk id %s already belongs to %q", id, c.ID, r.chunk.Doc)
		}
	}
	s.removeDoc(id)
	slices.SortFunc(u.Chunks, func(a, b knowledge.Chunk) int {
		if c := cmp.Compare(a.Ord, b.Ord); c != 0 {
			return c
		}
		return slices.Compare(a.ID[:], b.ID[:])
	})
	rec := &docRec{doc: u.Doc, chunks: make([]knowledge.ChunkID, len(u.Chunks))}
	for i, c := range u.Chunks {
		s.indexChunk(c)
		rec.chunks[i] = c.ID
	}
	s.docs[id] = rec
	for _, e := range u.Edges {
		s.addEdge(edgeKey{e.From, e.To, e.Kind, e.Source}, e.Weight)
	}
	s.gen++
	return nil
}

// DeleteDoc removes the document, its chunks and the edges it asserts;
// edges other documents assert towards it stay. Deleting an unknown
// document is a successful no-op write.
func (s *Store) DeleteDoc(ctx context.Context, id knowledge.DocID) error {
	if err := s.lock(ctx); err != nil {
		return err
	}
	defer s.mu.Unlock()
	s.removeDoc(id)
	s.gen++
	return nil
}

// MoveDoc re-keys document from as to.ID and stores the catalog entry to.
// Chunks move with it and their ids are re-derived from (to.ID, Ord, Text);
// the path field is re-indexed; edges it asserts change Source; every edge
// endpoint doc:from becomes doc:to.ID. A document already stored at to.ID
// is replaced. Edges that collide after re-keying merge, keeping the
// highest weight. If two re-keyed chunk ids coincide, or one equals a chunk
// id of a third document, MoveDoc fails and the store is unchanged.
func (s *Store) MoveDoc(ctx context.Context, from knowledge.DocID, to knowledge.Doc) error {
	if to.ID == "" {
		return fmt.Errorf("memory: move %q: empty target id", from)
	}
	if err := s.lock(ctx); err != nil {
		return err
	}
	defer s.mu.Unlock()
	rec, ok := s.docs[from]
	if !ok {
		return fmt.Errorf("memory: move %q: %w", from, storeutil.ErrNotFound)
	}
	to = storeutil.CloneDoc(to)
	if to.ID == from {
		rec.doc = to
		s.gen++
		return nil
	}
	newIDs, err := s.rekeyedChunkIDs(rec, from, to.ID)
	if err != nil {
		return err
	}
	if _, exists := s.docs[to.ID]; exists {
		s.removeDoc(to.ID)
	}
	s.rekeyChunks(rec, to.ID, newIDs)
	s.rekeyEdges(from, to.ID)

	delete(s.docs, from)
	rec.doc = to
	s.docs[to.ID] = rec
	s.gen++
	return nil
}

// rekeyedChunkIDs returns the new id of each chunk of rec when from becomes
// to. It fails, changing nothing, if two chunks get the same id or one gets
// the id of a chunk of a third document.
func (s *Store) rekeyedChunkIDs(rec *docRec, from, to knowledge.DocID) ([]knowledge.ChunkID, error) {
	newIDs := make([]knowledge.ChunkID, len(rec.chunks))
	seen := make(map[knowledge.ChunkID]bool, len(rec.chunks))
	for i, id := range rec.chunks {
		c := s.chunks[id].chunk
		nid := knowledge.NewChunkID(to, c.Ord, c.Text)
		if seen[nid] {
			return nil, fmt.Errorf("memory: move %q to %q: chunks at ord %d re-key to the same id %s", from, to, c.Ord, nid)
		}
		seen[nid] = true
		if o, ok := s.chunks[nid]; ok && o.chunk.Doc != from && o.chunk.Doc != to {
			return nil, fmt.Errorf("memory: move %q to %q: chunk %d re-keys to id %s of %q", from, to, c.Ord, nid, o.chunk.Doc)
		}
		newIDs[i] = nid
	}
	return newIDs, nil
}

// rekeyChunks re-indexes the chunks of rec under document to, with the ids
// from rekeyedChunkIDs.
func (s *Store) rekeyChunks(rec *docRec, to knowledge.DocID, newIDs []knowledge.ChunkID) {
	// Unindex all first: a new id may equal another moved chunk's old id.
	old := make([]knowledge.Chunk, len(rec.chunks))
	for i, id := range rec.chunks {
		r := s.chunks[id]
		old[i] = r.chunk
		s.unindexChunk(r)
	}
	for i, c := range old {
		s.indexChunk(storeutil.RekeyChunk(c, to))
		rec.chunks[i] = newIDs[i]
	}
}

// rekeyEdges moves the edges asserted by from, and every edge ending at doc
// from, to document to. Edges that collide after the move merge.
func (s *Store) rekeyEdges(from, to knowledge.DocID) {
	oldNode, newNode := knowledge.DocNode(from), knowledge.DocNode(to)
	moved := map[edgeKey]float32{}
	for _, set := range []keySet{s.bySource[from], s.out[oldNode], s.in[oldNode]} {
		for k := range set {
			moved[k] = s.edges[k]
		}
	}
	for k := range moved {
		s.removeEdge(k)
	}
	for k, w := range moved {
		if k.source == from {
			k.source = to
		}
		k.from = storeutil.RekeyNode(k.from, oldNode, newNode)
		k.to = storeutil.RekeyNode(k.to, oldNode, newNode)
		s.addEdge(k, w)
	}
}

// TouchDoc records a new mtime for an unchanged document.
func (s *Store) TouchDoc(ctx context.Context, id knowledge.DocID, mtime time.Time) error {
	if err := s.lock(ctx); err != nil {
		return err
	}
	defer s.mu.Unlock()
	rec, ok := s.docs[id]
	if !ok {
		return fmt.Errorf("memory: touch %q: %w", id, storeutil.ErrNotFound)
	}
	rec.doc.MTime = mtime
	s.gen++
	return nil
}
