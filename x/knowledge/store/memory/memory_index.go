// The in-memory indexes: removing documents, indexing chunks and edge bookkeeping.

package memory

import (
	"github.com/itohio/EasyRobot/x/knowledge"
	"github.com/itohio/EasyRobot/x/knowledge/internal/storeutil"
	"github.com/itohio/EasyRobot/x/knowledge/token"
)

func (s *Store) removeDoc(id knowledge.DocID) {
	rec, ok := s.docs[id]
	if !ok {
		return
	}
	for _, cid := range rec.chunks {
		s.unindexChunk(s.chunks[cid])
	}
	for k := range s.bySource[id] {
		s.removeEdge(k)
	}
	delete(s.docs, id)
}

func (s *Store) indexChunk(c knowledge.Chunk) {
	r := &chunkRec{chunk: c}
	tfs := map[string]termFreq{}
	for fi, text := range storeutil.FieldTexts(c) {
		toks := token.Tokens(text)
		r.lens[fi] = int32(len(toks))
		for _, t := range toks {
			tf := tfs[t]
			tf[fi]++
			tfs[t] = tf
		}
		s.totalLen += int64(len(toks))
	}
	r.terms = make([]string, 0, len(tfs))
	for t, tf := range tfs {
		post := s.postings[t]
		if post == nil {
			post = map[knowledge.ChunkID]termFreq{}
			s.postings[t] = post
		}
		post[c.ID] = tf
		r.terms = append(r.terms, t)
	}
	s.chunks[c.ID] = r
}

func (s *Store) unindexChunk(r *chunkRec) {
	id := r.chunk.ID
	for _, t := range r.terms {
		post := s.postings[t]
		delete(post, id)
		if len(post) == 0 {
			delete(s.postings, t)
		}
	}
	for _, l := range r.lens {
		s.totalLen -= int64(l)
	}
	delete(s.chunks, id)
}

func addKey[K comparable](m map[K]keySet, at K, k edgeKey) {
	set := m[at]
	if set == nil {
		set = keySet{}
		m[at] = set
	}
	set[k] = struct{}{}
}

func delKey[K comparable](m map[K]keySet, at K, k edgeKey) {
	set := m[at]
	delete(set, k)
	if len(set) == 0 {
		delete(m, at)
	}
}

func (s *Store) addEdge(k edgeKey, w float32) {
	if old, ok := s.edges[k]; ok {
		s.edges[k] = max(old, w)
		return
	}
	s.edges[k] = w
	addKey(s.out, k.from, k)
	addKey(s.in, k.to, k)
	addKey(s.bySource, k.source, k)
}

func (s *Store) removeEdge(k edgeKey) {
	if _, ok := s.edges[k]; !ok {
		return
	}
	delete(s.edges, k)
	delKey(s.out, k.from, k)
	delKey(s.in, k.to, k)
	delKey(s.bySource, k.source, k)
}
