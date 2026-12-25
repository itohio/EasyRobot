// Lexical search and the graph reads: SearchLex, Neighbors, Degree and Resolve.

package memory

import (
	"cmp"
	"context"
	"fmt"
	"math"
	"slices"

	"github.com/itohio/EasyRobot/x/knowledge"
	"github.com/itohio/EasyRobot/x/knowledge/internal/storeutil"
)

type candidate struct {
	chunk knowledge.ChunkID
	doc   knowledge.DocID
	ord   int
	score float64
}

// SearchLex ranks chunks containing any query term (OR semantics) by BM25
// over the fields heading, symbol, path and body, computed exactly like
// SQLite FTS5 bm25() with column weights. Filter f is applied before
// ranking; k <= 0 or a query without valid terms yields no hits. Ties are
// broken by DocID, then Ord.
//
// For the N indexed chunks, query term t and chunk d:
//
//	idf(t)   = ln((N − n(t) + 0.5) / (n(t) + 0.5)), or 1e-6 if that is ≤ 0   n: chunks containing t
//	tf(t,d)  = Σ_f w_f · tf_f(t,d)                    w = heading 3, symbol 3, path 2, body 1
//	L(d)     = tokens of d over all fields; avgL = mean L over all chunks
//	score(d) = Σ_t idf(t) · tf(t,d) · (k1 + 1) / (tf(t,d) + k1 · (1 − b + b · L(d) / avgL))
//
// with k1 = 1.2, b = 0.75.
func (s *Store) SearchLex(ctx context.Context, q knowledge.LexQuery, k int, f knowledge.Filter) ([]knowledge.ChunkHit, error) {
	if err := s.rlock(ctx); err != nil {
		return nil, err
	}
	defer s.mu.RUnlock()
	terms := storeutil.QueryTerms(q.Terms)
	if k <= 0 || len(terms) == 0 {
		return nil, nil
	}

	cands := s.scoreCandidates(terms, f)
	if len(cands) == 0 {
		return nil, nil
	}
	sortCandidates(cands)
	cands = cands[:min(k, len(cands))]
	hits := make([]knowledge.ChunkHit, len(cands))
	for i, c := range cands {
		var m []string
		for _, t := range terms {
			if _, ok := s.postings[t][c.chunk]; ok {
				m = append(m, t)
			}
		}
		hits[i] = knowledge.ChunkHit{Chunk: c.chunk, Doc: c.doc, Score: c.score, Matched: m}
	}
	return hits, nil
}

// scoreCandidates returns the chunks that contain any of terms and pass f, each with its BM25 score summed over the
// terms it contains (in no particular order). The caller holds the read lock.
func (s *Store) scoreCandidates(terms []string, f knowledge.Filter) []candidate {
	n := float64(len(s.chunks))
	avgL := float64(s.totalLen) / n
	pass := map[knowledge.DocID]bool{}
	at := map[knowledge.ChunkID]int{} // index into cands
	var cands []candidate
	for _, t := range terms {
		post := s.postings[t]
		if len(post) == 0 {
			continue
		}
		df := float64(len(post))
		idf := math.Log((n - df + 0.5) / (df + 0.5))
		if idf <= 0 {
			idf = 1e-6 // FTS5 floor
		}
		for id, tf := range post {
			r := s.chunks[id]
			ok, seen := pass[r.chunk.Doc]
			if !seen {
				ok = f.Match(s.docs[r.chunk.Doc].doc)
				pass[r.chunk.Doc] = ok
			}
			if !ok {
				continue
			}
			var x float64
			var rowLen int32
			for fi, c := range tf {
				x += storeutil.Weights[fi] * float64(c)
				rowLen += r.lens[fi]
			}
			i, seen := at[id]
			if !seen {
				i = len(cands)
				at[id] = i
				cands = append(cands, candidate{chunk: id, doc: r.chunk.Doc, ord: r.chunk.Ord})
			}
			cands[i].score += idf * x * (k1 + 1) / (x + k1*(1-b+b*float64(rowLen)/avgL))
		}
	}
	return cands
}

// sortCandidates orders cands by score descending, then DocID, Ord and ChunkID.
func sortCandidates(cands []candidate) {
	slices.SortFunc(cands, func(a, b candidate) int {
		if c := cmp.Compare(b.score, a.score); c != 0 {
			return c
		}
		if c := cmp.Compare(a.doc, b.doc); c != 0 {
			return c
		}
		if c := cmp.Compare(a.ord, b.ord); c != 0 {
			return c
		}
		return slices.Compare(a.chunk[:], b.chunk[:])
	})
}

// Neighbors returns edges touching any seed, of the given kinds (all when
// empty), at most limit per seed (no limit when <= 0). Each seed's edges
// are ordered by Weight desc, then the other endpoint, Kind, Source; seeds
// follow input order and an edge already reported for an earlier seed is
// skipped without counting towards the limit.
func (s *Store) Neighbors(ctx context.Context, from []knowledge.NodeID, kinds []knowledge.EdgeKind, dir knowledge.Direction, limit int) ([]knowledge.Edge, error) {
	if err := s.rlock(ctx); err != nil {
		return nil, err
	}
	defer s.mu.RUnlock()
	if dir != knowledge.Out && dir != knowledge.In && dir != knowledge.Both {
		return nil, fmt.Errorf("memory: neighbors: invalid direction %d", dir)
	}
	var out []knowledge.Edge
	reported := map[edgeKey]struct{}{}
	var buf []knowledge.Edge
	for _, seed := range storeutil.UniqueNodes(from) {
		buf = buf[:0]
		if dir == knowledge.Out || dir == knowledge.Both {
			for k := range s.out[seed] {
				if storeutil.KindIn(kinds, k.kind) {
					buf = append(buf, k.edge(s.edges[k]))
				}
			}
		}
		if dir == knowledge.In || dir == knowledge.Both {
			for k := range s.in[seed] {
				if storeutil.KindIn(kinds, k.kind) && !(dir == knowledge.Both && k.from == seed) {
					buf = append(buf, k.edge(s.edges[k]))
				}
			}
		}
		slices.SortFunc(buf, storeutil.CompareEdges(seed))
		taken := 0
		for _, e := range buf {
			if limit > 0 && taken == limit {
				break
			}
			k := edgeKey{e.From, e.To, e.Kind, e.Source}
			if _, dup := reported[k]; dup {
				continue
			}
			reported[k] = struct{}{}
			out = append(out, e)
			taken++
		}
	}
	return out, nil
}

// Degree counts edges touching n in either direction; a self-loop counts
// once.
func (s *Store) Degree(ctx context.Context, n knowledge.NodeID) (int, error) {
	if err := s.rlock(ctx); err != nil {
		return 0, err
	}
	defer s.mu.RUnlock()
	d := len(s.out[n])
	for k := range s.in[n] {
		if k.from != n {
			d++
		}
	}
	return d, nil
}

// Resolve maps a doc: node to itself when the document is indexed, and any
// other node to the smallest DocID asserting a Defines edge to it.
func (s *Store) Resolve(ctx context.Context, n knowledge.NodeID) (knowledge.DocID, bool, error) {
	if err := s.rlock(ctx); err != nil {
		return "", false, err
	}
	defer s.mu.RUnlock()
	if n.Kind() == knowledge.NodeDoc {
		id := knowledge.DocID(n.Value())
		_, ok := s.docs[id]
		if !ok {
			return "", false, nil
		}
		return id, true, nil
	}
	var best knowledge.DocID
	found := false
	for k := range s.in[n] {
		if k.kind == knowledge.Defines && (!found || k.source < best) {
			best, found = k.source, true
		}
	}
	return best, found, nil
}
