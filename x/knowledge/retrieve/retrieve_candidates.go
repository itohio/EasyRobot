// Candidate generation: lexical and exact (id, symbol, file name) hits and their fusion.

package retrieve

import (
	"cmp"
	"fmt"
	"slices"
	"strings"

	"github.com/itohio/EasyRobot/x/knowledge"
	"github.com/itohio/EasyRobot/x/knowledge/token"
)

// lexical adds the store's BM25 hits, scored relative to the best hit
// (rank 1 = 1.0) so score gaps survive, unlike rank fusion which maps
// rank 1 and rank 10 to 1/61 and 1/70.
func (x *run) lexical() error {
	if len(x.terms) == 0 {
		return nil
	}
	hits, err := x.r.store.SearchLex(x.ctx, knowledge.LexQuery{Terms: x.terms}, x.r.candidates, x.f)
	if err != nil {
		return fmt.Errorf("retrieve: lexical search: %w", err)
	}
	if len(hits) == 0 {
		return nil
	}
	top := hits[0].Score
	for i, h := range hits {
		score := 1 / float64(i+1) // stores without positive scores: rank only
		if top > 0 {
			score = max(h.Score, 0) / top
		}
		x.addChunk(h.Chunk, h.Doc, score, slices.Clone(h.Matched))
		if c := x.cand(h.Doc); c.bm25Rank == 0 {
			c.bm25Rank = i + 1
		}
	}
	return nil
}

// exactHit is a document named directly by the query.
type exactHit struct {
	doc    knowledge.DocID
	reason string
	symbol string // set for symbol hits: the chunk declaring it is preferred
}

// exact resolves ids (Resolve(IDNode)), identifier-looking words
// (Resolve(SymNode); a bare name such as "ClientPermissions" is also tried as
// "<pkg>.ClientPermissions" for the packages of the top lexical Go hits) and
// words equal to a document's base file name. Docs failing the filter or
// listed in Near are dropped.
func (x *run) exact() error {
	var found []exactHit
	for _, id := range token.IDs(x.q.Text) {
		if _, err := x.resolveExact(&found, knowledge.IDNode(id), "exact id "+id, ""); err != nil {
			return err
		}
	}
	words := queryWords(x.q.Text)
	if err := x.exactSymbols(&found, words); err != nil {
		return err
	}
	for _, w := range words {
		if strings.Contains(w, ".") {
			for _, id := range x.cat.byBase[strings.ToLower(w)] {
				found = append(found, exactHit{doc: id, reason: "file name " + w})
			}
		}
	}
	return x.admitExact(found)
}

// resolveExact resolves node n and, when it names a document, appends it to found with the reason and symbol.
func (x *run) resolveExact(found *[]exactHit, n knowledge.NodeID, reason, sym string) (bool, error) {
	id, ok, err := x.r.store.Resolve(x.ctx, n)
	if err != nil {
		return false, fmt.Errorf("retrieve: resolve %s: %w", n, err)
	}
	if ok {
		*found = append(*found, exactHit{doc: id, reason: reason, symbol: sym})
	}
	return ok, nil
}

// exactSymbols resolves the identifier-like words as symbols; a mixed-case word that does not resolve is tried
// qualified by the packages of the top lexical Go hits, until one resolves.
func (x *run) exactSymbols(found *[]exactHit, words []string) error {
	var pkgs []string // lazily: packages of the top lexical Go hits
	for _, w := range words {
		if !identLike(w) {
			continue
		}
		ok, err := x.resolveExact(found, knowledge.SymNode(w), "defines "+w, w)
		if err != nil {
			return err
		}
		// Only mixed-case names (ClientPermissions) are package-qualified:
		// acronyms (NATS, LD06) are usually prose, and qualifying them with
		// whatever packages matched lexically invents exact hits.
		if ok || strings.Contains(w, ".") || !mixedCase(w) {
			continue
		}
		if pkgs == nil {
			if pkgs, err = x.lexicalPackages(); err != nil {
				return err
			}
		}
		for _, p := range pkgs {
			sym := p + "." + w
			if ok, err := x.resolveExact(found, knowledge.SymNode(sym), "defines "+sym, sym); err != nil {
				return err
			} else if ok {
				break
			}
		}
	}
	return nil
}

// admitExact makes candidates of the exact hits that pass the filter and are not in Near, with each reason once, and
// adds the chunk the first hit of a document contributes.
func (x *run) admitExact(found []exactHit) error {
	for _, e := range found {
		if x.near[e.doc] {
			continue
		}
		ok, err := x.admit(e.doc)
		if err != nil {
			return err
		}
		if !ok {
			continue
		}
		c := x.cand(e.doc)
		if len(c.exact) > 0 {
			if !slices.Contains(c.exact, e.reason) {
				c.exact = append(c.exact, e.reason)
			}
			continue
		}
		c.exact = append(c.exact, e.reason)
		chunk, ok, err := x.exactChunk(c, e.symbol)
		if err != nil {
			return err
		}
		if ok {
			x.addChunk(chunk, e.doc, 1, nil) // as good as the top lexical chunk
		}
	}
	return nil
}

// exactChunk picks the chunk an exact doc contributes: the chunk declaring
// the symbol, else its best lexical chunk, else its first chunk.
func (x *run) exactChunk(c *cand, symbol string) (knowledge.ChunkID, bool, error) {
	if symbol == "" && len(c.chunks) > 0 {
		return c.chunks[0].id, true, nil
	}
	cs, err := x.docChunks(c.id)
	if err != nil {
		return knowledge.ChunkID{}, false, err
	}
	for _, ch := range cs {
		if symbol != "" && ch.Symbol == symbol {
			return ch.ID, true, nil
		}
	}
	if len(c.chunks) > 0 {
		return c.chunks[0].id, true, nil
	}
	if len(cs) > 0 {
		return cs[0].ID, true, nil
	}
	return knowledge.ChunkID{}, false, nil
}

// lexicalPackages returns the distinct Go packages (Props["package"]) of
// the top symbolPackageDocs lexical candidates, in lexical rank order.
func (x *run) lexicalPackages() ([]string, error) {
	ranked := make([]*cand, 0, len(x.cands))
	for _, c := range x.cands {
		if c.bm25Rank > 0 {
			ranked = append(ranked, c)
		}
	}
	slices.SortFunc(ranked, func(a, b *cand) int { return cmp.Compare(a.bm25Rank, b.bm25Rank) })
	pkgs := []string{}
	for _, c := range ranked[:min(len(ranked), symbolPackageDocs)] {
		d, ok, err := x.getDoc(c.id)
		if err != nil {
			return nil, err
		}
		if p := d.Props["package"]; ok && p != "" && !slices.Contains(pkgs, p) {
			pkgs = append(pkgs, p)
		}
	}
	return pkgs, nil
}

// fuse orders each candidate's chunks and computes its fused doc score.
func (x *run) fuse() {
	for _, c := range x.cands {
		slices.SortFunc(c.chunks, func(a, b *fusedChunk) int {
			return cmp.Or(cmp.Compare(b.score, a.score), cmp.Compare(a.seq, b.seq))
		})
		if len(c.chunks) > 0 {
			c.fused = c.chunks[0].score
		}
		if len(c.chunks) > 1 {
			c.fused += secondChunkWeight * c.chunks[1].score
		}
	}
}
