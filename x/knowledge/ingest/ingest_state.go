// Per-Sync bookkeeping: the syncState, its pending marker, missing-link and move tracking, and the final commit.

package ingest

import (
	"cmp"
	"context"
	"fmt"
	"maps"
	"path"
	"slices"
	"strings"

	"github.com/itohio/EasyRobot/x/knowledge"
)

// outcome is what the main pass did with a walked document.
type outcome uint8

const (
	outNone outcome = iota
	outUnchanged
	outTouched
	outWritten // added, changed, moved, or failed
)

// markPending puts the incomplete-sync marker before this Sync's first add,
// move or delete commits (a marker left by an earlier Sync stays).
func (s *syncState) markPending(ctx context.Context) {
	if s.pending || s.marked {
		return
	}
	s.marked = true
	if err := s.ing.store.PutDoc(ctx, knowledge.DocUpdate{Doc: s.marker}); err != nil {
		s.rep.Errors = append(s.rep.Errors, fmt.Errorf("ingest: put sync marker: %w", err))
		return
	}
	s.pending = true
}

// clearPending deletes the marker once the relink pass has ended without
// errors (beyond the first errsBefore in the report).
func (s *syncState) clearPending(ctx context.Context, errsBefore int) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if !s.pending || len(s.rep.Errors) > errsBefore {
		return nil
	}
	if err := s.ing.store.DeleteDoc(ctx, s.marker.ID); err != nil {
		s.rep.Errors = append(s.rep.Errors, fmt.Errorf("ingest: delete sync marker: %w", err))
		return nil
	}
	s.pending = false
	return nil
}

// written records a document committed in this Sync.
type written struct {
	hash   [32]byte
	unsure int // missing + fallback-resolved links
}

func (s *syncState) addMissing(id knowledge.DocID) {
	if s.missing[id] {
		return
	}
	s.missing[id] = true
	h := s.catalog[id].Hash
	s.byHash[h] = append(s.byHash[h], id)
}

// takeMove returns a missing document with hash h, preferring the same
// base name as rel, then lexical order, and consumes it. With sameBase
// only missing documents with rel's base name qualify.
func (s *syncState) takeMove(h [32]byte, rel string, sameBase bool) (knowledge.DocID, bool) {
	var (
		pick  knowledge.DocID
		found bool
	)
	base := path.Base(rel)
	for _, id := range s.byHash[h] {
		if !s.missing[id] || (sameBase && path.Base(string(id)) != base) {
			continue
		}
		if !found || cmp.Or(boolCmp(path.Base(string(id)) == base, path.Base(string(pick)) == base), strings.Compare(string(id), string(pick))) < 0 {
			pick, found = id, true
		}
	}
	if found {
		delete(s.missing, pick)
	}
	return pick, found
}

// namesakeLinkers adds to linkers the sources of LinksTo edges into
// documents (or moved documents' former names) sharing a base name with a
// document added or moved in this Sync.
func (s *syncState) namesakeLinkers(ctx context.Context, linkers map[knowledge.DocID]bool) error {
	seeds := make(map[knowledge.NodeID]bool)
	for _, a := range s.arrived {
		base := strings.ToLower(path.Base(a.rel))
		for _, key := range []string{base, strings.TrimSuffix(base, path.Ext(base))} {
			for _, e := range slices.Concat(s.res.byName[key], s.res.aliasByName[key]) {
				if e.id != a.id {
					seeds[knowledge.DocNode(e.id)] = true
				}
			}
		}
	}
	if len(seeds) == 0 {
		return ctx.Err()
	}
	in, err := s.ing.store.Neighbors(ctx, slices.Sorted(maps.Keys(seeds)), []knowledge.EdgeKind{knowledge.LinksTo}, knowledge.In, 0)
	if err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		s.rep.Errors = append(s.rep.Errors, fmt.Errorf("ingest: links into namesakes: %w", err))
		return nil
	}
	for _, e := range in {
		linkers[e.Source] = true
	}
	return nil
}

// relOf returns the root-relative path of a DocID of this source.
func (s *syncState) relOf(id knowledge.DocID) string {
	if s.ing.scope == "" {
		return string(id)
	}
	return strings.TrimPrefix(string(id), s.ing.scope+"/")
}

func (s *syncState) hasMissing(h [32]byte) bool {
	for _, id := range s.byHash[h] {
		if s.missing[id] {
			return true
		}
	}
	return false
}

// settleMoves matches deferred new documents to missing documents with the
// same hash, independent of worker timing: first new documents (by rel)
// that have a missing twin with the same base name, then the rest (by rel)
// against the lexically first remaining twin. Unmatched ones are added.
func (s *syncState) settleMoves(ctx context.Context) error {
	slices.SortFunc(s.deferred, func(a, b result) int { return strings.Compare(a.job.e.rel, b.job.e.rel) })
	var rest []result
	for _, r := range s.deferred {
		if err := ctx.Err(); err != nil {
			return err
		}
		if old, ok := s.takeMove(r.doc.Hash, r.job.e.rel, true); ok {
			s.move(ctx, r, old)
			continue
		}
		rest = append(rest, r)
	}
	for _, r := range rest {
		if err := ctx.Err(); err != nil {
			return err
		}
		if old, ok := s.takeMove(r.doc.Hash, r.job.e.rel, false); ok {
			s.move(ctx, r, old)
			continue
		}
		s.markPending(ctx)
		if s.put(ctx, r) {
			s.rep.Added++
			s.arrived = append(s.arrived, r.job.e)
		}
	}
	s.deferred = nil
	return nil
}

// move re-keys missing document old to the new document of r, then
// re-chunks it at its new location.
func (s *syncState) move(ctx context.Context, r result, old knowledge.DocID) {
	id := r.doc.ID
	// Remember the former path so links written against it keep resolving.
	rel := r.job.e.rel
	mf := append(slices.Clone(s.movedFrom[old]), s.relOf(old))
	mf = slices.DeleteFunc(mf, func(p string) bool { return p == rel })
	slices.Sort(mf)
	mf = slices.Compact(mf)
	s.moves[id] = mf
	r.doc.Props = setProp(r.doc.Props, PropMovedFrom, strings.Join(mf, "\n"))
	// Re-key the old document (and edges pointing at it), marked stale so a
	// failed re-chunk below is redone by the next Sync.
	staged := r.doc
	staged.Props = setProp(maps.Clone(r.doc.Props), propStale, "1")
	s.markPending(ctx)
	if err := s.ing.store.MoveDoc(ctx, old, staged); err != nil {
		// old stays consumed: it remains catalogued and the next Sync retries.
		s.rep.Errors = append(s.rep.Errors, fmt.Errorf("ingest: move %s to %s: %w", old, id, err))
		return
	}
	s.rep.Moved++
	s.arrived = append(s.arrived, r.job.e)
	s.put(ctx, r) // re-chunk so relative links resolve from the new location
}

// finish deletes unmatched missing documents and re-resolves documents
// whose links may now point elsewhere: after adds, moves or deletes, or
// every document when an earlier Sync left its marker. The marker is then
// deleted unless the pass was cut short or reported errors.
func (s *syncState) finish(ctx context.Context, entries []entry) error {
	if len(s.missing) > 0 {
		s.markPending(ctx)
	}
	errs := len(s.rep.Errors)
	linkers := make(map[knowledge.DocID]bool)
	for _, id := range slices.Sorted(maps.Keys(s.missing)) {
		if err := ctx.Err(); err != nil {
			return err
		}
		in, err := s.ing.store.Neighbors(ctx, []knowledge.NodeID{knowledge.DocNode(id)}, []knowledge.EdgeKind{knowledge.LinksTo}, knowledge.In, 0)
		if err != nil {
			s.rep.Errors = append(s.rep.Errors, fmt.Errorf("ingest: inbound links of %s: %w", id, err))
		}
		for _, e := range in {
			linkers[e.Source] = true
		}
		if err := s.ing.store.DeleteDoc(ctx, id); err != nil {
			s.rep.Errors = append(s.rep.Errors, fmt.Errorf("ingest: delete %s: %w", id, err))
			continue
		}
		s.rep.Deleted++
	}
	if s.rep.Added+s.rep.Moved+s.rep.Deleted == 0 && !s.fullRelink {
		return s.clearPending(ctx, errs)
	}
	if len(s.moves) > 0 {
		maps.Copy(s.movedFrom, s.moves)
		s.res = newResolver(entries, s.movedFrom, s.ing.accepts)
	}
	// Documents linking to a namesake of an arrived document may now
	// resolve to it instead (better scope, fewer segments, a real file
	// replacing an alias).
	if err := s.namesakeLinkers(ctx, linkers); err != nil {
		return err
	}
	var jobs []job
	for k := range entries {
		e := &entries[k]
		var again bool
		switch s.outcome[e.id] {
		case outUnchanged, outTouched:
			again = s.fullRelink || linkers[e.id] || unsureLinks(s.catalog[e.id]) > 0
		case outWritten:
			// Written before this Sync's moves were known as aliases.
			again = s.rep.Moved > 0 && s.written[e.id].unsure > 0
		}
		if again {
			jobs = append(jobs, job{e: e, force: true})
		}
	}
	if err := s.run(ctx, jobs); err != nil {
		return err
	}
	return s.clearPending(ctx, errs)
}
