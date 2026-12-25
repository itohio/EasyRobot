// Link re-resolution after a document changes: unsure links and their targets.

package ingest

import (
	"cmp"
	"context"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/itohio/EasyRobot/x/knowledge"
)

// unsureLinks counts the links of d that a new or moved document may
// resolve better: missing ones and base-name fallbacks.
func unsureLinks(d knowledge.Doc) int {
	m, _ := strconv.Atoi(d.Props[PropMissing])
	f, _ := strconv.Atoi(d.Props[PropFuzzy])
	return m + f
}

// reresolve writes a re-chunked document only when its LinksTo targets
// differ from the stored ones (or its content changed under an unchanged
// stat). A document that was Unchanged/Touched is then counted as Changed
// instead.
func (s *syncState) reresolve(ctx context.Context, r result) {
	id := r.doc.ID
	hash := s.catalog[id].Hash
	if w, ok := s.written[id]; ok {
		hash = w.hash
	}
	if hash == r.doc.Hash {
		stored, err := s.ing.store.Neighbors(ctx, []knowledge.NodeID{knowledge.DocNode(id)}, []knowledge.EdgeKind{knowledge.LinksTo}, knowledge.Out, 0)
		if err != nil {
			s.rep.Errors = append(s.rep.Errors, fmt.Errorf("ingest: links of %s: %w", id, err))
			return
		}
		if slices.Equal(linkTargets(stored, id), linkTargets(r.edges, id)) {
			return
		}
	}
	if !s.put(ctx, r) {
		return
	}
	switch s.outcome[id] {
	case outUnchanged:
		s.rep.Unchanged--
		s.rep.Changed++
	case outTouched:
		s.rep.Touched--
		s.rep.Changed++
	}
	s.outcome[id] = outWritten
}

// linkTarget is one LinksTo edge reduced to what re-resolution compares.
type linkTarget struct {
	to     knowledge.NodeID
	weight float32
}

// linkTargets returns the sorted, unique targets (with weights) of LinksTo
// edges asserted by id.
func linkTargets(es []knowledge.Edge, id knowledge.DocID) []linkTarget {
	self := knowledge.DocNode(id)
	var out []linkTarget
	for _, e := range es {
		if e.Kind == knowledge.LinksTo && e.Source == id && e.From == self {
			out = append(out, linkTarget{e.To, e.Weight})
		}
	}
	slices.SortFunc(out, func(a, b linkTarget) int {
		return cmp.Or(strings.Compare(string(a.to), string(b.to)), cmp.Compare(a.weight, b.weight))
	})
	return slices.Compact(out)
}
