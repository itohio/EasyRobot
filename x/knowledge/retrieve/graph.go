package retrieve

import (
	"cmp"
	"fmt"
	"math"
	"slices"

	"github.com/itohio/EasyRobot/x/knowledge"
)

// seed is a document graph expansion starts from.
type seed struct {
	id    knowledge.DocID
	score float64
}

// proposal is a neighbour reached from one seed, with its reason.
type proposal struct {
	doc    knowledge.DocID
	reason string
	weight float32 // weight of the edge that proposed it
}

// Per-seed edge fetch limits, as multiples of Neighbors: link edges are
// fetched in both directions (so up to four per kept neighbour), id/sym
// hop edges in one.
const (
	linkLimitFactor = 4
	hopLimitFactor  = 2
)

// boosted is a proposal with the graph boost it earns for one seed.
type boosted struct {
	proposal
	boost float64
}

// expansion is the state of one expand call: the seed set and the
// proposals gathered so far, per seed.
type expansion struct {
	x      *run
	isSeed map[knowledge.DocID]bool
	nodes  []knowledge.NodeID // the seeds as doc: nodes, in seed order
	props  map[knowledge.DocID][]proposal
}

// expand boosts graph neighbours of the top fused documents and of
// Query.Near: one hop over LinksTo in both directions, and two hops through
// id:/sym: nodes (seed Mentions X ↔ neighbour Defines X, and vice versa).
// A neighbour gains β · seedScore / log2(2 + Degree(neighbour)); at most
// Neighbors are kept per seed, chosen by edge weight (highest first; links
// before 2-hop on ties). Edge weights pick which neighbours are kept but do
// not scale the boost. pkg: nodes (import ↔ package) are not followed.
func (x *run) expand() error {
	if x.r.beta == 0 || x.r.neighbors <= 0 {
		return nil
	}
	seeds := x.seeds()
	if len(seeds) == 0 {
		return nil
	}
	e := x.newExpansion(seeds)
	if err := e.linkNeighbors(); err != nil {
		return err
	}
	if err := e.identHops(); err != nil {
		return err
	}
	return x.boostNeighbors(seeds, e.props)
}

// newExpansion indexes the seeds for proposal gathering.
func (x *run) newExpansion(seeds []seed) *expansion {
	e := &expansion{
		x:      x,
		isSeed: make(map[knowledge.DocID]bool, len(seeds)),
		nodes:  make([]knowledge.NodeID, len(seeds)),
		props:  map[knowledge.DocID][]proposal{},
	}
	for i, s := range seeds {
		e.isSeed[s.id] = true
		e.nodes[i] = knowledge.DocNode(s.id)
	}
	return e
}

// add proposes to as a neighbour of seed from, ignoring empty, self and
// Near targets and documents already proposed for that seed.
func (e *expansion) add(from, to knowledge.DocID, reason string, weight float32) {
	if to == "" || to == from || e.x.near[to] {
		return
	}
	for _, p := range e.props[from] {
		if p.doc == to {
			return
		}
	}
	e.props[from] = append(e.props[from], proposal{doc: to, reason: reason, weight: weight})
}

// linkNeighbors proposes the documents linked to or from a seed.
func (e *expansion) linkNeighbors() error {
	x := e.x
	links, err := x.r.store.Neighbors(x.ctx, e.nodes, []knowledge.EdgeKind{knowledge.LinksTo}, knowledge.Both, linkLimitFactor*x.r.neighbors)
	if err != nil {
		return fmt.Errorf("retrieve: link neighbours: %w", err)
	}
	for _, l := range links {
		from, to := docOf(l.From), docOf(l.To)
		if e.isSeed[from] {
			e.add(from, to, "linked from "+string(from), l.Weight)
		}
		if e.isSeed[to] {
			e.add(to, from, "links to "+string(to), l.Weight)
		}
	}
	return nil
}

// identHops proposes the documents reached through the id:/sym: nodes the
// seeds mention (those that define them) and define (those that mention them).
func (e *expansion) identHops() error {
	mentioned, defined, err := e.seedIdents()
	if err != nil {
		return err
	}
	if err := e.hop(mentioned, knowledge.Defines, func(id string, s knowledge.DocID) string {
		return "defines " + id + " mentioned in " + string(s)
	}); err != nil {
		return err
	}
	return e.hop(defined, knowledge.Mentions, func(id string, s knowledge.DocID) string {
		return "mentions " + id + " defined in " + string(s)
	})
}

// seedIdents returns the id:/sym: nodes the seeds mention and define, each
// with the seeds doing so.
func (e *expansion) seedIdents() (mentioned, defined map[knowledge.NodeID][]knowledge.DocID, err error) {
	x := e.x
	out, err := x.r.store.Neighbors(x.ctx, e.nodes, []knowledge.EdgeKind{knowledge.Mentions, knowledge.Defines}, knowledge.Out, 0)
	if err != nil {
		return nil, nil, fmt.Errorf("retrieve: seed ids: %w", err)
	}
	mentioned = map[knowledge.NodeID][]knowledge.DocID{} // id/sym → seeds mentioning it
	defined = map[knowledge.NodeID][]knowledge.DocID{}   // id/sym → seeds defining it
	for _, o := range out {
		s := docOf(o.From)
		if !e.isSeed[s] || (o.To.Kind() != knowledge.NodeIdent && o.To.Kind() != knowledge.NodeSym) {
			continue
		}
		switch o.Kind {
		case knowledge.Mentions:
			mentioned[o.To] = appendUnique(mentioned[o.To], s)
		case knowledge.Defines:
			defined[o.To] = appendUnique(defined[o.To], s)
		}
	}
	return mentioned, defined, nil
}

// hop proposes, for each seed in via, the documents with a kind edge into
// the node, worded by why.
func (e *expansion) hop(via map[knowledge.NodeID][]knowledge.DocID, kind knowledge.EdgeKind, why func(id string, seed knowledge.DocID) string) error {
	if len(via) == 0 {
		return nil
	}
	x := e.x
	ns := make([]knowledge.NodeID, 0, len(via))
	for n := range via {
		ns = append(ns, n)
	}
	slices.Sort(ns)
	es, err := x.r.store.Neighbors(x.ctx, ns, []knowledge.EdgeKind{kind}, knowledge.In, hopLimitFactor*x.r.neighbors)
	if err != nil {
		return fmt.Errorf("retrieve: %s neighbours: %w", kind, err)
	}
	for _, h := range es {
		nb := docOf(h.From)
		if nb == "" {
			nb = h.Source
		}
		for _, s := range via[h.To] {
			e.add(s, nb, why(h.To.Value(), s), h.Weight)
		}
	}
	return nil
}

// boostNeighbors applies, seed by seed, the boosts of the proposals kept.
func (x *run) boostNeighbors(seeds []seed, props map[knowledge.DocID][]proposal) error {
	for _, s := range seeds {
		bs, err := x.keepProposals(s, props[s.id])
		if err != nil {
			return err
		}
		for _, b := range bs {
			c := x.cand(b.doc)
			c.boost += b.boost
			if !slices.Contains(c.graphWhy, b.reason) {
				c.graphWhy = append(c.graphWhy, b.reason)
			}
		}
	}
	return nil
}

// keepProposals keeps the first Neighbors admitted proposals of seed s by
// edge weight (links before 2-hop on ties, each in store order), so a hub
// seed costs O(Neighbors) GetDoc/Degree calls, not one per edge.
func (x *run) keepProposals(s seed, ps []proposal) ([]boosted, error) {
	slices.SortStableFunc(ps, func(a, b proposal) int { return cmp.Compare(b.weight, a.weight) })
	var bs []boosted
	for _, p := range ps {
		if len(bs) == x.r.neighbors {
			break
		}
		ok, err := x.admit(p.doc)
		if err != nil {
			return nil, err
		}
		if !ok {
			continue
		}
		deg, err := x.degree(p.doc)
		if err != nil {
			return nil, err
		}
		bs = append(bs, boosted{p, x.r.beta * s.score / math.Log2(2+float64(deg))})
	}
	return bs, nil
}

// seeds returns the top GraphSeeds fused documents plus Query.Near (scored
// as the top seed, or as a rank-1 hit when nothing matched lexically).
func (x *run) seeds() []seed {
	var out []seed
	for _, c := range x.sortedCands(func(c *cand) float64 { return c.fused }) {
		if len(out) >= x.r.graphSeeds || c.fused <= 0 {
			break
		}
		out = append(out, seed{c.id, c.fused})
	}
	top := 1.0 // a rank-1 lexical hit
	if len(out) > 0 {
		top = out[0].score
	}
	for _, id := range x.q.Near {
		if !slices.ContainsFunc(out, func(s seed) bool { return s.id == id }) {
			out = append(out, seed{id, top})
		}
	}
	return out
}

func (x *run) degree(id knowledge.DocID) (int, error) {
	if d, ok := x.degrees[id]; ok {
		return d, nil
	}
	d, err := x.r.store.Degree(x.ctx, knowledge.DocNode(id))
	if err != nil {
		return 0, fmt.Errorf("retrieve: degree of %s: %w", id, err)
	}
	x.degrees[id] = d
	return d, nil
}

// docOf returns the document of a doc: node, or "" for other nodes.
func docOf(n knowledge.NodeID) knowledge.DocID {
	if n.Kind() != knowledge.NodeDoc {
		return ""
	}
	return knowledge.DocID(n.Value())
}

func appendUnique[T comparable](s []T, v T) []T {
	if slices.Contains(s, v) {
		return s
	}
	return append(s, v)
}
