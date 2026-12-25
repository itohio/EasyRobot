// Ranking: per-file aggregation, priors (recency, supersedes) and per-folder diversification.

package retrieve

import (
	"cmp"
	"path"
	"slices"
	"strings"
	"time"

	"github.com/itohio/EasyRobot/x/knowledge"
)

// sortedCands returns candidates by descending key, then DocID.
func (x *run) sortedCands(key func(*cand) float64) []*cand {
	out := make([]*cand, 0, len(x.cands))
	for _, c := range x.cands {
		out = append(out, c)
	}
	slices.SortFunc(out, func(a, b *cand) int {
		return cmp.Or(cmp.Compare(key(b), key(a)), cmp.Compare(a.id, b.id))
	})
	return out
}

// aggregate scores every admitted candidate and returns them best first.
func (x *run) aggregate() ([]*cand, error) {
	var out []*cand
	for _, c := range x.cands {
		if x.near[c.id] {
			continue
		}
		d, ok, err := x.getDoc(c.id)
		if err != nil {
			return nil, err
		}
		if !ok || !x.f.Match(d) {
			continue
		}
		c.doc = d
		c.weight = float64(d.Weight)
		if c.weight <= 0 {
			c.weight = 1
		}
		c.status = 1
		if slices.Contains(staleStatuses, strings.ToLower(strings.TrimSpace(d.Props["status"]))) {
			c.status = statusPenalty
		}
		out = append(out, c)
	}
	// Pre-prior order: recency is relative to the strongest candidates.
	slices.SortFunc(out, func(a, b *cand) int {
		return cmp.Or(cmp.Compare(b.fused+b.boost, a.fused+a.boost), cmp.Compare(a.id, b.id))
	})
	x.recency(out)
	supersede(out)
	maxPlain := 0.0
	for _, c := range out {
		c.score = (c.fused + c.boost) * c.weight * c.recency * c.status
		if len(c.exact) == 0 {
			maxPlain = max(maxPlain, c.score)
		}
	}
	// Exact hits outrank everything else.
	for _, c := range out {
		if len(c.exact) > 0 {
			c.score += 1 + maxPlain
		}
	}
	slices.SortFunc(out, func(a, b *cand) int {
		return cmp.Or(cmp.Compare(b.score, a.score), cmp.Compare(a.id, b.id))
	})
	return out, nil
}

// recency sets each candidate's recency prior 1 + gain·r, where r ∈ [0, 1]
// is the share of the top recencyPool dated candidates (by pre-prior score)
// that are strictly older. Ranking dates against the competing candidates,
// rather than decaying with absolute age, separates an old and a new
// version of a note however old both are. gain is recencyIntentGain when
// the query asks for the latest state, else recencyGain. Undated docs get 1.
func (x *run) recency(ranked []*cand) {
	gain := recencyGain
	for _, w := range queryWords(x.q.Text) {
		if recencyWords[strings.ToLower(w)] {
			gain = recencyIntentGain
			break
		}
	}
	dates := make([]time.Time, len(ranked))
	var pool []time.Time
	for i, c := range ranked {
		dates[i] = docDate(c.doc)
		if !dates[i].IsZero() && len(pool) < recencyPool {
			pool = append(pool, dates[i])
		}
	}
	slices.SortFunc(pool, time.Time.Compare)
	for i, c := range ranked {
		c.recency = 1
		if dates[i].IsZero() || len(pool) < 2 {
			continue
		}
		older, _ := slices.BinarySearchFunc(pool, dates[i], time.Time.Compare)
		c.recency = 1 + gain*min(float64(older)/float64(len(pool)-1), 1)
	}
}

// docDate is a document's date: Props "updated", else "created", else a
// YYYY-MM-DD or YYYY-MM in the file name, else zero (undated). MTime is
// deliberately ignored: it reflects checkout and touch times, not content.
func docDate(d knowledge.Doc) time.Time {
	for _, k := range [...]string{"updated", "created"} {
		if t, err := time.Parse(time.DateOnly, strings.TrimSpace(d.Props[k])); err == nil {
			return t
		}
	}
	if m := fileDate.FindString(path.Base(string(d.ID))); m != "" {
		if t, err := time.Parse(time.DateOnly, m); err == nil {
			return t
		}
		if t, err := time.Parse("2006-01", m[:7]); err == nil {
			return t
		}
	}
	return time.Time{}
}

// supersede demotes candidates named by another candidate's
// Props["supersedes"] (comma-separated base names, paths or [[links]] with
// optional |labels, extension optional), like a superseded status. A path
// naming a candidate's ID matches it anywhere; a bare name only matches
// candidates in the superseding doc's directory or scope (first path
// segment), so it cannot demote same-named files in other projects.
func supersede(cands []*cand) {
	byStem := map[string][]*cand{}
	for _, c := range cands {
		s := fileStem(string(c.id))
		byStem[s] = append(byStem[s], c)
	}
	for _, c := range cands {
		id := string(c.id)
		for name := range strings.SplitSeq(c.doc.Props["supersedes"], ",") {
			name = strings.TrimSpace(name)
			name = strings.TrimSuffix(strings.TrimPrefix(name, "[["), "]]")
			if i := strings.IndexByte(name, '|'); i >= 0 {
				name = name[:i]
			}
			name = strings.TrimSpace(strings.TrimSuffix(name, `\`))
			if name == "" {
				continue
			}
			ref := strings.ToLower(strings.TrimSuffix(name, path.Ext(name)))
			for _, old := range byStem[fileStem(name)] {
				oid := string(old.id)
				exact := strings.Contains(name, "/") && strings.ToLower(strings.TrimSuffix(oid, path.Ext(oid))) == ref
				near := path.Dir(oid) == path.Dir(id) || topSegment(oid) == topSegment(id)
				if old != c && (exact || near) {
					old.status = statusPenalty
					old.supersededBy = append(old.supersededBy, c.id)
				}
			}
		}
	}
}

// topSegment is the first path segment of p (its scope).
func topSegment(p string) string {
	s, _, _ := strings.Cut(p, "/")
	return s
}

// fileStem is the lower-case base name of p without its extension.
func fileStem(p string) string {
	b := path.Base(strings.ToLower(p))
	return strings.TrimSuffix(b, path.Ext(b))
}

// diversify keeps at most maxPerFolder hits per parent directory, unless
// a Filter.In prefix names that directory, and returns at most K.
func (x *run) diversify(ranked []*cand) []*cand {
	k := x.q.K
	if k <= 0 {
		k = defaultK
	}
	k = min(k, maxK)
	exempt := map[string]bool{}
	for _, p := range x.q.Filter.In {
		exempt[strings.TrimSuffix(p, "/")] = true
	}
	perDir := map[string]int{}
	var out []*cand
	for _, c := range ranked {
		if len(out) == k {
			break
		}
		dir := path.Dir(string(c.id))
		if !exempt[dir] && perDir[dir] >= x.r.maxPerFolder {
			continue
		}
		perDir[dir]++
		out = append(out, c)
	}
	return out
}
