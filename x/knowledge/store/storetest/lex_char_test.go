package storetest

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"slices"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/knowledge"
	"github.com/itohio/EasyRobot/x/knowledge/store/memory"
)

const lexGolden = "testdata/searchlex.golden"

// traceStore wraps a store, logging the writes and searches a subtest makes.
type traceStore struct {
	knowledge.Store
	log *[]string
}

func (s traceStore) PutDoc(ctx context.Context, u knowledge.DocUpdate) error {
	var texts []string
	for _, c := range u.Chunks {
		texts = append(texts, fmt.Sprintf("{ord=%d h=%q sym=%q %q}", c.Ord, c.Heading, c.Symbol, c.Text))
	}
	*s.log = append(*s.log, fmt.Sprintf("  put %s kind=%s scope=%s chunks=%s", u.Doc.ID, u.Doc.Kind, u.Doc.Scope, strings.Join(texts, "")))
	return s.Store.PutDoc(ctx, u)
}

func (s traceStore) SearchLex(ctx context.Context, q knowledge.LexQuery, k int, f knowledge.Filter) ([]knowledge.ChunkHit, error) {
	hits, err := s.Store.SearchLex(ctx, q, k, f)
	var out []string
	for _, h := range hits {
		out = append(out, fmt.Sprintf("%s%q", h.Doc, h.Matched))
	}
	*s.log = append(*s.log, fmt.Sprintf("  search terms=%q k=%d filter=%+v -> %s err=%v", q.Terms, k, f, strings.Join(out, " "), err))
	return hits, err
}

// TestSearchLexCharacterisation pins which subtests testSearchLex runs, in
// which order, and every store write and query each one makes (with the
// results the in-repo memory store gives).
func TestSearchLexCharacterisation(t *testing.T) {
	var log []string
	open := func(t *testing.T) knowledge.Store {
		name := strings.TrimPrefix(t.Name(), "TestSearchLexCharacterisation/")
		log = append(log, "subtest "+name)
		s := memory.New()
		t.Cleanup(func() { _ = s.Close() })
		return traceStore{Store: s, log: &log}
	}
	testSearchLex(t, open)
	got := strings.Join(log, "\n") + "\n"
	if os.Getenv("STORETEST_UPDATE") != "" {
		if err := os.WriteFile(lexGolden, []byte(got), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile(lexGolden)
	if err != nil {
		t.Fatal(err)
	}
	if got != string(want) {
		gl, wl := strings.Split(got, "\n"), strings.Split(string(want), "\n")
		for i := 0; i < max(len(gl), len(wl)); i++ {
			var g, w string
			if i < len(gl) {
				g = gl[i]
			}
			if i < len(wl) {
				w = wl[i]
			}
			if g != w {
				t.Fatalf("trace differs at line %d:\n got %s\nwant %s", i+1, g, w)
			}
		}
	}
}

// bugStore is a memory store with one deliberate defect.
type bugStore struct {
	knowledge.Store
	bug string
}

func (s bugStore) PutDoc(ctx context.Context, u knowledge.DocUpdate) error {
	u.Chunks = slices.Clone(u.Chunks)
	for i := range u.Chunks {
		switch s.bug {
		case "ignore-heading":
			u.Chunks[i].Heading = nil
		case "ignore-symbol":
			u.Chunks[i].Symbol = ""
		}
	}
	return s.Store.PutDoc(ctx, u)
}

func (s bugStore) SearchLex(ctx context.Context, q knowledge.LexQuery, k int, f knowledge.Filter) ([]knowledge.ChunkHit, error) {
	switch s.bug {
	case "ignore-k":
		return s.Store.SearchLex(ctx, q, 1000, f)
	case "ignore-filter":
		return s.Store.SearchLex(ctx, q, k, knowledge.Filter{})
	case "filter-after-top-k":
		hits, err := s.Store.SearchLex(ctx, q, k, knowledge.Filter{})
		if err != nil {
			return nil, err
		}
		var out []knowledge.ChunkHit
		for _, h := range hits {
			d, ok, _ := s.Store.GetDoc(ctx, h.Doc)
			if ok && f.Match(d) {
				out = append(out, h)
			}
		}
		return out, nil
	}
	hits, err := s.Store.SearchLex(ctx, q, k, f)
	if err != nil {
		return nil, err
	}
	hits = slices.Clone(hits)
	switch s.bug {
	case "reverse":
		slices.Reverse(hits)
	case "drop-matched":
		for i := range hits {
			hits[i].Matched = nil
		}
	case "zero-score":
		for i := range hits {
			hits[i].Score = 0
		}
	case "cube-score":
		for i := range hits {
			hits[i].Score = hits[i].Score * hits[i].Score * hits[i].Score
		}
	case "and-semantics":
		var out []knowledge.ChunkHit
		for _, h := range hits {
			if len(h.Matched) == len(slices.Compact(slices.Sorted(slices.Values(q.Terms)))) {
				out = append(out, h)
			}
		}
		hits = out
	case "ties-by-doc-desc":
		slices.SortStableFunc(hits, func(a, b knowledge.ChunkHit) int {
			if a.Score != b.Score {
				return 0
			}
			return strings.Compare(string(b.Doc), string(a.Doc))
		})
	case "empty-query-hits":
		if len(hits) == 0 && len(q.Terms) == 0 {
			return s.Store.SearchLex(ctx, knowledge.LexQuery{Terms: []string{"alpha"}}, k, f)
		}
		if len(hits) == 0 {
			for _, t := range q.Terms {
				if strings.TrimSpace(t) == "" || strings.Trim(t, "!") == "" {
					return s.Store.SearchLex(ctx, knowledge.LexQuery{Terms: []string{"alpha"}}, k, f)
				}
			}
		}
	}
	return hits, nil
}

// TestLexHelperChild runs testSearchLex against the store in $STORETEST_BUG;
// it is only a vehicle for TestSearchLexDetectsBadStores.
func TestLexHelperChild(t *testing.T) {
	bug := os.Getenv("STORETEST_BUG")
	if bug == "" {
		t.Skip("child of TestSearchLexDetectsBadStores")
	}
	testSearchLex(t, func(t *testing.T) knowledge.Store {
		s := memory.New()
		t.Cleanup(func() { _ = s.Close() })
		return bugStore{Store: s, bug: bug}
	})
}

// TestSearchLexDetectsBadStores proves what each subtest asserts: a store
// with one defect must fail exactly the listed subtests of testSearchLex.
func TestSearchLexDetectsBadStores(t *testing.T) {
	cases := []struct {
		bug  string
		fail []string // failing subtests, sorted
	}{
		{"none", nil},
		{"reverse", []string{"FilterBeforeTopK", "HeadingOutranksBody", "Identifiers", "KRespected", "MoreTermsRankHigher", "ORSemanticsAndMatched", "PathCounts", "RarerTermRanksHigher", "SymbolOutranksBody", "TermFrequencySaturates", "TiesByDocThenOrd"}},
		{"ignore-k", []string{"FilterBeforeTopK", "KRespected", "TiesByDocThenOrd"}},
		{"ignore-filter", []string{"FilterBeforeTopK"}},
		{"filter-after-top-k", []string{"FilterBeforeTopK"}},
		{"drop-matched", []string{"Identifiers", "ORSemanticsAndMatched", "PathCounts"}},
		{"zero-score", []string{"ORSemanticsAndMatched"}}, // NaN ratio slips through TermFrequencySaturates
		{"cube-score", []string{"TermFrequencySaturates"}},
		{"and-semantics", []string{"Identifiers", "MoreTermsRankHigher", "ORSemanticsAndMatched", "RarerTermRanksHigher"}},
		{"ties-by-doc-desc", []string{"TiesByDocThenOrd"}},
		{"empty-query-hits", []string{"EmptyQuery"}},
		{"ignore-heading", []string{"HeadingOutranksBody"}},
		{"ignore-symbol", []string{"SymbolOutranksBody"}},
	}
	for _, tc := range cases {
		t.Run(tc.bug, func(t *testing.T) {
			cmd := exec.Command(os.Args[0], "-test.run=^TestLexHelperChild$", "-test.v")
			cmd.Env = append(os.Environ(), "STORETEST_BUG="+tc.bug)
			out, err := cmd.CombinedOutput()
			var got []string
			for _, l := range strings.Split(string(out), "\n") {
				if name, ok := strings.CutPrefix(strings.TrimSpace(l), "--- FAIL: TestLexHelperChild/"); ok {
					name, _, _ = strings.Cut(name, " ")
					got = append(got, name)
				}
			}
			slices.Sort(got)
			if !slices.Equal(got, tc.fail) {
				t.Fatalf("failing subtests = %q, want %q\n%s", got, tc.fail, out)
			}
			if (err != nil) != (len(tc.fail) > 0) {
				t.Fatalf("exit error = %v with %d failing subtests", err, len(tc.fail))
			}
		})
	}
}
