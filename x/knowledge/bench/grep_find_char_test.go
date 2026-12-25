package bench

import (
	"context"
	"fmt"
	"path/filepath"
	"testing"

	"github.com/itohio/EasyRobot/x/knowledge"
)

// failingCtx reports an error from its n-th Err call on.
type failingCtx struct {
	context.Context
	n, calls int
}

func (c *failingCtx) Err() error {
	c.calls++
	if c.calls >= c.n {
		return context.Canceled
	}
	return nil
}

func writeNumbered(t *testing.T, n int) string {
	t.Helper()
	root := t.TempDir()
	for i := 0; i < n; i++ {
		writeFile(t, filepath.Join(root, fmt.Sprintf("f%03d.md", i)), "alpha\n")
	}
	return root
}

func TestGrepFindScoreWhyAndDocs(t *testing.T) {
	g := NewGrep(grepCorpus(t))
	res, err := g.Find(context.Background(), knowledge.Query{Text: "alpha beta gamma"})
	if err != nil {
		t.Fatal(err)
	}
	// 7 files are loaded: a, b, c, f, h, sub/g (md) and d (go).
	if res.Docs != 7 {
		t.Errorf("Docs = %d, want 7", res.Docs)
	}
	want := []struct {
		doc   knowledge.DocID
		score float64
		why   string
	}{
		{"a.md", 3 + 3.0/4, "grep: 3/3 words, 3 matches"},
		{"b.md", 2 + 5.0/6, "grep: 2/3 words, 5 matches"},
		{"c.md", 2 + 2.0/3, "grep: 2/3 words, 2 matches"},
		{"d.go", 2 + 2.0/3, "grep: 2/3 words, 2 matches"},
		{"sub/g.md", 1 + 1.0/2, "grep: 1/3 words, 1 matches"},
	}
	if len(res.Hits) != len(want) {
		t.Fatalf("%d hits, want %d", len(res.Hits), len(want))
	}
	for i, w := range want {
		h := res.Hits[i]
		if h.Doc != w.doc || h.Score != w.score || len(h.Why) != 1 || h.Why[0] != w.why {
			t.Errorf("hit %d = %s %v %q, want %s %v %q", i, h.Doc, h.Score, h.Why, w.doc, w.score, w.why)
		}
	}
}

func TestGrepFindCountsDocsEvenWithoutWords(t *testing.T) {
	g := NewGrep(grepCorpus(t))
	res, err := g.Find(context.Background(), knowledge.Query{Text: "the and is"})
	if err != nil {
		t.Fatal(err)
	}
	if res.Docs != 7 || len(res.Hits) != 0 {
		t.Errorf("Docs = %d, hits = %d; want 7, 0", res.Docs, len(res.Hits))
	}
}

func TestGrepFindCapsK(t *testing.T) {
	g := NewGrep(writeNumbered(t, 40))
	ctx := context.Background()
	for _, c := range []struct{ k, want int }{
		{0, DefaultK}, {-3, DefaultK}, {1, 1}, {10, 10}, {30, 30}, {31, 30}, {1000, 30},
	} {
		res, err := g.Find(ctx, knowledge.Query{Text: "alpha", K: c.k})
		if err != nil {
			t.Fatal(err)
		}
		if len(res.Hits) != c.want {
			t.Errorf("K=%d: %d hits, want %d", c.k, len(res.Hits), c.want)
		}
	}
}

func TestGrepFindChecksTheContextEvery256Files(t *testing.T) {
	g := NewGrep(writeNumbered(t, 300))
	if err := g.Load(context.Background()); err != nil {
		t.Fatal(err)
	}
	q := knowledge.Query{Text: "alpha"}
	// Err is called once on entry, then at files 0 and 256.
	for n, wantErr := range map[int]bool{1: true, 2: true, 3: true, 4: false} {
		_, err := g.Find(&failingCtx{Context: context.Background(), n: n}, q)
		if (err != nil) != wantErr {
			t.Errorf("fails from Err call %d: err = %v, want error %v", n, err, wantErr)
		}
	}
}
