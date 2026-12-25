// Conformance tests for concurrent use and a closed store.

package storetest

import (
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/knowledge"
)

func testConcurrent(t *testing.T, s knowledge.Store) {
	ctx := t.Context()
	const docs = 20
	id := func(prefix string, i int) knowledge.DocID {
		return knowledge.DocID(fmt.Sprintf("c/%s%02d.md", prefix, i))
	}
	for i := range docs {
		d := mkDoc(string(id("d", i)), "md", "c")
		put(t, s, d, []knowledge.Chunk{mkChunk(d.ID, 0, nil, "", fmt.Sprintf("shared term%d", i))},
			mkEdge(knowledge.DocNode(d.ID), knowledge.DocNode(id("d", (i+1)%docs)), knowledge.LinksTo, 1, string(d.ID)))
	}

	stop := make(chan struct{})
	errs := make(chan error, 16)
	read := func() error {
		if _, err := s.SearchLex(ctx, knowledge.LexQuery{Terms: []string{"shared", "term3"}}, 5, knowledge.Filter{In: []string{"c"}}); err != nil {
			return err
		}
		if _, err := s.Neighbors(ctx, []knowledge.NodeID{knowledge.DocNode(id("d", 0))}, nil, knowledge.Both, 3); err != nil {
			return err
		}
		if _, _, err := s.GetDoc(ctx, id("d", 1)); err != nil {
			return err
		}
		cs, err := s.DocChunks(ctx, id("d", 2))
		if err != nil {
			return err
		}
		for _, c := range cs {
			if _, _, err := s.GetChunk(ctx, c.ID); err != nil {
				return err
			}
		}
		if _, err := s.Generation(ctx); err != nil {
			return err
		}
		if _, err := s.Degree(ctx, knowledge.DocNode(id("d", 3))); err != nil {
			return err
		}
		if _, _, err := s.Resolve(ctx, knowledge.DocNode(id("d", 4))); err != nil {
			return err
		}
		for _, err := range s.ListDocs(ctx) {
			if err != nil {
				return err
			}
		}
		return nil
	}
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			for n := 0; ; n++ {
				select {
				case <-stop:
					if n > 0 {
						return
					}
				default:
				}
				if err := read(); err != nil {
					errs <- err
					return
				}
			}
		})
	}

	for i := range 30 {
		w := mkDoc(string(id("w", i)), "md", "c")
		if err := s.PutDoc(ctx, knowledge.DocUpdate{Doc: w, Chunks: []knowledge.Chunk{mkChunk(w.ID, 0, nil, "", "shared writer")}}); err != nil {
			t.Error(err)
		}
		if err := s.TouchDoc(ctx, id("d", i%docs), baseTime.Add(time.Duration(i)*time.Second)); err != nil {
			t.Error(err)
		}
		if i%3 == 0 {
			if err := s.MoveDoc(ctx, w.ID, mkDoc(string(id("m", i)), "md", "c")); err != nil {
				t.Error(err)
			}
		}
		if i%6 == 0 {
			if err := s.DeleteDoc(ctx, id("m", i)); err != nil {
				t.Error(err)
			}
		}
	}
	close(stop)
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Errorf("reader: %v", err)
	}

	n := 0
	for _, err := range s.ListDocs(ctx) {
		if err != nil {
			t.Fatal(err)
		}
		n++
	}
	if want := docs + 30 - 5; n != want { // 5 of the 10 moved docs deleted
		t.Fatalf("docs after concurrent writes = %d, want %d", n, want)
	}
}

func testClosed(t *testing.T, s knowledge.Store) {
	ctx := t.Context()
	a := mkDoc("x/a.md", "md", "x")
	put(t, s, a, nil)
	if err := s.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	_, _, err := s.GetDoc(ctx, a.ID)
	isClosed(t, "GetDoc", err)
	yielded := false
	for _, err := range s.ListDocs(ctx) {
		yielded = true
		isClosed(t, "ListDocs", err)
		break
	}
	if !yielded {
		t.Error("ListDocs after Close yielded nothing, want ErrClosed")
	}
	_, err = s.Generation(ctx)
	isClosed(t, "Generation", err)
	_, err = s.SearchLex(ctx, knowledge.LexQuery{Terms: []string{"x"}}, 5, knowledge.Filter{})
	isClosed(t, "SearchLex", err)
	_, _, err = s.GetChunk(ctx, knowledge.ChunkID{})
	isClosed(t, "GetChunk", err)
	_, err = s.DocChunks(ctx, a.ID)
	isClosed(t, "DocChunks", err)
	_, err = s.Neighbors(ctx, []knowledge.NodeID{dn("x/a.md")}, nil, knowledge.Both, 0)
	isClosed(t, "Neighbors", err)
	_, err = s.Degree(ctx, dn("x/a.md"))
	isClosed(t, "Degree", err)
	_, _, err = s.Resolve(ctx, dn("x/a.md"))
	isClosed(t, "Resolve", err)
	isClosed(t, "PutDoc", s.PutDoc(ctx, knowledge.DocUpdate{Doc: a}))
	isClosed(t, "DeleteDoc", s.DeleteDoc(ctx, a.ID))
	isClosed(t, "MoveDoc", s.MoveDoc(ctx, a.ID, mkDoc("x/b.md", "md", "x")))
	isClosed(t, "TouchDoc", s.TouchDoc(ctx, a.ID, baseTime))
	if err := s.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
}
