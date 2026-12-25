// The worker pipeline of a Sync: jobs, results, running workers, processing one file and applying its result.

package ingest

import (
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"strconv"
	"strings"
	"sync"

	"github.com/itohio/EasyRobot/x/knowledge"
)

type job struct {
	e     *entry
	force bool // re-resolution: always re-chunk, write only if links changed
}

type resultKind uint8

const (
	resCancelled resultKind = iota
	resErr
	resSkip
	resUnchanged
	resTouch
	resUpdate
)

type result struct {
	job     job
	kind    resultKind
	err     error
	doc     knowledge.Doc
	chunks  []knowledge.Chunk
	edges   []knowledge.Edge
	secrets int
	restamp bool // resUpdate of unchanged content: only the racy marker changes
}

// run feeds jobs through the worker pool and applies results in the
// calling goroutine (the single writer). It returns ctx.Err() when
// cancelled, after all workers have stopped.
func (s *syncState) run(parent context.Context, jobs []job) error {
	if len(jobs) == 0 {
		return parent.Err()
	}
	ctx, cancel := context.WithCancel(parent)
	defer cancel()
	n := min(s.ing.workers, len(jobs))
	jobCh := make(chan job, n)
	resCh := make(chan result, n)
	var wg sync.WaitGroup
	wg.Go(func() {
		defer close(jobCh)
		for _, j := range jobs {
			select {
			case jobCh <- j:
			case <-ctx.Done():
				return
			}
		}
	})
	for range n {
		wg.Go(func() {
			for j := range jobCh {
				r := s.process(ctx, j)
				select {
				case resCh <- r:
				case <-ctx.Done():
					return
				}
			}
		})
	}
	go func() {
		wg.Wait()
		close(resCh)
	}()
	for r := range resCh {
		if ctx.Err() != nil {
			break
		}
		s.apply(ctx, r)
	}
	cancel()
	for range resCh {
		// drain so every worker has exited before returning
	}
	return parent.Err()
}

// process reads, hashes and chunks one file (worker side, no writes).
func (s *syncState) process(ctx context.Context, j job) result {
	r := result{job: j}
	if ctx.Err() != nil {
		return r
	}
	e := j.e
	cat, inCat := s.catalog[e.id]
	if inCat && cat.Path != e.abs && !s.ing.owns(cat, s.root) && fileExists(cat.Path) {
		r.kind, r.err = resErr, fmt.Errorf("ingest: %s: DocID collides with %s of another source; skipped", e.id, cat.Path)
		return r
	}
	fresh := inCat && cat.Props[propStale] == "" && cat.Path == e.abs && !j.force
	racy, catRacy := !e.mtime.Before(s.racyFrom), cat.Props[propRacy] != ""
	if fresh && !catRacy && cat.Size == e.size && cat.MTime.Equal(e.mtime) {
		r.kind = resUnchanged
		return r
	}
	raw, err := s.readSource(e)
	switch {
	case errors.Is(err, errTooLarge), errors.Is(err, errBinary):
		r.kind = resSkip
		return r
	case err != nil:
		r.kind, r.err = resErr, fmt.Errorf("ingest: read %s: %w", e.id, err)
		return r
	}
	d := knowledge.Doc{
		ID:    e.id,
		Scope: e.scope,
		Path:  e.abs,
		Kind:  e.kind,
		Size:  int64(len(raw)),
		MTime: e.mtime,
		Hash:  sha256.Sum256(raw),
	}
	if fresh && cat.Hash == d.Hash {
		if racy == catRacy {
			r.kind, r.doc = resUnchanged, d
			if !cat.MTime.Equal(d.MTime) {
				r.kind = resTouch
			}
			return r
		}
		// Same content, but the racy marker must be set or cleared.
		r.restamp = true
	}
	src, secrets := redactSecrets(raw)
	cr, err := e.chunker.Chunk(d, src)
	if err != nil {
		r.kind, r.err = resErr, fmt.Errorf("ingest: chunk %s: %w", e.id, err)
		return r
	}
	r.secrets = secrets + dropSecretMeta(e.id, &cr)
	edges, missing, fuzzy := s.res.edges(e, cr)
	d.Title = cr.Title
	d.Props = s.docProps(e, cr.Props, missing, fuzzy, racy)
	d.Weight = s.ing.weight(e.id, d.Props)
	r.kind, r.doc, r.chunks, r.edges = resUpdate, d, cr.Chunks, edges
	return r
}

// errBinary is returned by readSource for a file that looks binary.
var errBinary = errors.New("ingest: binary file")

// readSource reads file e up to the size cap: errTooLarge above it, errBinary when a NUL byte is among the first
// binarySniff bytes.
func (s *syncState) readSource(e *entry) ([]byte, error) {
	raw, err := readCapped(e.abs, s.ing.maxSize)
	if err != nil {
		return nil, err
	}
	if bytes.IndexByte(raw[:min(len(raw), binarySniff)], 0) >= 0 {
		return nil, errBinary
	}
	return raw, nil
}

// docProps returns the properties of e's document: the chunker's own, without the ones this package owns, then the
// unresolved and fuzzy link counts, the former paths and the racy marker when they apply.
func (s *syncState) docProps(e *entry, chunkProps map[string]string, missing, fuzzy int, racy bool) map[string]string {
	props := maps.Clone(chunkProps)
	delete(props, PropMissing)
	delete(props, PropFuzzy)
	delete(props, propStale)
	delete(props, PropMovedFrom)
	delete(props, propRacy)
	if missing > 0 {
		props = setProp(props, PropMissing, strconv.Itoa(missing))
	}
	if fuzzy > 0 {
		props = setProp(props, PropFuzzy, strconv.Itoa(fuzzy))
	}
	if mf := s.movedFrom[e.id]; len(mf) > 0 {
		props = setProp(props, PropMovedFrom, strings.Join(mf, "\n"))
	}
	if racy {
		props = setProp(props, propRacy, "1")
	}
	return props
}

func fileExists(name string) bool {
	_, err := os.Stat(name)
	return err == nil
}

var errTooLarge = errors.New("file over size cap")

// readCapped reads a file, failing with errTooLarge past limit bytes.
func readCapped(name string, limit int64) ([]byte, error) {
	f, err := os.Open(name)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	b, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(b)) > limit {
		return nil, errTooLarge
	}
	return b, nil
}

// apply commits one result (writer side).
func (s *syncState) apply(ctx context.Context, r result) {
	if r.job.force {
		if r.kind == resUpdate {
			s.reresolve(ctx, r)
		} else if r.kind == resErr {
			s.rep.Errors = append(s.rep.Errors, r.err)
		}
		return
	}
	id := r.job.e.id
	switch r.kind {
	case resCancelled:
	case resErr:
		s.outcome[id] = outWritten
		s.rep.Errors = append(s.rep.Errors, r.err)
	case resSkip:
		s.rep.Skipped++
		if _, ok := s.catalog[id]; ok {
			s.addMissing(id) // no longer indexable: delete (or move) it
		}
	case resUnchanged:
		s.outcome[id] = outUnchanged
		s.rep.Unchanged++
	case resTouch:
		if err := s.ing.store.TouchDoc(ctx, id, r.doc.MTime); err != nil {
			s.outcome[id] = outWritten
			s.rep.Errors = append(s.rep.Errors, fmt.Errorf("ingest: touch %s: %w", id, err))
			return
		}
		s.outcome[id] = outTouched
		s.rep.Touched++
	case resUpdate:
		if r.restamp {
			s.restampDoc(ctx, r)
			return
		}
		s.outcome[id] = outWritten
		s.update(ctx, r)
	}
}

// restampDoc rewrites a document whose content is unchanged, to set or
// clear its racy marker; it counts as Unchanged, or Touched when the mtime
// moved.
func (s *syncState) restampDoc(ctx context.Context, r result) {
	id := r.doc.ID
	r.secrets = 0 // counted when the content was written
	if !s.put(ctx, r) {
		s.outcome[id] = outWritten
		return
	}
	if s.catalog[id].MTime.Equal(r.doc.MTime) {
		s.outcome[id] = outUnchanged
		s.rep.Unchanged++
		return
	}
	s.outcome[id] = outTouched
	s.rep.Touched++
}

func setProp(props map[string]string, k, v string) map[string]string {
	if props == nil {
		props = make(map[string]string, 1)
	}
	props[k] = v
	return props
}

func (s *syncState) put(ctx context.Context, r result) bool {
	err := s.ing.store.PutDoc(ctx, knowledge.DocUpdate{Doc: r.doc, Chunks: r.chunks, Edges: r.edges})
	if err != nil {
		s.rep.Errors = append(s.rep.Errors, fmt.Errorf("ingest: put %s: %w", r.doc.ID, err))
		return false
	}
	s.rep.SecretsDropped += r.secrets
	s.written[r.doc.ID] = written{hash: r.doc.Hash, unsure: unsureLinks(r.doc)}
	return true
}

func (s *syncState) update(ctx context.Context, r result) {
	id := r.doc.ID
	if _, ok := s.catalog[id]; ok {
		if s.put(ctx, r) {
			s.rep.Changed++
		}
		return
	}
	if s.hasMissing(r.doc.Hash) {
		// Possible move: decided after the pipeline, in a fixed order.
		s.deferred = append(s.deferred, r)
		return
	}
	s.markPending(ctx)
	if s.put(ctx, r) {
		s.rep.Added++
		s.arrived = append(s.arrived, r.job.e)
	}
}
