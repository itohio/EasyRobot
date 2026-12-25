// Catalog reads: document rows, listing and the store generation.

package sqlite

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"time"

	"github.com/itohio/EasyRobot/x/knowledge"
)

// listPage is the ListDocs page size.
const listPage = 256

const docCols = `id, scope, path, kind, title, size, mtime_s, mtime_ns, hash, props, weight`

type scanner interface{ Scan(dest ...any) error }

func scanDoc(r scanner) (knowledge.Doc, error) {
	var (
		d         knowledge.Doc
		id        string
		sec, nsec int64
		hash      []byte
		props     string
		weight    float64
	)
	if err := r.Scan(&id, &d.Scope, &d.Path, &d.Kind, &d.Title, &d.Size, &sec, &nsec, &hash, &props, &weight); err != nil {
		return knowledge.Doc{}, err
	}
	d.ID = knowledge.DocID(id)
	d.MTime = time.Unix(sec, nsec).UTC()
	if err := copyHash(&d.Hash, hash); err != nil {
		return knowledge.Doc{}, fmt.Errorf("doc %q: %w", id, err)
	}
	if err := json.Unmarshal([]byte(props), &d.Props); err != nil {
		return knowledge.Doc{}, fmt.Errorf("doc %q props: %w", id, err)
	}
	d.Weight = float32(weight)
	return d, nil
}

func copyHash(dst *[32]byte, b []byte) error {
	if len(b) != len(dst) {
		return fmt.Errorf("hash has %d bytes, want %d", len(b), len(dst))
	}
	copy(dst[:], b)
	return nil
}

// GetDoc returns the catalog entry of id.
func (s *Store) GetDoc(ctx context.Context, id knowledge.DocID) (knowledge.Doc, bool, error) {
	if err := s.acquire(); err != nil {
		return knowledge.Doc{}, false, err
	}
	defer s.release()
	d, err := scanDoc(s.db.QueryRowContext(ctx, `SELECT `+docCols+` FROM docs WHERE id = ?`, string(id)))
	if errors.Is(err, sql.ErrNoRows) {
		return knowledge.Doc{}, false, nil
	}
	if err != nil {
		return knowledge.Doc{}, false, fmt.Errorf("sqlite: get doc %q: %w", id, err)
	}
	return d, true, nil
}

// ListDocs yields all documents sorted by ID, reading in pages so no
// connection or lock is held while the loop body runs.
func (s *Store) ListDocs(ctx context.Context) iter.Seq2[knowledge.Doc, error] {
	return func(yield func(knowledge.Doc, error) bool) {
		after := ""
		for {
			page, err := s.listPage(ctx, after)
			if err != nil {
				yield(knowledge.Doc{}, err)
				return
			}
			for _, d := range page {
				if !yield(d, nil) {
					return
				}
			}
			if len(page) < listPage {
				return
			}
			after = string(page[len(page)-1].ID)
		}
	}
}

func (s *Store) listPage(ctx context.Context, after string) ([]knowledge.Doc, error) {
	if err := s.acquire(); err != nil {
		return nil, err
	}
	defer s.release()
	rows, err := s.db.QueryContext(ctx, `SELECT `+docCols+` FROM docs WHERE id > ? ORDER BY id LIMIT ?`, after, listPage)
	if err != nil {
		return nil, fmt.Errorf("sqlite: list docs: %w", err)
	}
	defer rows.Close()
	var page []knowledge.Doc
	for rows.Next() {
		d, err := scanDoc(rows)
		if err != nil {
			return nil, fmt.Errorf("sqlite: list docs: %w", err)
		}
		page = append(page, d)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("sqlite: list docs: %w", err)
	}
	return page, nil
}

// Generation returns the number of committed writes since the database
// was created; it persists across reopen.
func (s *Store) Generation(ctx context.Context) (uint64, error) {
	if err := s.acquire(); err != nil {
		return 0, err
	}
	defer s.release()
	var g int64
	if err := s.db.QueryRowContext(ctx, `SELECT v FROM meta WHERE k = 'generation'`).Scan(&g); err != nil {
		return 0, fmt.Errorf("sqlite: generation: %w", err)
	}
	return uint64(g), nil
}
