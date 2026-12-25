// Document writes: PutDoc, DeleteDoc, MoveDoc, TouchDoc and the row, FTS and edge inserts behind them.

package sqlite

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/itohio/EasyRobot/x/knowledge"
	"github.com/itohio/EasyRobot/x/knowledge/internal/storeutil"
	"github.com/itohio/EasyRobot/x/knowledge/token"
)

// PutDoc replaces the document, all its chunks and all edges it asserts,
// in one transaction.
func (s *Store) PutDoc(ctx context.Context, in knowledge.DocUpdate) error {
	u, err := storeutil.Normalize(in)
	if err != nil {
		if aerr := s.acquire(); aerr != nil {
			return aerr
		}
		s.release()
		return fmt.Errorf("sqlite: put %q: %w", in.Doc.ID, err)
	}
	return s.write(ctx, fmt.Sprintf("put %q", u.Doc.ID), func(tx *sql.Tx) error {
		if err := deleteContent(ctx, tx, u.Doc.ID); err != nil {
			return err
		}
		if err := upsertDoc(ctx, tx, u.Doc); err != nil {
			return err
		}
		if err := insertChunks(ctx, tx, u.Chunks); err != nil {
			return err
		}
		return insertEdges(ctx, tx, u.Edges)
	})
}

// DeleteDoc removes the document, its chunks and the edges it asserts;
// edges other documents assert towards it stay. Deleting an unknown
// document is a successful no-op write.
func (s *Store) DeleteDoc(ctx context.Context, id knowledge.DocID) error {
	return s.write(ctx, fmt.Sprintf("delete %q", id), func(tx *sql.Tx) error {
		return deleteDoc(ctx, tx, id)
	})
}

// MoveDoc re-keys document from as to.ID and stores the catalog entry to.
// Chunks move with it and their ids are re-derived from (to.ID, Ord, Text);
// the path field is re-indexed; edges it asserts change Source; every edge
// endpoint doc:from becomes doc:to.ID. A document already stored at to.ID
// is replaced. Edges that collide after re-keying merge, keeping the
// highest weight.
func (s *Store) MoveDoc(ctx context.Context, from knowledge.DocID, to knowledge.Doc) error {
	if to.ID == "" {
		if err := s.acquire(); err != nil {
			return err
		}
		s.release()
		return fmt.Errorf("sqlite: move %q: empty target id", from)
	}
	return s.write(ctx, fmt.Sprintf("move %q to %q", from, to.ID), func(tx *sql.Tx) error {
		var one int
		err := tx.QueryRowContext(ctx, `SELECT 1 FROM docs WHERE id = ?`, string(from)).Scan(&one)
		if errors.Is(err, sql.ErrNoRows) {
			return storeutil.ErrNotFound
		}
		if err != nil {
			return err
		}
		if to.ID == from {
			return upsertDoc(ctx, tx, to)
		}
		if err := deleteDoc(ctx, tx, to.ID); err != nil {
			return err
		}
		return moveDoc(ctx, tx, from, to)
	})
}

// TouchDoc records a new mtime for an unchanged document.
func (s *Store) TouchDoc(ctx context.Context, id knowledge.DocID, mtime time.Time) error {
	return s.write(ctx, fmt.Sprintf("touch %q", id), func(tx *sql.Tx) error {
		res, err := tx.ExecContext(ctx, `UPDATE docs SET mtime_s = ?, mtime_ns = ? WHERE id = ?`,
			mtime.Unix(), int64(mtime.Nanosecond()), string(id))
		if err != nil {
			return err
		}
		n, err := res.RowsAffected()
		if err != nil {
			return err
		}
		if n == 0 {
			return storeutil.ErrNotFound
		}
		return nil
	})
}

// deleteContent removes the FTS rows, chunks and asserted edges of id.
func deleteContent(ctx context.Context, tx *sql.Tx, id knowledge.DocID) error {
	if _, err := tx.ExecContext(ctx, `DELETE FROM chunks_fts WHERE rowid IN (SELECT rid FROM chunks WHERE doc = ?)`, string(id)); err != nil {
		return fmt.Errorf("delete fts rows: %w", err)
	}
	if _, err := tx.ExecContext(ctx, `DELETE FROM chunks WHERE doc = ?`, string(id)); err != nil {
		return fmt.Errorf("delete chunks: %w", err)
	}
	if _, err := tx.ExecContext(ctx, `DELETE FROM edges WHERE source = ?`, string(id)); err != nil {
		return fmt.Errorf("delete edges: %w", err)
	}
	return nil
}

func deleteDoc(ctx context.Context, tx *sql.Tx, id knowledge.DocID) error {
	if err := deleteContent(ctx, tx, id); err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx, `DELETE FROM docs WHERE id = ?`, string(id)); err != nil {
		return fmt.Errorf("delete doc: %w", err)
	}
	return nil
}

func docArgs(d knowledge.Doc) ([]any, error) {
	props, err := json.Marshal(d.Props)
	if err != nil {
		return nil, fmt.Errorf("encode props: %w", err)
	}
	return []any{string(d.ID), d.Scope, d.Path, d.Kind, d.Title, d.Size,
		d.MTime.Unix(), int64(d.MTime.Nanosecond()), d.Hash[:], string(props), float64(d.Weight)}, nil
}

func upsertDoc(ctx context.Context, tx *sql.Tx, d knowledge.Doc) error {
	args, err := docArgs(d)
	if err != nil {
		return err
	}
	_, err = tx.ExecContext(ctx, `INSERT INTO docs(`+docCols+`) VALUES (?,?,?,?,?,?,?,?,?,?,?)
ON CONFLICT(id) DO UPDATE SET scope = excluded.scope, path = excluded.path, kind = excluded.kind,
	title = excluded.title, size = excluded.size, mtime_s = excluded.mtime_s, mtime_ns = excluded.mtime_ns,
	hash = excluded.hash, props = excluded.props, weight = excluded.weight`, args...)
	if err != nil {
		return fmt.Errorf("upsert doc: %w", err)
	}
	return nil
}

// ftsText is the pre-tokenized form of s stored in FTS5.
func ftsText(s string) string { return strings.Join(token.Tokens(s), " ") }

func insertFTS(ctx context.Context, stmt *sql.Stmt, rid int64, c knowledge.Chunk) error {
	f := storeutil.FieldTexts(c)
	_, err := stmt.ExecContext(ctx, rid,
		ftsText(f[storeutil.FieldHeading]), ftsText(f[storeutil.FieldSymbol]),
		ftsText(f[storeutil.FieldPath]), ftsText(f[storeutil.FieldBody]))
	return err
}

const insertFTSQuery = `INSERT INTO chunks_fts(rowid, heading, symbol, path, body) VALUES (?,?,?,?,?)`

func insertChunks(ctx context.Context, tx *sql.Tx, chunks []knowledge.Chunk) error {
	if len(chunks) == 0 {
		return nil
	}
	ins, err := tx.PrepareContext(ctx, `INSERT INTO chunks(`+chunkCols+`) VALUES (?,?,?,?,?,?,?,?,?,?)`)
	if err != nil {
		return fmt.Errorf("prepare chunk insert: %w", err)
	}
	defer ins.Close()
	fts, err := tx.PrepareContext(ctx, insertFTSQuery)
	if err != nil {
		return fmt.Errorf("prepare fts insert: %w", err)
	}
	defer fts.Close()
	for _, c := range chunks {
		heading, err := json.Marshal(c.Heading)
		if err != nil {
			return fmt.Errorf("encode heading: %w", err)
		}
		res, err := ins.ExecContext(ctx, c.ID[:], string(c.Doc), c.Ord, string(heading), c.Symbol,
			c.Lines[0], c.Lines[1], c.Text, c.Hash[:], c.Tokens)
		if err != nil {
			return fmt.Errorf("insert chunk %s (ord %d): %w", c.ID, c.Ord, err)
		}
		rid, err := res.LastInsertId()
		if err != nil {
			return fmt.Errorf("insert chunk %s: %w", c.ID, err)
		}
		if err := insertFTS(ctx, fts, rid, c); err != nil {
			return fmt.Errorf("index chunk %s: %w", c.ID, err)
		}
	}
	return nil
}

func insertEdges(ctx context.Context, tx *sql.Tx, edges []knowledge.Edge) error {
	if len(edges) == 0 {
		return nil
	}
	stmt, err := tx.PrepareContext(ctx, `INSERT INTO edges(src, dst, kind, weight, source) VALUES (?,?,?,?,?)
ON CONFLICT(src, dst, kind, source) DO UPDATE SET weight = max(weight, excluded.weight)`)
	if err != nil {
		return fmt.Errorf("prepare edge insert: %w", err)
	}
	defer stmt.Close()
	for _, e := range edges {
		if _, err := stmt.ExecContext(ctx, string(e.From), string(e.To), int64(e.Kind), float64(e.Weight), string(e.Source)); err != nil {
			return fmt.Errorf("insert edge %s→%s: %w", e.From, e.To, err)
		}
	}
	return nil
}
