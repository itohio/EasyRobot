// Re-keying a document: moveDoc and its steps (read chunks, check ids, re-key rows, chunks, edges).

package sqlite

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/itohio/EasyRobot/x/knowledge"
	"github.com/itohio/EasyRobot/x/knowledge/internal/storeutil"
)

// moveDoc re-keys from as to.ID; the target id is known to be free.
func moveDoc(ctx context.Context, tx *sql.Tx, from knowledge.DocID, to knowledge.Doc) error {
	chunks, err := readMovedChunks(ctx, tx, from)
	if err != nil {
		return err
	}
	if err := checkRekeyedIDs(ctx, tx, from, to.ID, chunks); err != nil {
		return err
	}
	// Park the old ids (a TEXT never equals a BLOB id), so re-keying one
	// chunk cannot hit another moved chunk's old id.
	if _, err := tx.ExecContext(ctx, `UPDATE chunks SET id = CAST(rid AS TEXT) WHERE doc = ?`, string(from)); err != nil {
		return fmt.Errorf("park chunk ids: %w", err)
	}

	if _, err := tx.ExecContext(ctx, `DELETE FROM chunks_fts WHERE rowid IN (SELECT rid FROM chunks WHERE doc = ?)`, string(from)); err != nil {
		return fmt.Errorf("delete fts rows: %w", err)
	}
	if err := rekeyDocRow(ctx, tx, from, to); err != nil {
		return err
	}
	if err := rekeyChunks(ctx, tx, to.ID, chunks); err != nil {
		return err
	}
	return rekeyEdges(ctx, tx, from, to.ID)
}

// movedChunk is a chunk row of the document being moved, with its row id.
type movedChunk struct {
	rid   int64
	chunk knowledge.Chunk
}

// readMovedChunks reads the ord, heading, symbol and text of every chunk of from.
func readMovedChunks(ctx context.Context, tx *sql.Tx, from knowledge.DocID) ([]movedChunk, error) {
	rows, err := tx.QueryContext(ctx, `SELECT rid, ord, heading, symbol, text FROM chunks WHERE doc = ?`, string(from))
	if err != nil {
		return nil, fmt.Errorf("read chunks: %w", err)
	}
	var chunks []movedChunk
	for rows.Next() {
		var (
			m       movedChunk
			heading string
		)
		if err := rows.Scan(&m.rid, &m.chunk.Ord, &heading, &m.chunk.Symbol, &m.chunk.Text); err != nil {
			rows.Close()
			return nil, fmt.Errorf("read chunks: %w", err)
		}
		if err := json.Unmarshal([]byte(heading), &m.chunk.Heading); err != nil {
			rows.Close()
			return nil, fmt.Errorf("read chunks: heading: %w", err)
		}
		chunks = append(chunks, m)
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("read chunks: %w", err)
	}
	return chunks, nil
}

// checkRekeyedIDs refuses moves whose re-keyed chunk ids coincide or belong to a third
// document; the caller's transaction rolls back, so nothing changes.
func checkRekeyedIDs(ctx context.Context, tx *sql.Tx, from, to knowledge.DocID, chunks []movedChunk) error {
	seen := make(map[knowledge.ChunkID]bool, len(chunks))
	for _, m := range chunks {
		nid := knowledge.NewChunkID(to, m.chunk.Ord, m.chunk.Text)
		if seen[nid] {
			return fmt.Errorf("chunks at ord %d re-key to the same id %s", m.chunk.Ord, nid)
		}
		seen[nid] = true
		var owner string
		err := tx.QueryRowContext(ctx, `SELECT doc FROM chunks WHERE id = ? AND doc <> ?`, nid[:], string(from)).Scan(&owner)
		if err == nil {
			return fmt.Errorf("chunk %d re-keys to id %s of %q", m.chunk.Ord, nid, owner)
		}
		if !errors.Is(err, sql.ErrNoRows) {
			return fmt.Errorf("check chunk ids: %w", err)
		}
	}
	return nil
}

// rekeyDocRow re-keys the catalog row; ON UPDATE CASCADE moves chunks.doc along.
func rekeyDocRow(ctx context.Context, tx *sql.Tx, from knowledge.DocID, to knowledge.Doc) error {
	args, err := docArgs(to)
	if err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx, `UPDATE docs SET id = ?, scope = ?, path = ?, kind = ?, title = ?, size = ?,
	mtime_s = ?, mtime_ns = ?, hash = ?, props = ?, weight = ? WHERE id = ?`, append(args, string(from))...); err != nil {
		return fmt.Errorf("re-key doc: %w", err)
	}
	return nil
}

// rekeyChunks gives each moved chunk its id under to and re-indexes it.
func rekeyChunks(ctx context.Context, tx *sql.Tx, to knowledge.DocID, chunks []movedChunk) error {
	if len(chunks) == 0 {
		return nil
	}
	upd, err := tx.PrepareContext(ctx, `UPDATE chunks SET id = ? WHERE rid = ?`)
	if err != nil {
		return fmt.Errorf("prepare chunk re-key: %w", err)
	}
	defer upd.Close()
	fts, err := tx.PrepareContext(ctx, insertFTSQuery)
	if err != nil {
		return fmt.Errorf("prepare fts insert: %w", err)
	}
	defer fts.Close()
	for _, m := range chunks {
		c := storeutil.RekeyChunk(m.chunk, to)
		if _, err := upd.ExecContext(ctx, c.ID[:], m.rid); err != nil {
			return fmt.Errorf("re-key chunk %d: %w", c.Ord, err)
		}
		if err := insertFTS(ctx, fts, m.rid, c); err != nil {
			return fmt.Errorf("index chunk %d: %w", c.Ord, err)
		}
	}
	return nil
}

// rekeyEdges copies every edge naming the old doc (as source or endpoint) with the new
// names, merging collisions, then drops the originals. Copies never name the old doc,
// so the delete only hits originals.
func rekeyEdges(ctx context.Context, tx *sql.Tx, from, to knowledge.DocID) error {
	oldNode, newNode := string(knowledge.DocNode(from)), string(knowledge.DocNode(to))
	if _, err := tx.ExecContext(ctx, `INSERT INTO edges(src, dst, kind, weight, source)
SELECT CASE WHEN src = ?1 THEN ?2 ELSE src END,
       CASE WHEN dst = ?1 THEN ?2 ELSE dst END,
       kind, weight,
       CASE WHEN source = ?3 THEN ?4 ELSE source END
FROM edges WHERE source = ?3 OR src = ?1 OR dst = ?1
ON CONFLICT(src, dst, kind, source) DO UPDATE SET weight = max(weight, excluded.weight)`,
		oldNode, newNode, string(from), string(to)); err != nil {
		return fmt.Errorf("re-key edges: %w", err)
	}
	if _, err := tx.ExecContext(ctx, `DELETE FROM edges WHERE source = ?3 OR src = ?1 OR dst = ?1`,
		oldNode, newNode, string(from)); err != nil {
		return fmt.Errorf("drop re-keyed edges: %w", err)
	}
	return nil
}
