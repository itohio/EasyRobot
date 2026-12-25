// Chunk reads and lexical search: chunk rows, SearchLex, its query building and match reporting.

package sqlite

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/itohio/EasyRobot/x/knowledge"
	"github.com/itohio/EasyRobot/x/knowledge/internal/storeutil"
	"github.com/itohio/EasyRobot/x/knowledge/token"
)

const chunkCols = `id, doc, ord, heading, symbol, l0, l1, text, hash, tokens`

func scanChunk(r scanner) (knowledge.Chunk, error) {
	var (
		c            knowledge.Chunk
		id, hash     []byte
		doc, heading string
	)
	if err := r.Scan(&id, &doc, &c.Ord, &heading, &c.Symbol, &c.Lines[0], &c.Lines[1], &c.Text, &hash, &c.Tokens); err != nil {
		return knowledge.Chunk{}, err
	}
	if len(id) != len(c.ID) {
		return knowledge.Chunk{}, fmt.Errorf("chunk id has %d bytes", len(id))
	}
	copy(c.ID[:], id)
	c.Doc = knowledge.DocID(doc)
	if err := copyHash(&c.Hash, hash); err != nil {
		return knowledge.Chunk{}, fmt.Errorf("chunk %s: %w", c.ID, err)
	}
	if err := json.Unmarshal([]byte(heading), &c.Heading); err != nil {
		return knowledge.Chunk{}, fmt.Errorf("chunk %s heading: %w", c.ID, err)
	}
	return c, nil
}

// GetChunk returns the chunk with id.
func (s *Store) GetChunk(ctx context.Context, id knowledge.ChunkID) (knowledge.Chunk, bool, error) {
	if err := s.acquire(); err != nil {
		return knowledge.Chunk{}, false, err
	}
	defer s.release()
	c, err := scanChunk(s.db.QueryRowContext(ctx, `SELECT `+chunkCols+` FROM chunks WHERE id = ?`, id[:]))
	if errors.Is(err, sql.ErrNoRows) {
		return knowledge.Chunk{}, false, nil
	}
	if err != nil {
		return knowledge.Chunk{}, false, fmt.Errorf("sqlite: get chunk %s: %w", id, err)
	}
	return c, true, nil
}

// DocChunks returns the chunks of doc ordered by Ord.
func (s *Store) DocChunks(ctx context.Context, doc knowledge.DocID) ([]knowledge.Chunk, error) {
	if err := s.acquire(); err != nil {
		return nil, err
	}
	defer s.release()
	rows, err := s.db.QueryContext(ctx, `SELECT `+chunkCols+` FROM chunks WHERE doc = ? ORDER BY ord, id`, string(doc))
	if err != nil {
		return nil, fmt.Errorf("sqlite: chunks of %q: %w", doc, err)
	}
	defer rows.Close()
	var out []knowledge.Chunk
	for rows.Next() {
		c, err := scanChunk(rows)
		if err != nil {
			return nil, fmt.Errorf("sqlite: chunks of %q: %w", doc, err)
		}
		out = append(out, c)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("sqlite: chunks of %q: %w", doc, err)
	}
	return out, nil
}

// SearchLex ranks chunks containing any query term (OR semantics) with
// FTS5 bm25() and column weights heading 3, symbol 3, path 2, body 1;
// Score is -bm25 (higher is better). Filter f is part of the SQL WHERE
// clause, so it applies before LIMIT k. k <= 0 or a query without valid
// terms yields no hits. Ties are broken by DocID, then Ord.
func (s *Store) SearchLex(ctx context.Context, q knowledge.LexQuery, k int, f knowledge.Filter) ([]knowledge.ChunkHit, error) {
	if err := s.acquire(); err != nil {
		return nil, err
	}
	defer s.release()
	terms := storeutil.QueryTerms(q.Terms)
	if k <= 0 || len(terms) == 0 {
		return nil, nil
	}
	w := storeutil.Weights
	var sb strings.Builder
	fmt.Fprintf(&sb, `SELECT c.id, c.doc, c.ord, c.heading, c.symbol, c.text, -bm25(chunks_fts, %g, %g, %g, %g) AS score
FROM chunks_fts JOIN chunks c ON c.rid = chunks_fts.rowid JOIN docs d ON d.id = c.doc
WHERE chunks_fts MATCH ?`, w[0], w[1], w[2], w[3])
	args := []any{matchExpr(terms)}
	args = appendFilter(&sb, args, f)
	sb.WriteString(`
ORDER BY score DESC, c.doc, c.ord, c.id
LIMIT ?`)
	args = append(args, k)

	rows, err := s.db.QueryContext(ctx, sb.String(), args...)
	if err != nil {
		return nil, fmt.Errorf("sqlite: search: %w", err)
	}
	defer rows.Close()
	var hits []knowledge.ChunkHit
	for rows.Next() {
		var (
			c       knowledge.Chunk
			id      []byte
			doc     string
			heading string
			score   float64
		)
		if err := rows.Scan(&id, &doc, &c.Ord, &heading, &c.Symbol, &c.Text, &score); err != nil {
			return nil, fmt.Errorf("sqlite: search: %w", err)
		}
		copy(c.ID[:], id)
		c.Doc = knowledge.DocID(doc)
		if err := json.Unmarshal([]byte(heading), &c.Heading); err != nil {
			return nil, fmt.Errorf("sqlite: search: chunk %s heading: %w", c.ID, err)
		}
		hits = append(hits, knowledge.ChunkHit{Chunk: c.ID, Doc: c.Doc, Score: score, Matched: matched(terms, c)})
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("sqlite: search: %w", err)
	}
	return hits, nil
}

// matchExpr ORs the terms as quoted FTS5 strings.
func matchExpr(terms []string) string {
	var sb strings.Builder
	for i, t := range terms {
		if i > 0 {
			sb.WriteString(" OR ")
		}
		sb.WriteByte('"')
		sb.WriteString(strings.ReplaceAll(t, `"`, `""`))
		sb.WriteByte('"')
	}
	return sb.String()
}

// appendFilter adds f's conditions on docs d to the WHERE clause in sb.
// Prefixes match like knowledge.Filter.Match: the id itself or anything
// below it; [p+"/", p+"0") is that range in byte order ('0' follows '/').
func appendFilter(sb *strings.Builder, args []any, f knowledge.Filter) []any {
	if len(f.In) > 0 {
		sb.WriteString("\n  AND (")
		for i, p := range f.In {
			p = strings.TrimSuffix(p, "/")
			if i > 0 {
				sb.WriteString(" OR ")
			}
			sb.WriteString("d.id = ? OR (d.id >= ? AND d.id < ?)")
			args = append(args, p, p+"/", p+"0")
		}
		sb.WriteString(")")
	}
	in := func(col string, vals []string, not bool) {
		if len(vals) == 0 {
			return
		}
		op := "IN"
		if not {
			op = "NOT IN"
		}
		fmt.Fprintf(sb, "\n  AND %s %s (%s)", col, op, strings.TrimSuffix(strings.Repeat("?,", len(vals)), ","))
		for _, v := range vals {
			args = append(args, v)
		}
	}
	in("d.kind", f.Kinds, false)
	in("d.scope", f.Scopes, false)
	not := make([]string, len(f.Not))
	for i, id := range f.Not {
		not[i] = string(id)
	}
	in("d.id", not, true)
	return args
}

// matched returns the query terms present in any lexical field of c.
func matched(terms []string, c knowledge.Chunk) []string {
	have := map[string]struct{}{}
	for _, text := range storeutil.FieldTexts(c) {
		for _, t := range token.Tokens(text) {
			have[t] = struct{}{}
		}
	}
	var out []string
	for _, t := range terms {
		if _, ok := have[t]; ok {
			out = append(out, t)
		}
	}
	return out
}
