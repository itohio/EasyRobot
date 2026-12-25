// Edge reads: neighbours, degree and node resolution.

package sqlite

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"strings"

	"github.com/itohio/EasyRobot/x/knowledge"
	"github.com/itohio/EasyRobot/x/knowledge/internal/storeutil"
)

// Neighbors returns edges touching any seed, of the given kinds (all when
// empty), at most limit per seed (no limit when <= 0). Each seed's edges
// are ordered by Weight desc, then the other endpoint, Kind, Source; seeds
// follow input order and an edge already reported for an earlier seed is
// skipped without counting towards the limit.
func (s *Store) Neighbors(ctx context.Context, from []knowledge.NodeID, kinds []knowledge.EdgeKind, dir knowledge.Direction, limit int) ([]knowledge.Edge, error) {
	if err := s.acquire(); err != nil {
		return nil, err
	}
	defer s.release()
	var where string
	switch dir {
	case knowledge.Out:
		where = `src = ?1`
	case knowledge.In:
		where = `dst = ?1`
	case knowledge.Both:
		where = `(src = ?1 OR dst = ?1)`
	default:
		return nil, fmt.Errorf("sqlite: neighbors: invalid direction %d", dir)
	}
	query := `SELECT src, dst, kind, weight, source, CASE WHEN src = ?1 THEN dst ELSE src END AS other
FROM edges WHERE ` + where
	var kindArgs []any
	if len(kinds) > 0 {
		query += ` AND kind IN (` + strings.TrimSuffix(strings.Repeat("?,", len(kinds)), ",") + `)`
		for _, k := range kinds {
			kindArgs = append(kindArgs, int64(k))
		}
	}
	query += ` ORDER BY weight DESC, other, kind, source, src, dst`

	var out []knowledge.Edge
	reported := map[knowledge.Edge]struct{}{}
	for _, seed := range storeutil.UniqueNodes(from) {
		args := append([]any{string(seed)}, kindArgs...)
		if err := s.seedEdges(ctx, query, args, limit, reported, &out); err != nil {
			return nil, fmt.Errorf("sqlite: neighbors of %q: %w", seed, err)
		}
	}
	return out, nil
}

func (s *Store) seedEdges(ctx context.Context, query string, args []any, limit int, reported map[knowledge.Edge]struct{}, out *[]knowledge.Edge) error {
	rows, err := s.db.QueryContext(ctx, query, args...)
	if err != nil {
		return err
	}
	defer rows.Close()
	taken := 0
	for (limit <= 0 || taken < limit) && rows.Next() {
		var (
			e                     knowledge.Edge
			src, dst, other, from string
			kind                  int64
			weight                float64
		)
		if err := rows.Scan(&src, &dst, &kind, &weight, &from, &other); err != nil {
			return err
		}
		e = knowledge.Edge{From: knowledge.NodeID(src), To: knowledge.NodeID(dst), Kind: knowledge.EdgeKind(kind), Weight: float32(weight), Source: knowledge.DocID(from)}
		key := e
		key.Weight = 0
		if _, dup := reported[key]; dup {
			continue
		}
		reported[key] = struct{}{}
		*out = append(*out, e)
		taken++
	}
	return rows.Err()
}

// Degree counts edges touching n in either direction; a self-loop counts
// once.
func (s *Store) Degree(ctx context.Context, n knowledge.NodeID) (int, error) {
	if err := s.acquire(); err != nil {
		return 0, err
	}
	defer s.release()
	var d int
	if err := s.db.QueryRowContext(ctx, `SELECT count(*) FROM edges WHERE src = ?1 OR dst = ?1`, string(n)).Scan(&d); err != nil {
		return 0, fmt.Errorf("sqlite: degree of %q: %w", n, err)
	}
	return d, nil
}

// Resolve maps a doc: node to itself when the document is indexed, and any
// other node to the smallest DocID asserting a Defines edge to it.
func (s *Store) Resolve(ctx context.Context, n knowledge.NodeID) (knowledge.DocID, bool, error) {
	if err := s.acquire(); err != nil {
		return "", false, err
	}
	defer s.release()
	var (
		doc sql.NullString
		err error
	)
	if n.Kind() == knowledge.NodeDoc {
		err = s.db.QueryRowContext(ctx, `SELECT id FROM docs WHERE id = ?`, n.Value()).Scan(&doc)
	} else {
		err = s.db.QueryRowContext(ctx, `SELECT min(source) FROM edges WHERE dst = ? AND kind = ?`,
			string(n), int64(knowledge.Defines)).Scan(&doc)
	}
	if errors.Is(err, sql.ErrNoRows) {
		return "", false, nil
	}
	if err != nil {
		return "", false, fmt.Errorf("sqlite: resolve %q: %w", n, err)
	}
	if !doc.Valid {
		return "", false, nil
	}
	return knowledge.DocID(doc.String), true, nil
}
