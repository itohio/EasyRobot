// Package sqlite is a persistent knowledge.Store in one SQLite file, using
// the pure-Go modernc.org/sqlite driver: catalog, chunks, an FTS5 index
// ranked with bm25() and per-column weights, and an edges table. File
// databases use WAL, foreign keys and a busy timeout; ":memory:" opens a
// private in-memory database on a single connection.
package sqlite

import (
	"context"
	"database/sql"
	"fmt"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/itohio/EasyRobot/x/knowledge"
	_ "modernc.org/sqlite"
)

// MemoryPath opens a private in-memory database.
const MemoryPath = ":memory:"

// Option configures Open.
type Option func(*config)

type config struct {
	busyTimeout time.Duration
}

// WithBusyTimeout sets how long a connection waits for a lock held by
// another connection or process before failing (default 5s).
func WithBusyTimeout(d time.Duration) Option {
	return func(c *config) { c.busyTimeout = d }
}

// Store is a SQLite-backed knowledge.Store, safe for concurrent use.
// Writers are serialised in-process and each write method is one
// transaction; readers run concurrently (WAL) on file databases.
type Store struct {
	db   *sql.DB
	path string

	wmu sync.Mutex // serialises writers

	mu     sync.RWMutex // read-held by every operation; Close takes it
	closed bool
}

var _ knowledge.Store = (*Store)(nil)

// Open opens or creates the database at path (MemoryPath for an in-memory
// database) and migrates its schema.
func Open(path string, opts ...Option) (*Store, error) {
	cfg := config{busyTimeout: 5 * time.Second}
	for _, o := range opts {
		o(&cfg)
	}
	if path == "" || strings.ContainsRune(path, '?') {
		return nil, fmt.Errorf("sqlite: invalid path %q", path)
	}
	q := fmt.Sprintf("?_txlock=immediate&_pragma=busy_timeout(%d)&_pragma=foreign_keys(1)", cfg.busyTimeout.Milliseconds())
	mem := path == MemoryPath
	if !mem {
		q += "&_pragma=journal_mode(WAL)&_pragma=synchronous(NORMAL)"
	}
	db, err := sql.Open("sqlite", path+q)
	if err != nil {
		return nil, fmt.Errorf("sqlite: open %s: %w", path, err)
	}
	n := max(4, runtime.GOMAXPROCS(0))
	if mem {
		n = 1 // every connection would be a separate database
	}
	db.SetMaxOpenConns(n)
	db.SetMaxIdleConns(n)
	if err := migrate(context.Background(), db); err != nil {
		_ = db.Close()
		return nil, fmt.Errorf("sqlite: open %s: %w", path, err)
	}
	return &Store{db: db, path: path}, nil
}

// Close closes the database. Further calls return knowledge.ErrClosed;
// closing twice is harmless.
func (s *Store) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil
	}
	s.closed = true
	if err := s.db.Close(); err != nil {
		return fmt.Errorf("sqlite: close: %w", err)
	}
	return nil
}

func (s *Store) acquire() error {
	s.mu.RLock()
	if s.closed {
		s.mu.RUnlock()
		return knowledge.ErrClosed
	}
	return nil
}

func (s *Store) release() { s.mu.RUnlock() }

// write runs fn in one transaction and bumps the generation on success.
func (s *Store) write(ctx context.Context, op string, fn func(tx *sql.Tx) error) error {
	if err := s.acquire(); err != nil {
		return err
	}
	defer s.release()
	s.wmu.Lock()
	defer s.wmu.Unlock()
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("sqlite: %s: begin: %w", op, err)
	}
	if err := fn(tx); err != nil {
		_ = tx.Rollback()
		return fmt.Errorf("sqlite: %s: %w", op, err)
	}
	if _, err := tx.ExecContext(ctx, `UPDATE meta SET v = v + 1 WHERE k = 'generation'`); err != nil {
		_ = tx.Rollback()
		return fmt.Errorf("sqlite: %s: bump generation: %w", op, err)
	}
	if err := tx.Commit(); err != nil {
		return fmt.Errorf("sqlite: %s: commit: %w", op, err)
	}
	return nil
}

// --- Catalog ---

// --- LexicalIndex ---

// --- GraphStore ---

// --- Writer ---

// --- write helpers; run inside a transaction ---
