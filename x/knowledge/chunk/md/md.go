// Package md is the Markdown chunker: it splits a document into heading
// sections with breadcrumbs and exact line spans, parses flat YAML-ish
// frontmatter, and extracts ids, tags, wikilinks and relative Markdown links.
package md

import (
	"path/filepath"
	"strings"

	"github.com/itohio/EasyRobot/x/knowledge"
)

const (
	defaultMaxTokens = 800
	defaultMinTokens = 12
)

// Option configures a Chunker.
type Option func(*Chunker)

// WithMaxTokens sets the token count above which a section is split at
// blank lines (default 800). Values < 1 are ignored.
func WithMaxTokens(n int) Option {
	return func(c *Chunker) {
		if n > 0 {
			c.maxTokens = n
		}
	}
}

// WithMinTokens sets the body token count below which a section is merged
// into the following sibling or child section (default 12). Values < 0 are
// ignored; 0 disables merging.
func WithMinTokens(n int) Option {
	return func(c *Chunker) {
		if n >= 0 {
			c.minTokens = n
		}
	}
}

// Chunker splits Markdown files. It is immutable after New and safe for
// concurrent use.
type Chunker struct {
	maxTokens int
	minTokens int
}

var _ knowledge.Chunker = (*Chunker)(nil)

// New returns a Markdown chunker.
func New(opts ...Option) *Chunker {
	c := &Chunker{maxTokens: defaultMaxTokens, minTokens: defaultMinTokens}
	for _, o := range opts {
		o(c)
	}
	return c
}

// Accepts reports whether p has a .md or .markdown extension.
func (c *Chunker) Accepts(p string) bool {
	switch strings.ToLower(filepath.Ext(p)) {
	case ".md", ".markdown":
		return true
	}
	return false
}

// section is a heading section before merging and splitting; line indexes
// are 0-based inclusive.
type section struct {
	level      int // 0 for the preamble
	crumbs     []string
	start, end int
	body       int // tokens excluding the heading line
}

// Chunk splits src into heading sections and extracts edges and links.
func (c *Chunker) Chunk(d knowledge.Doc, src []byte) (knowledge.ChunkResult, error) {
	lines := splitLines(string(src))
	props, lists, bodyStart := parseFrontmatter(lines)
	code := fencedLines(lines, bodyStart)

	heads := findHeadings(lines, code, bodyStart)
	res := knowledge.ChunkResult{Props: props, Title: docTitle(props, heads, d)}
	secs := rawSections(res.Title, heads, bodyStart, len(lines))
	secs = trimSections(lines, secs)
	secs = mergeTinySections(secs, c.minTokens)
	c.emitSections(&res, d.ID, lines, code, secs)

	res.Edges, res.Links = extract(d.ID, lines, code, bodyStart, props, lists)
	return res, nil
}
