// Splitting a document into sections: headings, titles, trimming, merging and emitting.

package md

import (
	"crypto/sha256"
	"slices"
	"strings"

	"github.com/itohio/EasyRobot/x/knowledge"
	"github.com/itohio/EasyRobot/x/knowledge/token"
)

// heading is one ATX heading outside code fences; line is 0-based.
type heading struct {
	line, level int
	text        string
}

// findHeadings lists the ATX headings of lines[bodyStart:] that are not inside code.
func findHeadings(lines []string, code []bool, bodyStart int) []heading {
	var heads []heading
	for i := bodyStart; i < len(lines); i++ {
		if code[i] {
			continue
		}
		if lvl, txt, ok := parseATX(lines[i]); ok {
			heads = append(heads, heading{i, lvl, txt})
		}
	}
	return heads
}

// docTitle is the frontmatter title, else the first non-empty H1, else the file's base name.
func docTitle(props map[string]string, heads []heading, d knowledge.Doc) string {
	if title := strings.TrimSpace(props["title"]); title != "" {
		return title
	}
	for _, h := range heads {
		if h.level == 1 && h.text != "" {
			return h.text
		}
	}
	return baseName(d)
}

// rawSections cuts the body at every heading: a level-0 preamble first, then one section per heading with its breadcrumb.
func rawSections(title string, heads []heading, bodyStart, nLines int) []section {
	secs := []section{{level: 0, crumbs: []string{title}, start: bodyStart}}
	type frame struct {
		level int
		text  string
	}
	var stack []frame
	for _, h := range heads {
		secs[len(secs)-1].end = h.line - 1
		for len(stack) > 0 && stack[len(stack)-1].level >= h.level {
			stack = stack[:len(stack)-1]
		}
		stack = append(stack, frame{h.level, h.text})
		crumbs := make([]string, len(stack))
		for i, f := range stack {
			crumbs[i] = f.text
		}
		secs = append(secs, section{level: h.level, crumbs: crumbs, start: h.line})
	}
	secs[len(secs)-1].end = nLines - 1
	return secs
}

// trimSections trims blank lines off each section, drops empty ones and counts the body tokens (heading line excluded).
func trimSections(lines []string, secs []section) []section {
	kept := secs[:0]
	for i, s := range secs {
		for s.start <= s.end && isBlank(lines[s.start]) {
			s.start++
		}
		for s.end >= s.start && isBlank(lines[s.end]) {
			s.end--
		}
		if s.start > s.end {
			continue
		}
		from := s.start
		if i > 0 { // heading sections: exclude the heading line from the body
			from++
		}
		for j := from; j <= s.end; j++ {
			s.body += token.Count(lines[j])
		}
		kept = append(kept, s)
	}
	return kept
}

// mergeTinySections folds a section under minTokens into the following sibling or child.
func mergeTinySections(secs []section, minTokens int) []section {
	var merged []section
	carry, carryBody := -1, 0
	for i, s := range secs {
		if carry >= 0 {
			s.start, s.body = carry, s.body+carryBody
			carry, carryBody = -1, 0
		}
		if s.body < minTokens && i+1 < len(secs) && secs[i+1].level >= s.level {
			carry, carryBody = s.start, s.body
			continue
		}
		merged = append(merged, s)
	}
	return merged
}

// emitSections splits each section above maxTokens and appends its chunks to res.
func (c *Chunker) emitSections(res *knowledge.ChunkResult, doc knowledge.DocID, lines []string, code []bool, secs []section) {
	for _, s := range secs {
		for _, p := range splitSection(lines, code, s.start, s.end, c.maxTokens) {
			text := strings.Join(lines[p[0]:p[1]+1], "\n")
			ord := len(res.Chunks)
			res.Chunks = append(res.Chunks, knowledge.Chunk{
				ID:      knowledge.NewChunkID(doc, ord, text),
				Doc:     doc,
				Ord:     ord,
				Heading: slices.Clone(s.crumbs),
				Lines:   [2]int{p[0] + 1, p[1] + 1},
				Text:    text,
				Hash:    sha256.Sum256([]byte(text)),
				Tokens:  token.Count(text),
			})
		}
	}
}
