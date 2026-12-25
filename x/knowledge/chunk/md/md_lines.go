// Line-level helpers: oversized section splitting, fences, indentation, headings and frontmatter.

package md

import (
	"path"
	"path/filepath"
	"strings"

	"github.com/itohio/EasyRobot/x/knowledge"
	"github.com/itohio/EasyRobot/x/knowledge/token"
)

// splitSection returns 0-based inclusive line ranges covering [start, end]
// whose token counts do not exceed max where possible. Splits happen at
// blank lines outside fenced code; a single block over max is split at
// line boundaries.
func splitSection(lines []string, code []bool, start, end, max int) [][2]int {
	total := 0
	for i := start; i <= end; i++ {
		total += token.Count(lines[i])
	}
	if total <= max {
		return [][2]int{{start, end}}
	}
	// Blocks: maximal runs of lines not separated by a blank line outside
	// fences.
	type block struct{ a, b, tok int }
	var blocks []block
	for i := start; i <= end; {
		if isBlank(lines[i]) && !code[i] {
			i++
			continue
		}
		bl := block{a: i, b: i}
		for i <= end && !(isBlank(lines[i]) && !code[i]) {
			bl.b = i
			bl.tok += token.Count(lines[i])
			i++
		}
		blocks = append(blocks, bl)
	}
	var out [][2]int
	cur, curTok := [2]int{-1, -1}, 0
	push := func(a, b, tok int) {
		if cur[0] >= 0 && curTok+tok > max {
			out = append(out, cur)
			cur, curTok = [2]int{-1, -1}, 0
		}
		if cur[0] < 0 {
			cur[0] = a
		}
		cur[1] = b
		curTok += tok
	}
	for _, bl := range blocks {
		if bl.tok <= max {
			push(bl.a, bl.b, bl.tok)
			continue
		}
		for i := bl.a; i <= bl.b; i++ {
			push(i, i, token.Count(lines[i]))
		}
	}
	if cur[0] >= 0 {
		out = append(out, cur)
	}
	return out
}

// fencedLines marks lines that belong to fenced code blocks (``` or ~~~),
// delimiters included. An unclosed fence runs to the end of the file.
func fencedLines(lines []string, from int) []bool {
	code := make([]bool, len(lines))
	var fc byte
	fn := 0
	for i := from; i < len(lines); i++ {
		t, ok := trimIndent(lines[i])
		if fn == 0 {
			if ok && len(t) >= 3 && (t[0] == '`' || t[0] == '~') {
				if n := runLen([]byte(t), 0, t[0]); n >= 3 && (t[0] == '~' || !strings.Contains(t[n:], "`")) {
					fc, fn = t[0], n
					code[i] = true
				}
			}
			continue
		}
		code[i] = true
		if ok && len(t) >= fn && t[0] == fc {
			if n := runLen([]byte(t), 0, fc); n >= fn && strings.TrimSpace(t[n:]) == "" {
				fn = 0
			}
		}
	}
	return code
}

// trimIndent strips up to three leading spaces; ok is false when the line
// is indented by four or more (an indented code line).
func trimIndent(s string) (string, bool) {
	n := 0
	for n < len(s) && s[n] == ' ' {
		n++
	}
	if n > 3 {
		return s, false
	}
	return s[n:], true
}

// parseATX parses an ATX heading line.
func parseATX(s string) (level int, text string, ok bool) {
	t, ok := trimIndent(s)
	if !ok {
		return 0, "", false
	}
	level = runLen([]byte(t), 0, '#')
	if level < 1 || level > 6 {
		return 0, "", false
	}
	rest := t[level:]
	if rest != "" && rest[0] != ' ' && rest[0] != '\t' {
		return 0, "", false
	}
	rest = strings.TrimSpace(rest)
	// Optional closing sequence: spaces then #s.
	if k := strings.TrimRight(rest, "#"); k != rest && (k == "" || strings.HasSuffix(k, " ") || strings.HasSuffix(k, "\t")) {
		rest = strings.TrimSpace(k)
	}
	return level, rest, true
}

// parseFrontmatter parses a leading --- block of flat "key: value" lines,
// inline lists "key: [a, b]" and block lists ("key:" then "- a" lines).
// It returns every key's value (lists joined with ","), the list items by
// key, and the index of the first line after the block.
func parseFrontmatter(lines []string) (map[string]string, map[string][]string, int) {
	props := map[string]string{}
	lists := map[string][]string{}
	if len(lines) == 0 || strings.TrimSpace(lines[0]) != "---" {
		return props, lists, 0
	}
	end := -1
	for i := 1; i < len(lines); i++ {
		if t := strings.TrimSpace(lines[i]); t == "---" || t == "..." {
			end = i
			break
		}
	}
	if end < 0 {
		return props, lists, 0
	}
	last := ""
	for _, l := range lines[1:end] {
		t := strings.TrimSpace(l)
		if t == "" || strings.HasPrefix(t, "#") {
			continue
		}
		if t == "-" || strings.HasPrefix(t, "- ") {
			if last != "" {
				if item := unquote(strings.TrimSpace(strings.TrimPrefix(t, "-"))); item != "" {
					lists[last] = append(lists[last], item)
					props[last] = strings.Join(lists[last], ",")
				}
			}
			continue
		}
		if l[0] == ' ' || l[0] == '\t' { // nested structure: unsupported
			continue
		}
		k, v, ok := strings.Cut(t, ":")
		k = strings.TrimSpace(k)
		if !ok || k == "" {
			last = ""
			continue
		}
		v = strings.TrimSpace(v)
		last = ""
		switch {
		case v == "":
			props[k] = ""
			last = k
		case strings.HasPrefix(v, "[") && strings.HasSuffix(v, "]"):
			items := []string{}
			for _, it := range strings.Split(v[1:len(v)-1], ",") {
				if it = unquote(strings.TrimSpace(it)); it != "" {
					items = append(items, it)
				}
			}
			lists[k] = items
			props[k] = strings.Join(items, ",")
		default:
			props[k] = unquote(v)
		}
	}
	return props, lists, end + 1
}

func unquote(s string) string {
	if len(s) >= 2 && (s[0] == '"' || s[0] == '\'') && s[len(s)-1] == s[0] {
		return s[1 : len(s)-1]
	}
	return s
}

// splitLines splits s into lines without terminators ("\n" or "\r\n"); a
// trailing newline does not start an extra line.
func splitLines(s string) []string {
	if s == "" {
		return nil
	}
	lines := strings.Split(strings.TrimSuffix(s, "\n"), "\n")
	for i, l := range lines {
		lines[i] = strings.TrimSuffix(l, "\r")
	}
	return lines
}

func isBlank(s string) bool { return strings.TrimSpace(s) == "" }

// baseName is the document's file name without extension.
func baseName(d knowledge.Doc) string {
	b := path.Base(string(d.ID))
	if d.ID == "" {
		b = filepath.Base(d.Path)
	}
	return strings.TrimSuffix(b, path.Ext(b))
}
