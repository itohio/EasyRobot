// Extracting links and tags from a section, skipping inline code.

package md

import (
	"net/url"
	"regexp"
	"sort"
	"strings"
	"unicode"

	"github.com/itohio/EasyRobot/x/knowledge"
	"github.com/itohio/EasyRobot/x/knowledge/token"
)

// extract finds Defines/Tagged/Mentions edges and raw links.
func extract(doc knowledge.DocID, lines []string, code []bool, bodyStart int, props map[string]string, lists map[string][]string) ([]knowledge.Edge, []knowledge.Link) {
	from := knowledge.DocNode(doc)
	var edges []knowledge.Edge
	seen := map[knowledge.NodeID]bool{}
	add := func(kind knowledge.EdgeKind, to knowledge.NodeID) {
		if seen[to] {
			return
		}
		seen[to] = true
		edges = append(edges, knowledge.Edge{From: from, To: to, Kind: kind, Weight: 1, Source: doc})
	}

	ownID := ""
	if id := strings.TrimSpace(props["id"]); token.IsID(id) {
		ownID = strings.ToUpper(id)
		add(knowledge.Defines, knowledge.IDNode(id))
	}

	tags, isList := lists["tags"]
	if !isList {
		tags = strings.FieldsFunc(props["tags"], func(r rune) bool { return r == ',' || unicode.IsSpace(r) })
	}
	for _, t := range tags {
		if t = strings.TrimPrefix(strings.TrimSpace(t), "#"); t != "" {
			add(knowledge.Tagged, knowledge.TagNode(t))
		}
	}

	var links []knowledge.Link
	var mentions []string
	for i := bodyStart; i < len(lines); i++ {
		if code[i] {
			continue
		}
		mentions = append(mentions, token.IDs(lines[i])...)
		prose := stripInlineCode(lines[i])
		for _, t := range inlineTags(prose) {
			add(knowledge.Tagged, knowledge.TagNode(t))
		}
		links = append(links, lineLinks(prose, i+1)...)
	}
	for _, id := range mentions {
		if id != ownID {
			add(knowledge.Mentions, knowledge.IDNode(id))
		}
	}
	return edges, links
}

var (
	wikiRe   = regexp.MustCompile(`!?\[\[([^\[\]\n]+)\]\]`)
	mdLinkRe = regexp.MustCompile(`!?\[[^\]]*\]\(\s*(<[^>]*>|[^)\s]*)(?:\s+(?:"[^"]*"|'[^']*'))?\s*\)`)
	schemeRe = regexp.MustCompile(`^[A-Za-z][A-Za-z0-9+.\-]*:`)
)

// lineLinks returns the links of one prose line in column order.
func lineLinks(s string, line int) []knowledge.Link {
	type at struct {
		pos  int
		link knowledge.Link
	}
	var found []at
	for _, m := range wikiRe.FindAllStringSubmatchIndex(s, -1) {
		t := s[m[2]:m[3]]
		t, _, _ = strings.Cut(t, "|")
		t, _, _ = strings.Cut(t, "#")
		if t = strings.TrimSpace(t); t != "" {
			found = append(found, at{m[0], knowledge.Link{Target: t, Kind: knowledge.WikiLink, Line: line}})
		}
	}
	for _, m := range mdLinkRe.FindAllStringSubmatchIndex(s, -1) {
		t := strings.TrimSpace(s[m[2]:m[3]])
		t = strings.TrimSuffix(strings.TrimPrefix(t, "<"), ">")
		if t == "" || strings.HasPrefix(t, "#") || schemeRe.MatchString(t) {
			continue
		}
		t, _, _ = strings.Cut(t, "#")
		if u, err := url.PathUnescape(t); err == nil {
			t = u
		}
		if t = strings.TrimSpace(t); t != "" {
			found = append(found, at{m[0], knowledge.Link{Target: t, Kind: knowledge.MarkdownLink, Line: line}})
		}
	}
	sort.SliceStable(found, func(i, j int) bool { return found[i].pos < found[j].pos })
	out := make([]knowledge.Link, len(found))
	for i, f := range found {
		out[i] = f.link
	}
	return out
}

// inlineTags returns #tags in s: '#' at line start or after whitespace,
// followed by letters, digits, '_', '-' or '/', not all digits.
func inlineTags(s string) []string {
	var out []string
	rs := []rune(s)
	for i := 0; i < len(rs); i++ {
		if rs[i] != '#' || (i > 0 && !unicode.IsSpace(rs[i-1])) {
			continue
		}
		j := i + 1
		for j < len(rs) && (unicode.IsLetter(rs[j]) || unicode.IsDigit(rs[j]) || rs[j] == '_' || rs[j] == '-' || rs[j] == '/') {
			j++
		}
		tag := strings.TrimRight(string(rs[i+1:j]), "-/")
		i = j - 1
		if tag == "" || tag[0] == '-' || tag[0] == '/' {
			continue
		}
		if strings.IndexFunc(tag, func(r rune) bool { return !unicode.IsDigit(r) }) < 0 {
			continue
		}
		out = append(out, tag)
	}
	return out
}

// stripInlineCode blanks inline code spans (one or more backticks matched
// by an equal run) on a single line.
func stripInlineCode(s string) string {
	if !strings.Contains(s, "`") {
		return s
	}
	b := []byte(s)
	for i := 0; i < len(b); {
		if b[i] != '`' {
			i++
			continue
		}
		n := runLen(b, i, '`')
		closeAt := -1
		for j := i + n; j < len(b); {
			if b[j] != '`' {
				j++
				continue
			}
			m := runLen(b, j, '`')
			if m == n {
				closeAt = j
				break
			}
			j += m
		}
		if closeAt < 0 {
			i += n
			continue
		}
		for k := i; k < closeAt+n; k++ {
			b[k] = ' '
		}
		i = closeAt + n
	}
	return string(b)
}

func runLen(b []byte, i int, c byte) int {
	n := 0
	for i+n < len(b) && b[i+n] == c {
		n++
	}
	return n
}
