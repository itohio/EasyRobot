package md

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/knowledge"
)

// dumpResult renders every field of a ChunkResult except the derived ids, hashes and text.
func dumpResult(res knowledge.ChunkResult) string {
	var b strings.Builder
	fmt.Fprintf(&b, "title=%q\n", res.Title)
	keys := make([]string, 0, len(res.Props))
	for k := range res.Props {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	for _, k := range keys {
		fmt.Fprintf(&b, "prop %s=%q\n", k, res.Props[k])
	}
	for _, e := range res.Edges {
		fmt.Fprintf(&b, "edge kind=%d %s -> %s w=%v src=%s\n", e.Kind, e.From, e.To, e.Weight, e.Source)
	}
	for _, l := range res.Links {
		fmt.Fprintf(&b, "link %+v\n", l)
	}
	for _, c := range res.Chunks {
		fmt.Fprintf(&b, "chunk ord=%d heading=%q lines=%v tokens=%d\n", c.Ord, c.Heading, c.Lines, c.Tokens)
	}
	return b.String()
}

const charDoc = `---
title: Charted
tags: [a, b]
---
preamble text before any heading, long enough to count as a section on its own

# Top heading

intro of the top section with a [link](other.md) and a [[Wiki Page]] and an id ER-READ-1

## Tiny

x

## Bigger child

` + "```" + `
# not a heading
` + "```" + `

Some body words here so this section is above the tiny-section threshold limit.

### Deep

deeper body words here so this section is also above the minimum token count.

# Second top

#tagged words and more words to pad out this final section so that it is not merged away.

####### seven hashes is not a heading

closing paragraph with enough words to need the split at the blank line boundary here.

second closing paragraph with enough words to need the split at the blank line boundary too.
`

func TestChunkCharacterisation(t *testing.T) {
	cases := []struct {
		name, id, src, golden string
		opts                  []Option
	}{
		{"mixed", "notes/charted.md", charDoc, "mixed", []Option{WithMaxTokens(30), WithMinTokens(8)}},
		{"defaults", "notes/charted.md", charDoc, "defaults", nil},
		{"min tokens boundary", "notes/charted.md", charDoc, "minboundary", []Option{WithMinTokens(1)}}, // the one-token section is not merged
		{"no headings no title", "notes/plain.md", "just some text\nand more\n", "plain", nil},
		{"only frontmatter", "notes/fm.md", "---\ntitle: T\n---\n", "frontmatter", nil},
		{"empty", "notes/empty.md", "", "empty", nil},
		{"h1 title and blank heading", "notes/h.md", "#\n\n# Real title\n\nbody words that make this section long enough to survive here ok\n", "h1", nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res := chunkIt(t, New(tc.opts...), tc.id, tc.src)
			want, err := os.ReadFile("testdata/" + tc.golden + ".golden")
			if err != nil {
				t.Fatal(err)
			}
			if got := dumpResult(res); got != string(want) {
				t.Errorf("result differs from testdata/%s.golden:\n--- got ---\n%s--- want ---\n%s", tc.golden, got, want)
			}
		})
	}
}
