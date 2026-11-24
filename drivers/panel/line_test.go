package panel

import (
	"strings"
	"testing"
)

// feed pushes s byte by byte and returns the commands of the lines it completes.
func feed(r *LineReader, s string) []Command {
	var got []Command
	for i := range len(s) {
		if line, ok := r.Feed(s[i]); ok {
			got = append(got, Parse(line))
		}
	}
	return got
}

func TestLineReaderCommands(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want []Command
	}{
		{"full with LF", "pattern full\n", []Command{CommandFull}},
		{"full with CRLF", "pattern full\r\n", []Command{CommandFull}},
		{"full with CR", "pattern full\r", []Command{CommandFull}},
		{"partial line waits", "pattern full", nil},
		{"other line ignored", "pattern half\n", []Command{CommandNone}},
		{"prefix is not the command", "pattern ful\n", []Command{CommandNone}},
		{"trailing text is not the command", "pattern fullx\n", []Command{CommandNone}},
		{"empty lines skipped", "\n\r\n\n", nil},
		{"two commands", "pattern full\npattern full\n", []Command{CommandFull, CommandFull}},
		{"noise then command", "garbage\npattern full\n", []Command{CommandNone, CommandFull}},
		{"overlong line dropped, next line read", strings.Repeat("x", 200) + "pattern full\npattern full\n", []Command{CommandFull}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var r LineReader
			got := feed(&r, tt.in)
			if len(got) != len(tt.want) {
				t.Fatalf("got %v, want %v", got, tt.want)
			}
			for i := range got {
				if got[i] != tt.want[i] {
					t.Fatalf("got %v, want %v", got, tt.want)
				}
			}
		})
	}
}

func TestLineReaderPartialLineCompletesLater(t *testing.T) {
	var r LineReader
	if got := feed(&r, "pattern "); got != nil {
		t.Fatalf("partial line answered: %v", got)
	}
	if got := feed(&r, "full\n"); len(got) != 1 || got[0] != CommandFull {
		t.Fatalf("completed line: got %v, want [CommandFull]", got)
	}
}

func TestLineReaderFeedAllocatesNothing(t *testing.T) {
	var r LineReader
	in := []byte("pattern full\r\nnoise\n")
	allocs := testing.AllocsPerRun(100, func() {
		for _, b := range in {
			if line, ok := r.Feed(b); ok {
				_ = Parse(line)
			}
		}
	})
	if allocs != 0 {
		t.Fatalf("Feed allocates %v times per run", allocs)
	}
}
