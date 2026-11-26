package line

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

func TestParseBoot(t *testing.T) {
	var r LineReader
	if got := feed(&r, "boot\n"); len(got) != 1 || got[0] != CommandBoot {
		t.Fatalf("got %v, want [CommandBoot]", got)
	}
}

func TestParseEdge(t *testing.T) {
	var r LineReader
	if got := feed(&r, "edge\n"); len(got) != 1 || got[0] != CommandEdge {
		t.Fatalf("got %v, want [CommandEdge]", got)
	}
}

func TestParseHiz(t *testing.T) {
	var r LineReader
	if got := feed(&r, "hiz\n"); len(got) != 1 || got[0] != CommandHiz {
		t.Fatalf("got %v, want [CommandHiz]", got)
	}
}

func TestParseLong(t *testing.T) {
	var r LineReader
	if got := feed(&r, "long\n"); len(got) != 1 || got[0] != CommandLong {
		t.Fatalf("got %v, want [CommandLong]", got)
	}
}

func TestParsePage(t *testing.T) {
	var r LineReader
	if got := feed(&r, "pattern page\r\n"); len(got) != 1 || got[0] != CommandPage {
		t.Fatalf("got %v, want [CommandPage]", got)
	}
}

func TestParsePartial(t *testing.T) {
	var r LineReader
	if got := feed(&r, "pattern partial\n"); len(got) != 1 || got[0] != CommandPartial {
		t.Fatalf("got %v, want [CommandPartial]", got)
	}
}

func TestParsePins(t *testing.T) {
	var r LineReader
	if got := feed(&r, "pins\n"); len(got) != 1 || got[0] != CommandPins {
		t.Fatalf("got %v, want [CommandPins]", got)
	}
}

func TestParsePon(t *testing.T) {
	var r LineReader
	if got := feed(&r, "pon\n"); len(got) != 1 || got[0] != CommandPon {
		t.Fatalf("got %v, want [CommandPon]", got)
	}
}

func TestParseProbe(t *testing.T) {
	var r LineReader
	if got := feed(&r, "probe\r\n"); len(got) != 1 || got[0] != CommandProbe {
		t.Fatalf("got %v, want [CommandProbe]", got)
	}
	if got := feed(&r, "probe "); got != nil {
		t.Fatalf("partial line answered: %v", got)
	}
}

func TestParseRail(t *testing.T) {
	var r LineReader
	if got := feed(&r, "rail\n"); len(got) != 1 || got[0] != CommandRail {
		t.Fatalf("got %v, want [CommandRail]", got)
	}
}

func TestParseSoft0(t *testing.T) {
	var r LineReader
	if got := feed(&r, "soft0\n"); len(got) != 1 || got[0] != CommandSoft0 {
		t.Fatalf("got %v, want [CommandSoft0]", got)
	}
}

func TestParseSoft(t *testing.T) {
	var r LineReader
	if got := feed(&r, "soft\n"); len(got) != 1 || got[0] != CommandSoft {
		t.Fatalf("got %v, want [CommandSoft]", got)
	}
}

func TestParseWindow(t *testing.T) {
	var r LineReader
	if got := feed(&r, "pattern window\r\n"); len(got) != 1 || got[0] != CommandWindow {
		t.Fatalf("got %v, want [CommandWindow]", got)
	}
}

// TestPatternMarchIsACommand: "pattern march" must reach the firmware as a
// command; a line Parse does not know is ignored and steps nothing.
func TestPatternMarchIsACommand(t *testing.T) {
	var r LineReader
	if got := feed(&r, "pattern march\r\n"); len(got) != 1 || got[0] == CommandNone {
		t.Fatalf("\"pattern march\" parsed as %v: it is ignored and does not step the bar", got)
	}
}

// TestPatternPathIsACommand: "pattern path" must reach the firmware as a
// command; a line Parse does not know is ignored and moves nothing.
func TestPatternPathIsACommand(t *testing.T) {
	var r LineReader
	if got := feed(&r, "pattern path\r\n"); len(got) != 1 || got[0] == CommandNone {
		t.Fatalf("\"pattern path\" parsed as %v: it is ignored and does not move one mark by 16 across and 12 down", got)
	}
}
