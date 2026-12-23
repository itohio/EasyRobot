package main

import (
	"io"
	"os"
	"strings"
	"testing"
)

// The pattern parser reads the decode-field prefix as a single %. The help text
// is printed with Println, which does not collapse %% as Printf does, so it must
// show a single %.
func TestFormatGuideShowsTheSingleDecodePrefix(t *testing.T) {
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	old := os.Stdout
	os.Stdout = w
	printFormatGuide()
	os.Stdout = old
	w.Close()
	b, _ := io.ReadAll(r)
	out := string(b)
	if strings.Contains(out, "%%") {
		t.Errorf("the guide shows a doubled prefix:\n%s", out)
	}
	if !strings.Contains(out, "%u     : uint8") {
		t.Errorf("the guide lacks the single-prefix uint8 line:\n%s", out)
	}
}
