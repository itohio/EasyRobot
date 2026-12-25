// Query word classification: words, identifier-like and mixed-case terms.

package retrieve

import (
	"slices"
	"strings"
	"unicode"

	"github.com/itohio/EasyRobot/x/knowledge/token"
)

// queryWords splits s like the tokenizer does (letters, digits and inner
// connectors _ - .), keeping case; unique, in first-seen order.
func queryWords(s string) []string {
	fields := strings.FieldsFunc(s, func(r rune) bool { return !isWordRune(r) && !isConnector(r) })
	var out []string
	for _, f := range fields {
		f = strings.TrimFunc(f, isConnector)
		if f != "" && !slices.Contains(out, f) {
			out = append(out, f)
		}
	}
	return out
}

// identLike reports whether w looks like a code identifier: it contains a
// dot or underscore, or a capital after its first letter. Ids are not.
func identLike(w string) bool {
	if token.IsID(w) {
		return false
	}
	if strings.ContainsAny(w, "._") {
		return true
	}
	for i, r := range w {
		if i > 0 && unicode.IsUpper(r) {
			return true
		}
	}
	return false
}

// mixedCase reports whether w has a lower-case letter followed later by an
// upper-case one (ClientPermissions, newConn), unlike acronyms (NATS, LD06).
func mixedCase(w string) bool {
	lower := false
	for _, r := range w {
		switch {
		case unicode.IsLower(r):
			lower = true
		case lower && unicode.IsUpper(r):
			return true
		}
	}
	return false
}
