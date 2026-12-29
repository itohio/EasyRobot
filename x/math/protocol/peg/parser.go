package peg

import (
	"errors"
	"fmt"
	"strconv"
	"unicode"
)

var typeTokens = []string{
	"i", "L", "u", "ii", "II", "ll", "LL", "uu", "UU",
	"iiii", "IIII", "uuuu", "UUUU", "iiiiii", "IIIIII",
	"uuuuuu", "UUUUUU", "c", "cc", "f", "F", "v", "V", "s", "S",
}

func isIdentStart(ch rune) bool {
	return unicode.IsLetter(ch) || ch == '_'
}

func isIdentPart(ch rune) bool {
	return unicode.IsLetter(ch) || unicode.IsDigit(ch) || ch == '_'
}

// Compile converts pattern string to Program.
func Compile(pattern string) (*Program, error) {
	p := &parser{
		input: pattern,
	}

	var anchorStart bool
	var anchorEnd bool
	var maxLen int

	if p.consumeChar('^') {
		anchorStart = true
	}

	root, err := p.parseSequence()
	if err != nil {
		return nil, err
	}

	if p.peek() == '$' {
		anchorEnd = true
		p.pos++
		if unicode.IsDigit(p.peek()) {
			val, err := p.parseNumber()
			if err != nil {
				return nil, err
			}
			maxLen = val
		}
	}

	if !p.eof() {
		return nil, fmt.Errorf("unexpected token %c at position %d", p.peek(), p.pos)
	}

	return newProgram(pattern, root, anchorStart, anchorEnd, maxLen)
}

// ErrMultipleWildcards is returned (wrapped, with the position of the second '*') by Compile for a pattern in which one
// path through the pattern has two or more unbounded wildcards ('*' without a count). The first one takes every byte there
// is, so nothing after it could ever match. Use a counted wildcard (*N) or skip-until (*?..?) for the others.
var ErrMultipleWildcards = errors.New("peg: more than one unbounded '*' in a pattern")

type parser struct {
	input    string
	pos      int
	fieldIdx int
	declared map[string]bool // names of the fields parsed so far, which an expression refers to by name
	stars    int             // unbounded wildcards on the path parsed so far (the branches of a group are separate paths)
}

func (p *parser) parseSequence() (node, error) {
	children := make([]node, 0)

	for !p.eof() {
		switch ch := p.peek(); ch {
		case ')', ',', '$': // Changed from '|' to ',' for group separator
			goto DONE
		default:
			elem, err := p.parseElement()
			if err != nil {
				return nil, err
			}
			children = append(children, elem)
		}
	}

DONE:
	if len(children) == 1 {
		return children[0], nil
	}
	return &sequenceNode{children: children}, nil
}

func (p *parser) parseElement() (node, error) {
	switch ch := p.peek(); {
	case ch == '(':
		return p.parseGroup()
	case ch == '*':
		return p.parseWildcard()
	case ch == '%':
		return p.parseField()
	case ch == '@':
		return p.parseCondition()
	case ch == '#':
		return p.parseOffset()
	case ch == 'l' || ch == 'L':
		return p.parseImplicitField()
	case ch == ';':
		p.pos++
		return p.parseElement()
	case isHexDigit(ch):
		return p.parseLiteral()
	case isTypeLetter(ch):
		// Type tokens can appear without % prefix (e.g., after groups)
		// Check if this looks like a type token
		saved := p.pos
		token := p.parseTypeToken()
		if token != "" {
			// Found a type token, parse it as a field
			specs, err := p.fieldSpec(token, 1)
			if err != nil {
				p.pos = saved
				return nil, err
			}
			return &fieldNode{spec: specs[0]}, nil
		}
		p.pos = saved
		return nil, fmt.Errorf("unexpected character %c at %d", ch, p.pos)
	default:
		return nil, fmt.Errorf("unexpected character %c at %d", ch, p.pos)
	}
}

func (p *parser) parseGroup() (node, error) {
	p.pos++ // skip '('
	lookahead := p.peek() == '#'
	branches := make([]node, 0)
	starsBefore, starsAfter := p.stars, p.stars // each branch is a path of its own; after the group the longest one counts
	for {
		p.stars = starsBefore
		seq, err := p.parseSequence()
		if err != nil {
			return nil, err
		}
		starsAfter = max(starsAfter, p.stars)
		branches = append(branches, seq)

		if p.peek() == ',' { // Changed from '|' to ',' for group separator
			p.pos++
			continue
		}
		break
	}
	if p.peek() != ')' {
		return nil, fmt.Errorf("missing closing ) at %d", p.pos)
	}
	p.pos++
	p.stars = starsAfter

	// If only one branch, return it as a sequence (not a choice)
	// This enables backtracking within groups
	if len(branches) == 1 {
		if lookahead {
			return &lookaheadNode{child: branches[0]}, nil
		}
		return branches[0], nil
	}
	if lookahead {
		return &lookaheadNode{child: &choiceNode{branches: branches}}, nil
	}
	return &choiceNode{branches: branches}, nil
}

func (p *parser) parseLiteral() (node, error) {
	start := p.pos
	for isHexDigit(p.peek()) {
		p.pos++
	}
	token := p.input[start:p.pos]
	if len(token)%2 != 0 {
		return nil, fmt.Errorf("literal requires even digits at %d", start)
	}
	bytes := make([]byte, len(token)/2)
	for i := 0; i < len(token); i += 2 {
		value, err := strconv.ParseUint(token[i:i+2], 16, 8)
		if err != nil {
			return nil, fmt.Errorf("invalid hex byte %s", token[i:i+2])
		}
		bytes[i/2] = byte(value)
	}
	return &literalNode{value: bytes}, nil
}

func (p *parser) parseWildcard() (node, error) {
	at := p.pos
	p.pos++ // skip *

	// Check for skip until pattern: *?pattern?
	if p.peek() == '?' {
		return p.parseSkipUntil()
	}

	// If no number follows, use -1 to mean "until MaxLength"
	count := -1
	if unicode.IsDigit(p.peek()) {
		num, err := p.parseNumber()
		if err != nil {
			return nil, err
		}
		count = num
	}
	if count < 0 {
		p.stars++
		if p.stars > 1 {
			return nil, fmt.Errorf("%w: the second one is at position %d", ErrMultipleWildcards, at)
		}
	}
	return &wildcardNode{count: count}, nil
}

func (p *parser) parseSkipUntil() (node, error) {
	p.pos++ // skip ?
	// Parse pattern until next ?
	start := p.pos
	for !p.eof() && p.peek() != '?' {
		p.pos++
	}
	if p.eof() {
		return nil, fmt.Errorf("missing closing ? for skip until pattern at %d", start)
	}
	patternStr := p.input[start:p.pos]
	p.pos++ // skip closing ?

	// Parse pattern as hex bytes
	if len(patternStr)%2 != 0 {
		return nil, fmt.Errorf("skip until pattern requires even hex digits at %d", start)
	}
	pattern := make([]byte, len(patternStr)/2)
	for i := 0; i < len(patternStr); i += 2 {
		value, err := strconv.ParseUint(patternStr[i:i+2], 16, 8)
		if err != nil {
			return nil, fmt.Errorf("invalid hex byte in skip until pattern: %s", patternStr[i:i+2])
		}
		pattern[i/2] = byte(value)
	}
	return &skipUntilNode{pattern: pattern}, nil
}

func (p *parser) parseOffset() (node, error) {
	p.pos++ // skip #
	offset := 0
	relative := false

	if p.peek() == '+' || p.peek() == '-' {
		relative = true
		negative := p.peek() == '-'
		p.pos++ // skip + or -
		if !unicode.IsDigit(p.peek()) {
			return nil, fmt.Errorf("expected number after %c at %d", p.input[p.pos-1], p.pos-1)
		}
		num, err := p.parseNumber()
		if err != nil {
			return nil, err
		}
		if negative {
			offset = -num
		} else {
			offset = num
		}
	} else if unicode.IsDigit(p.peek()) {
		num, err := p.parseNumber()
		if err != nil {
			return nil, err
		}
		offset = num
	} else if p.peek() == '(' {
		// TODO: support #(expr) - for now just error
		return nil, fmt.Errorf("offset expressions #(expr) not yet implemented at %d", p.pos)
	} else {
		return nil, fmt.Errorf("expected number, +, -, or ( after # at %d", p.pos)
	}
	return &offsetNode{offset: offset, relative: relative}, nil
}

func (p *parser) parseCondition() (node, error) {
	p.pos++ // skip @
	if p.peek() != '(' {
		return nil, fmt.Errorf("expected ( after @ at %d", p.pos)
	}
	expr, err := p.parseExpressionBlock()
	if err != nil {
		return nil, err
	}
	return p.buildExpressionNode("", expr, true)
}
