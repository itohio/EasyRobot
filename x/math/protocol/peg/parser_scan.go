// Character-level scanning helpers: digits, numbers, field ids, peek, consume and end of input.

package peg

import (
	"fmt"
	"strconv"
	"unicode"
)

func (p *parser) consumeDigits() string {
	start := p.pos
	for unicode.IsDigit(p.peek()) {
		p.pos++
	}
	return p.input[start:p.pos]
}

func (p *parser) parseNumber() (int, error) {
	start := p.pos
	for unicode.IsDigit(p.peek()) {
		p.pos++
	}
	if start == p.pos {
		return 0, fmt.Errorf("expected number at %d", p.pos)
	}
	value, err := strconv.Atoi(p.input[start:p.pos])
	if err != nil {
		return 0, err
	}
	return value, nil
}

func (p *parser) nextFieldID() int {
	p.fieldIdx++
	return p.fieldIdx
}

func (p *parser) peek() rune {
	if p.pos >= len(p.input) {
		return 0
	}
	return rune(p.input[p.pos])
}

func (p *parser) consumeChar(ch rune) bool {
	if p.peek() == ch {
		p.pos++
		return true
	}
	return false
}

func (p *parser) eof() bool {
	return p.pos >= len(p.input)
}

func isHexDigit(ch rune) bool {
	return (ch >= '0' && ch <= '9') ||
		(ch >= 'a' && ch <= 'f') ||
		(ch >= 'A' && ch <= 'F')
}
