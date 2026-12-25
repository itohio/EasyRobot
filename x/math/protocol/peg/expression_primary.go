// Expression parsing of operands (primaries, numbers, identifiers) and the character scanning helpers.

package peg

import (
	"fmt"
	"strconv"
	"strings"
	"unicode"
)

func (p *expressionParser) parsePrimary() (expression, error) {
	p.skipSpaces()
	if p.match('(') {
		expr, err := p.parseOr()
		if err != nil {
			return nil, err
		}
		p.skipSpaces()
		if !p.match(')') {
			return nil, fmt.Errorf("missing ) at %d", p.pos)
		}
		return expr, nil
	}
	if p.peek() == 0 {
		return nil, fmt.Errorf("unexpected end of expression")
	}
	// Check for hex constant (0x...)
	if p.peek() == '0' && p.pos+1 < len(p.input) && (p.input[p.pos+1] == 'x' || p.input[p.pos+1] == 'X') {
		return p.parseNumber()
	}
	if unicode.IsDigit(p.peek()) || p.peek() == '.' {
		return p.parseNumber()
	}
	if isIdentStart(p.peek()) {
		return p.parseIdentifier()
	}
	return nil, fmt.Errorf("unexpected token %s at %d", p.input[p.pos:], p.pos)
}

func (p *expressionParser) parseNumber() (expression, error) {
	start := p.pos

	// Check for hex constant (0x...)
	if p.peek() == '0' && p.pos+1 < len(p.input) && (p.input[p.pos+1] == 'x' || p.input[p.pos+1] == 'X') {
		p.pos += 2 // skip "0x" or "0X"
		hasHexDigits := false
		for p.isHexDigit(p.peek()) {
			p.pos++
			hasHexDigits = true
		}
		if !hasHexDigits {
			return nil, fmt.Errorf("invalid hex constant at %d", start)
		}
		hexStr := p.input[start+2 : p.pos] // skip "0x" prefix
		value, err := strconv.ParseUint(hexStr, 16, 64)
		if err != nil {
			return nil, fmt.Errorf("invalid hex constant %s", p.input[start:p.pos])
		}
		return &numberExpr{value: float64(value)}, nil
	}

	// Decimal number parsing
	hasDigits := false
	for unicode.IsDigit(p.peek()) {
		p.pos++
		hasDigits = true
	}
	if p.peek() == '.' {
		p.pos++
		for unicode.IsDigit(p.peek()) {
			p.pos++
			hasDigits = true
		}
	}
	if !hasDigits {
		return nil, fmt.Errorf("invalid number at %d", start)
	}
	value, err := strconv.ParseFloat(p.input[start:p.pos], 64)
	if err != nil {
		return nil, fmt.Errorf("invalid number %s", p.input[start:p.pos])
	}
	return &numberExpr{value: value}, nil
}

func (p *expressionParser) parseIdentifier() (expression, error) {
	start := p.pos
	for isIdentPart(p.peek()) {
		p.pos++
	}
	ident := p.input[start:p.pos]
	switch strings.ToLower(ident) {
	case "true":
		return &boolExpr{value: true}, nil
	case "false":
		return &boolExpr{value: false}, nil
	}
	return &identifierExpr{name: ident}, nil
}

func (p *expressionParser) skipSpaces() {
	for unicode.IsSpace(p.peek()) {
		p.pos++
	}
}

func (p *expressionParser) match(ch byte) bool {
	if p.peek() == rune(ch) {
		p.pos++
		return true
	}
	return false
}

func (p *expressionParser) matchString(s string) bool {
	if strings.HasPrefix(p.input[p.pos:], s) {
		p.pos += len(s)
		return true
	}
	return false
}

func (p *expressionParser) peek() rune {
	if p.pos >= len(p.input) {
		return 0
	}
	return rune(p.input[p.pos])
}

func (p *expressionParser) isHexDigit(ch rune) bool {
	return (ch >= '0' && ch <= '9') ||
		(ch >= 'a' && ch <= 'f') ||
		(ch >= 'A' && ch <= 'F')
}
