// Parsing fields: names, expression blocks, field specs, type tokens and expression nodes.

package peg

import (
	"fmt"
	"strconv"
	"strings"
	"unicode"
)

func (p *parser) parseField() (node, error) {
	p.pos++ // skip %

	useStar := false
	if p.peek() == '*' {
		useStar = true
		p.pos++
	}

	name, hasName := p.parseOptionalName()

	// Expression field
	if p.peek() == '(' {
		expr, err := p.parseExpressionBlock()
		if err != nil {
			return nil, err
		}
		return p.buildExpressionNode(name, expr, false)
	}

	if !useStar && p.peek() == '*' {
		useStar = true
		p.pos++
	}

	count, hasCount, stride, hasStride := p.parseArrayPrefix()

	// Structs and array of structs
	if p.peek() == '{' {
		if hasCount || useStar {
			num := 0
			if hasCount {
				num = count
			}
			return p.parseArrayOfStructs(num, useStar, name)
		}
		return p.parseStruct(name)
	}

	if useStar && !hasCount {
		token, err := p.requireTypeToken()
		if err != nil {
			return nil, err
		}
		return p.parseArrayWithStar(token, name)
	}

	token, err := p.requireTypeToken()
	if err != nil {
		return nil, err
	}
	if hasCount {
		if token == "s" && !useStar && !hasStride {
			return p.fixedString(name, hasName, count)
		}
		if hasStride {
			return p.parseArrayWithStride(name, count, stride, token)
		}
		return p.countedFields(name, hasName, count, token)
	}
	specs, err := p.fieldSpec(token, 1)
	if err != nil {
		return nil, err
	}
	if hasName {
		specs[0].Name = name
	}
	return &fieldNode{spec: specs[0]}, nil
}

// requireTypeToken reads a type token and returns an error if there is none at the current position.
func (p *parser) requireTypeToken() (string, error) {
	token := p.parseTypeToken()
	if token == "" {
		return "", fmt.Errorf("missing field type at %d", p.pos)
	}
	return token, nil
}

// fixedString returns the field for "%Ns": a string of exactly size bytes (SPEC.md: string := NUMBER "s"), called name
// when there is a name.
func (p *parser) fixedString(name string, hasName bool, size int) (node, error) {
	if size <= 0 {
		return nil, fmt.Errorf("fixed string size must be positive, got %d", size)
	}
	specs, err := p.fieldSpec(strconv.Itoa(size)+"s", 1)
	if err != nil {
		return nil, err
	}
	if hasName {
		specs[0].Name = name
	}
	return &fieldNode{spec: specs[0]}, nil
}

// countedFields returns count fields of type token as a sequence, or the field itself when count is 1; with a name
// they are called name_0, name_1, and so on.
func (p *parser) countedFields(name string, hasName bool, count int, token string) (node, error) {
	specs, err := p.fieldSpec(token, count)
	if err != nil {
		return nil, err
	}
	nodes := make([]node, len(specs))
	for i, s := range specs {
		if hasName {
			s.Name = fmt.Sprintf("%s_%d", name, i)
		}
		nodes[i] = &fieldNode{spec: s}
	}
	if len(nodes) == 1 {
		return nodes[0], nil
	}
	return &sequenceNode{children: nodes}, nil
}

func (p *parser) parseOptionalName() (string, bool) {
	start := p.pos
	if !isIdentStart(p.peek()) {
		return "", false
	}
	for isIdentPart(p.peek()) {
		p.pos++
	}
	if p.peek() != ':' {
		p.pos = start
		return "", false
	}
	name := p.input[start:p.pos]
	p.pos++
	return name, true
}

func (p *parser) parseExpressionBlock() (string, error) {
	if p.peek() != '(' {
		return "", fmt.Errorf("expected ( at %d", p.pos)
	}
	p.pos++ // skip '('
	depth := 1
	start := p.pos
	for !p.eof() {
		ch := p.peek()
		if ch == '(' {
			depth++
		} else if ch == ')' {
			depth--
			if depth == 0 {
				expr := p.input[start:p.pos]
				p.pos++
				return expr, nil
			}
		}
		p.pos++
	}
	return "", fmt.Errorf("missing closing ) for expression starting at %d", start-1)
}

func (p *parser) parseImplicitField() (node, error) {
	token := p.parseLengthToken()
	specs, err := p.fieldSpec(token, 1)
	if err != nil {
		return nil, err
	}
	return &fieldNode{spec: specs[0]}, nil
}

func (p *parser) fieldSpec(token string, count int) ([]FieldSpec, error) {
	specs := make([]FieldSpec, 0, count)
	for i := 0; i < count; i++ {
		name := fmt.Sprintf("field_%d", p.nextFieldID())
		switch token {
		case "i":
			specs = append(specs, FieldSpec{Name: name, Type: FieldInt8})
		case "L":
			specs = append(specs, FieldSpec{Name: name, Type: FieldUint8, Kind: FieldKindLength})
		case "u":
			specs = append(specs, FieldSpec{Name: name, Type: FieldUint8})
		case "ii":
			specs = append(specs, FieldSpec{Name: name, Type: FieldInt16LE})
		case "II":
			specs = append(specs, FieldSpec{Name: name, Type: FieldInt16BE})
		case "ll":
			specs = append(specs, FieldSpec{Name: name, Type: FieldUint16LE, Kind: FieldKindLength})
		case "LL":
			specs = append(specs, FieldSpec{Name: name, Type: FieldUint16BE, Kind: FieldKindLength})
		case "uu":
			specs = append(specs, FieldSpec{Name: name, Type: FieldUint16LE})
		case "UU":
			specs = append(specs, FieldSpec{Name: name, Type: FieldUint16BE})
		case "iiii":
			specs = append(specs, FieldSpec{Name: name, Type: FieldInt32LE})
		case "IIII":
			specs = append(specs, FieldSpec{Name: name, Type: FieldInt32BE})
		case "uuuu":
			specs = append(specs, FieldSpec{Name: name, Type: FieldUint32LE})
		case "UUUU":
			specs = append(specs, FieldSpec{Name: name, Type: FieldUint32BE})
		case "iiiiii":
			specs = append(specs, FieldSpec{Name: name, Type: FieldInt64LE})
		case "IIIIII":
			specs = append(specs, FieldSpec{Name: name, Type: FieldInt64BE})
		case "uuuuuu":
			specs = append(specs, FieldSpec{Name: name, Type: FieldUint64LE})
		case "UUUUUU":
			specs = append(specs, FieldSpec{Name: name, Type: FieldUint64BE})
		case "c":
			specs = append(specs, FieldSpec{Name: name, Type: FieldUint8})
		case "cc":
			specs = append(specs, FieldSpec{Name: name, Type: FieldUint16LE})
		case "f":
			specs = append(specs, FieldSpec{Name: name, Type: FieldFloat32})
		case "F":
			specs = append(specs, FieldSpec{Name: name, Type: FieldFloat64})
		case "v":
			specs = append(specs, FieldSpec{Name: name, Type: FieldVarintU})
		case "V":
			specs = append(specs, FieldSpec{Name: name, Type: FieldVarintS})
		case "s":
			specs = append(specs, FieldSpec{Name: name, Type: FieldStringPascal})
		case "S":
			specs = append(specs, FieldSpec{Name: name, Type: FieldStringC})
		default:
			if strings.HasSuffix(token, "s") {
				lengthStr := strings.TrimSuffix(token, "s")
				n, err := strconv.Atoi(lengthStr)
				if err != nil {
					return nil, fmt.Errorf("invalid fixed string size in %s", token)
				}
				specs = append(specs, FieldSpec{Name: name, Type: FieldStringFixed, Size: n})
				continue
			}
			return nil, fmt.Errorf("unknown field token %s", token)
		}
	}
	return specs, nil
}

func (p *parser) buildExpressionNode(name, exprSrc string, isCondition bool) (node, error) {
	baseToken, err := p.findBaseTypeToken(exprSrc)
	if err != nil {
		return nil, err
	}
	var baseSpec *FieldSpec
	if baseToken != "" {
		if isCondition {
			return nil, fmt.Errorf("conditions cannot consume bytes")
		}
		specs, err := p.fieldSpec(baseToken, 1)
		if err != nil {
			return nil, err
		}
		baseSpec = &specs[0]
		if name == "" {
			name = baseSpec.Name
		}
	}
	exprAST, err := parseExpression(exprSrc)
	if err != nil {
		return nil, err
	}
	return &expressionNode{
		name:        name,
		expr:        exprAST,
		exprSrc:     exprSrc,
		baseSpec:    baseSpec,
		baseType:    baseToken,
		isCondition: isCondition,
	}, nil
}

func (p *parser) findBaseTypeToken(exprSrc string) (string, error) {
	// Find the first type token in the expression. If expression starts with parentheses,
	// look inside them. The type token indicates we decode a field first, then use its
	// value in the expression. For example: %length:(uu-2000) means:
	// - Decode a field of type 'uu'
	// - Evaluate expression (uu-2000) where 'uu' refers to the decoded field value
	// - Store result as field 'length'
	trimmed := strings.TrimSpace(exprSrc)
	if len(trimmed) == 0 {
		return "", nil
	}

	reader := strings.NewReader(trimmed)

	// If expression starts with '(', skip to the content inside
	if trimmed[0] == '(' {
		r, _, err := reader.ReadRune()
		if err != nil || r != '(' {
			return "", nil
		}
		// Skip whitespace after '('
		for {
			r, _, err := reader.ReadRune()
			if err != nil {
				return "", nil
			}
			if !unicode.IsSpace(r) {
				reader.UnreadRune()
				break
			}
		}
	}

	var builder strings.Builder
	var nextRune rune
	nextRead := false

	// Read the first identifier
	r, _, err := reader.ReadRune()
	if err != nil {
		return "", nil
	}
	if !(unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_') {
		// Expression starts with operator - no base type
		return "", nil
	}

	builder.WriteRune(r)
	for {
		curr, _, err := reader.ReadRune()
		if err != nil {
			nextRune = 0
			nextRead = true
			break
		}
		if unicode.IsLetter(curr) || unicode.IsDigit(curr) || curr == '_' {
			builder.WriteRune(curr)
		} else {
			nextRune = curr
			nextRead = true
			break
		}
	}

	token := builder.String()
	for _, tt := range typeTokens {
		if token == tt {
			// Check if the token is followed by operator/paren/EOF - if so, it's a base type
			if !nextRead {
				nextRune, _, _ = reader.ReadRune()
			}
			if nextRune == 0 || nextRune == '(' || nextRune == ')' || nextRune == '+' || nextRune == '-' ||
				nextRune == '*' || nextRune == '/' || nextRune == '<' || nextRune == '>' ||
				nextRune == '=' || nextRune == '!' || nextRune == '&' || nextRune == '|' || nextRune == '^' ||
				unicode.IsSpace(nextRune) {
				return token, nil
			}
		}
	}
	return "", nil
}

func (p *parser) parseTypeToken() string {
	start := p.pos
	for isTypeLetter(p.peek()) {
		p.pos++
	}
	return p.input[start:p.pos]
}

func (p *parser) parseLengthToken() string {
	start := p.pos
	for p.peek() == 'l' || p.peek() == 'L' || p.peek() == 'c' || p.peek() == 'C' {
		p.pos++
	}
	return p.input[start:p.pos]
}

func isTypeLetter(ch rune) bool {
	return strings.ContainsRune("uUiIfFsSlLcCvV", ch)
}
