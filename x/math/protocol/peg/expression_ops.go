// Expression parsing by precedence: or, and, equality, comparison, bitwise, shift, additive, multiplicative and unary.

package peg

func (p *expressionParser) parseOr() (expression, error) {
	left, err := p.parseAnd()
	if err != nil {
		return nil, err
	}
	for {
		p.skipSpaces()
		if p.matchString("||") {
			right, err := p.parseAnd()
			if err != nil {
				return nil, err
			}
			left = &binaryExpr{op: "||", left: left, right: right}
			continue
		}
		break
	}
	return left, nil
}

func (p *expressionParser) parseAnd() (expression, error) {
	left, err := p.parseEquality()
	if err != nil {
		return nil, err
	}
	for {
		p.skipSpaces()
		if p.matchString("&&") {
			right, err := p.parseEquality()
			if err != nil {
				return nil, err
			}
			left = &binaryExpr{op: "&&", left: left, right: right}
			continue
		}
		break
	}
	return left, nil
}

func (p *expressionParser) parseEquality() (expression, error) {
	left, err := p.parseComparison()
	if err != nil {
		return nil, err
	}
	for {
		p.skipSpaces()
		if p.matchString("==") {
			right, err := p.parseComparison()
			if err != nil {
				return nil, err
			}
			left = &binaryExpr{op: "==", left: left, right: right}
			continue
		}
		if p.matchString("!=") {
			right, err := p.parseComparison()
			if err != nil {
				return nil, err
			}
			left = &binaryExpr{op: "!=", left: left, right: right}
			continue
		}
		break
	}
	return left, nil
}

func (p *expressionParser) parseComparison() (expression, error) {
	left, err := p.parseBitwiseOr()
	if err != nil {
		return nil, err
	}
	p.skipSpaces()
	op := p.matchRelOp()
	if op == "" {
		return left, nil
	}
	right, err := p.parseBitwiseOr()
	if err != nil {
		return nil, err
	}
	expr := &binaryExpr{op: op, left: left, right: right}
	current := right
	for {
		p.skipSpaces()
		nextOp := p.matchRelOp()
		if nextOp == "" {
			break
		}
		nextRight, err := p.parseBitwiseOr()
		if err != nil {
			return nil, err
		}
		expr = &binaryExpr{
			op:   "&&",
			left: expr,
			right: &binaryExpr{
				op:    nextOp,
				left:  current,
				right: nextRight,
			},
		}
		current = nextRight
	}
	return expr, nil
}

func (p *expressionParser) parseBitwiseOr() (expression, error) {
	left, err := p.parseBitwiseXor()
	if err != nil {
		return nil, err
	}
	for {
		p.skipSpaces()
		// Check for logical OR first (||) - if found, don't consume, break
		if p.pos+1 < len(p.input) && p.input[p.pos] == '|' && p.input[p.pos+1] == '|' {
			break // Let parseOr() handle this
		}
		if p.match('|') { // Single | for bitwise OR
			right, err := p.parseBitwiseXor()
			if err != nil {
				return nil, err
			}
			left = &binaryExpr{op: "|", left: left, right: right}
			continue
		}
		break
	}
	return left, nil
}

func (p *expressionParser) parseBitwiseXor() (expression, error) {
	left, err := p.parseBitwiseAnd()
	if err != nil {
		return nil, err
	}
	for {
		p.skipSpaces()
		if p.match('^') {
			right, err := p.parseBitwiseAnd()
			if err != nil {
				return nil, err
			}
			left = &binaryExpr{op: "^", left: left, right: right}
			continue
		}
		break
	}
	return left, nil
}

func (p *expressionParser) parseBitwiseAnd() (expression, error) {
	left, err := p.parseAddSub()
	if err != nil {
		return nil, err
	}
	for {
		p.skipSpaces()
		// Check for logical AND first (&&) - if found, don't consume, break
		if p.pos+1 < len(p.input) && p.input[p.pos] == '&' && p.input[p.pos+1] == '&' {
			break // Let parseAnd() handle this
		}
		if p.match('&') { // Single & for bitwise AND
			right, err := p.parseAddSub()
			if err != nil {
				return nil, err
			}
			left = &binaryExpr{op: "&", left: left, right: right}
			continue
		}
		break
	}
	return left, nil
}

func (p *expressionParser) parseShift() (expression, error) {
	left, err := p.parseMulDiv()
	if err != nil {
		return nil, err
	}
	for {
		p.skipSpaces()
		if p.matchString("<<") {
			right, err := p.parseMulDiv()
			if err != nil {
				return nil, err
			}
			left = &binaryExpr{op: "<<", left: left, right: right}
			continue
		}
		if p.matchString(">>") {
			right, err := p.parseMulDiv()
			if err != nil {
				return nil, err
			}
			left = &binaryExpr{op: ">>", left: left, right: right}
			continue
		}
		break
	}
	return left, nil
}

func (p *expressionParser) matchRelOp() string {
	if p.matchString("<=") {
		return "<="
	}
	if p.matchString(">=") {
		return ">="
	}
	if p.matchString("<") {
		return "<"
	}
	if p.matchString(">") {
		return ">"
	}
	return ""
}

func (p *expressionParser) parseAddSub() (expression, error) {
	left, err := p.parseShift()
	if err != nil {
		return nil, err
	}
	for {
		p.skipSpaces()
		if p.match('+') {
			right, err := p.parseShift()
			if err != nil {
				return nil, err
			}
			left = &binaryExpr{op: "+", left: left, right: right}
			continue
		}
		if p.match('-') {
			right, err := p.parseShift()
			if err != nil {
				return nil, err
			}
			left = &binaryExpr{op: "-", left: left, right: right}
			continue
		}
		break
	}
	return left, nil
}

func (p *expressionParser) parseMulDiv() (expression, error) {
	left, err := p.parseUnary()
	if err != nil {
		return nil, err
	}
	for {
		p.skipSpaces()
		if p.match('*') {
			right, err := p.parseUnary()
			if err != nil {
				return nil, err
			}
			left = &binaryExpr{op: "*", left: left, right: right}
			continue
		}
		if p.match('/') {
			right, err := p.parseUnary()
			if err != nil {
				return nil, err
			}
			left = &binaryExpr{op: "/", left: left, right: right}
			continue
		}
		break
	}
	return left, nil
}

func (p *expressionParser) parseUnary() (expression, error) {
	p.skipSpaces()
	if p.match('+') {
		return p.parseUnary()
	}
	if p.match('-') {
		node, err := p.parseUnary()
		if err != nil {
			return nil, err
		}
		return &unaryExpr{op: '-', expr: node}, nil
	}
	if p.match('!') {
		node, err := p.parseUnary()
		if err != nil {
			return nil, err
		}
		return &unaryExpr{op: '!', expr: node}, nil
	}
	return p.parsePrimary()
}
