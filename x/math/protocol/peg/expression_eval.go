// Expression nodes and their evaluation: numbers, booleans, identifiers, unary and binary operators.

package peg

import (
	"fmt"
)

type numberExpr struct {
	value float64
}

func (n *numberExpr) eval(_ *exprEnv) (exprValue, error) {
	return exprValue{num: n.value}, nil
}

type boolExpr struct {
	value bool
}

func (b *boolExpr) eval(_ *exprEnv) (exprValue, error) {
	return exprValue{bool: b.value, isBool: true}, nil
}

type identifierExpr struct {
	name string
}

func (i *identifierExpr) eval(env *exprEnv) (exprValue, error) {
	return env.lookup(i.name)
}

type unaryExpr struct {
	op   rune
	expr expression
}

func (u *unaryExpr) eval(env *exprEnv) (exprValue, error) {
	val, err := u.expr.eval(env)
	if err != nil {
		return exprValue{}, err
	}
	switch u.op {
	case '-':
		num, ok := val.asNumber()
		if !ok {
			return exprValue{}, fmt.Errorf("cannot negate boolean")
		}
		return exprValue{num: -num}, nil
	case '!':
		boolean, ok := val.asBool()
		if !ok {
			return exprValue{}, fmt.Errorf("cannot use ! on numeric value")
		}
		return exprValue{bool: !boolean, isBool: true}, nil
	default:
		return val, nil
	}
}

type binaryExpr struct {
	op    string
	left  expression
	right expression
}

func (b *binaryExpr) eval(env *exprEnv) (exprValue, error) {
	leftVal, err := b.left.eval(env)
	if err != nil {
		return exprValue{}, err
	}
	rightVal, err := b.right.eval(env)
	if err != nil {
		return exprValue{}, err
	}

	switch b.op {
	case "+", "-", "*", "/":
		l, ok := leftVal.asNumber()
		if !ok {
			return exprValue{}, fmt.Errorf("left operand is not numeric")
		}
		r, ok := rightVal.asNumber()
		if !ok {
			return exprValue{}, fmt.Errorf("right operand is not numeric")
		}
		switch b.op {
		case "+":
			return exprValue{num: l + r}, nil
		case "-":
			return exprValue{num: l - r}, nil
		case "*":
			return exprValue{num: l * r}, nil
		case "/":
			if r == 0 {
				return exprValue{}, fmt.Errorf("division by zero")
			}
			return exprValue{num: l / r}, nil
		}
	case "<<", ">>":
		// Shift operations require integer operands
		l, ok := leftVal.asNumber()
		if !ok {
			return exprValue{}, fmt.Errorf("left operand is not numeric")
		}
		r, ok := rightVal.asNumber()
		if !ok {
			return exprValue{}, fmt.Errorf("right operand is not numeric")
		}
		leftInt := int64(l)
		rightInt := int64(r)
		if rightInt < 0 {
			return exprValue{}, fmt.Errorf("shift count must be non-negative")
		}
		if rightInt >= 64 {
			return exprValue{}, fmt.Errorf("shift count too large")
		}
		var result int64
		if b.op == "<<" {
			result = leftInt << uint(rightInt)
		} else {
			result = leftInt >> uint(rightInt)
		}
		return exprValue{num: float64(result)}, nil
	case "&", "^", "|":
		// Bitwise operations require integer operands
		l, ok := leftVal.asNumber()
		if !ok {
			return exprValue{}, fmt.Errorf("left operand is not numeric")
		}
		r, ok := rightVal.asNumber()
		if !ok {
			return exprValue{}, fmt.Errorf("right operand is not numeric")
		}
		leftInt := int64(l)
		rightInt := int64(r)
		var result int64
		switch b.op {
		case "&":
			result = leftInt & rightInt
		case "^":
			result = leftInt ^ rightInt
		case "|":
			result = leftInt | rightInt
		}
		return exprValue{num: float64(result)}, nil
	case "<", "<=", ">", ">=":
		l, ok := leftVal.asNumber()
		if !ok {
			return exprValue{}, fmt.Errorf("left operand is not numeric")
		}
		r, ok := rightVal.asNumber()
		if !ok {
			return exprValue{}, fmt.Errorf("right operand is not numeric")
		}
		switch b.op {
		case "<":
			return exprValue{bool: l < r, isBool: true}, nil
		case "<=":
			return exprValue{bool: l <= r, isBool: true}, nil
		case ">":
			return exprValue{bool: l > r, isBool: true}, nil
		case ">=":
			return exprValue{bool: l >= r, isBool: true}, nil
		}
	case "==", "!=":
		if leftVal.isBool || rightVal.isBool {
			l, ok1 := leftVal.asBool()
			r, ok2 := rightVal.asBool()
			if !ok1 || !ok2 {
				return exprValue{}, fmt.Errorf("cannot compare boolean with numeric")
			}
			if b.op == "==" {
				return exprValue{bool: l == r, isBool: true}, nil
			}
			return exprValue{bool: l != r, isBool: true}, nil
		}
		l, ok := leftVal.asNumber()
		if !ok {
			return exprValue{}, fmt.Errorf("left operand is not numeric")
		}
		r, ok := rightVal.asNumber()
		if !ok {
			return exprValue{}, fmt.Errorf("right operand is not numeric")
		}
		if b.op == "==" {
			return exprValue{bool: l == r, isBool: true}, nil
		}
		return exprValue{bool: l != r, isBool: true}, nil
	case "&&", "||":
		l, ok := leftVal.asBool()
		if !ok {
			return exprValue{}, fmt.Errorf("left operand is not boolean")
		}
		r, ok := rightVal.asBool()
		if !ok {
			return exprValue{}, fmt.Errorf("right operand is not boolean")
		}
		if b.op == "&&" {
			return exprValue{bool: l && r, isBool: true}, nil
		}
		return exprValue{bool: l || r, isBool: true}, nil
	}
	return exprValue{}, fmt.Errorf("unsupported operator %s", b.op)
}

func toExprValue(value interface{}) (exprValue, bool) {
	switch v := value.(type) {
	case int:
		return exprValue{num: float64(v)}, true
	case int8:
		return exprValue{num: float64(v)}, true
	case int16:
		return exprValue{num: float64(v)}, true
	case int32:
		return exprValue{num: float64(v)}, true
	case int64:
		return exprValue{num: float64(v)}, true
	case uint:
		return exprValue{num: float64(v)}, true
	case uint8:
		return exprValue{num: float64(v)}, true
	case uint16:
		return exprValue{num: float64(v)}, true
	case uint32:
		return exprValue{num: float64(v)}, true
	case uint64:
		return exprValue{num: float64(v)}, true
	case float32:
		return exprValue{num: float64(v)}, true
	case float64:
		return exprValue{num: v}, true
	case bool:
		return exprValue{bool: v, isBool: true}, true
	default:
		return exprValue{}, false
	}
}
