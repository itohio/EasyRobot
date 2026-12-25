package peg

import (
	"fmt"
	"strings"
)

type expression interface {
	eval(env *exprEnv) (exprValue, error)
}

type exprValue struct {
	num    float64
	bool   bool
	isBool bool
}

func (v exprValue) asNumber() (float64, bool) {
	if v.isBool {
		return 0, false
	}
	return v.num, true
}

func (v exprValue) asBool() (bool, bool) {
	if v.isBool {
		return v.bool, true
	}
	return v.num != 0, true
}

type exprEnv struct {
	state        State
	currentName  string
	currentValue exprValue
	baseType     string
	cache        map[string]exprValue
}

func (env *exprEnv) lookup(name string) (exprValue, error) {
	if env.cache == nil {
		env.cache = make(map[string]exprValue)
		fields := env.state.Fields()
		for i := len(fields) - 1; i >= 0; i-- {
			val, ok := toExprValue(fields[i].Value)
			if ok {
				env.cache[fields[i].Name] = val
			}
		}
	}
	if name == "" {
		return exprValue{}, fmt.Errorf("empty identifier")
	}
	if strings.EqualFold(name, "value") {
		return env.currentValue, nil
	}
	if env.currentName != "" && name == env.currentName {
		return env.currentValue, nil
	}
	if env.baseType != "" && name == env.baseType {
		return env.currentValue, nil
	}
	if val, ok := env.cache[name]; ok {
		return val, nil
	}
	return exprValue{}, fmt.Errorf("unknown identifier %s", name)
}

func parseExpression(input string) (expression, error) {
	p := &expressionParser{
		input: strings.TrimSpace(input),
	}
	expr, err := p.parseOr()
	if err != nil {
		return nil, err
	}
	p.skipSpaces()
	if p.pos != len(p.input) {
		return nil, fmt.Errorf("unexpected token %s", p.input[p.pos:])
	}
	return expr, nil
}

type expressionParser struct {
	input string
	pos   int
}
