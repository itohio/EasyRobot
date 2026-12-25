// The expression node: evaluating a condition or computed field.

package peg

import (
	"fmt"
)

type expressionNode struct {
	name        string
	expr        expression
	exprSrc     string
	baseSpec    *FieldSpec
	baseType    string
	isCondition bool
}

func (n *expressionNode) eval(ctx *evalContext, data []byte, offset int, state State) (evalStatus, int, error) {
	curr := offset
	var baseValue exprValue
	var rawValue interface{}
	if n.baseSpec != nil {
		size := n.baseSpec.TotalBytes()
		if curr+size > len(data) {
			return statusNeedMore, 0, nil
		}
		value, err := decodeField(data[curr:curr+size], *n.baseSpec)
		if err != nil {
			return statusMatch, 0, err
		}
		rawValue = value
		curr += size
		val, ok := toExprValue(value)
		if !ok {
			return statusMatch, 0, fmt.Errorf("field %s cannot be used in expressions", n.baseSpec.Name)
		}
		baseValue = val
	}
	env := &exprEnv{
		state:        state,
		currentName:  n.name,
		currentValue: baseValue,
		baseType:     n.baseType,
	}
	result, err := n.expr.eval(env)
	if err != nil {
		return statusMatch, 0, err
	}
	if result.isBool {
		if !result.bool {
			return statusMatch, 0, fmt.Errorf("expression %s evaluated to false", n.exprSrc)
		}
		if !n.isCondition && n.baseSpec != nil && n.name != "" {
			state.AddField(DecodedField{
				Name:   n.name,
				Offset: offset,
				Value:  rawValue,
				Type:   n.baseSpec.Type,
			})
		}
		return statusMatch, curr, nil
	}
	fieldName := n.name
	if fieldName == "" {
		fieldName = fmt.Sprintf("expr_%d", len(state.Fields())+1)
	}
	state.AddField(DecodedField{
		Name:   fieldName,
		Offset: offset,
		Value:  result.num,
		Type:   FieldFloat64,
	})
	return statusMatch, curr, nil
}
