// Parsing arrays and structs: array prefixes, strides, star arrays, structs and arrays of structs.

package peg

import (
	"fmt"
	"unicode"
)

func (p *parser) parseArrayPrefix() (int, bool, int, bool) {
	saved := p.pos
	if !unicode.IsDigit(p.peek()) {
		return 0, false, 0, false
	}
	num, err := p.parseNumber()
	if err != nil {
		p.pos = saved
		return 0, false, 0, false
	}
	count := num
	hasStride := false
	stride := 0
	if p.peek() == ':' {
		pos := p.pos
		p.pos++
		if unicode.IsDigit(p.peek()) {
			num, err := p.parseNumber()
			if err == nil {
				stride = num
				hasStride = true
			} else {
				p.pos = pos
			}
		} else {
			p.pos = pos
		}
	}
	return count, true, stride, hasStride
}

func (p *parser) parseArrayWithStride(name string, count, stride int, token string) (node, error) {
	specs, err := p.fieldSpec(token, 1)
	if err != nil {
		return nil, err
	}
	fieldSize := specs[0].TotalBytes()
	if stride <= 0 || stride < fieldSize {
		return nil, fmt.Errorf("stride must be >= field size for %s", token)
	}
	return &arrayStrideNode{
		spec:     specs[0],
		baseName: name,
		count:    count,
		stride:   stride,
	}, nil
}

func (p *parser) parseStruct(_ string) (node, error) {
	p.pos++ // skip {
	fields := make([]node, 0)

	for {
		if p.peek() == '}' {
			break
		}

		// Parse field: name:type or just type
		fieldNode, err := p.parseStructField()
		if err != nil {
			return nil, err
		}
		fields = append(fields, fieldNode)

		if p.peek() == ',' {
			p.pos++ // skip ,
			continue
		}
		if p.peek() == '}' {
			break
		}
		return nil, fmt.Errorf("expected , or } in struct at %d", p.pos)
	}

	if p.peek() != '}' {
		return nil, fmt.Errorf("missing closing } in struct at %d", p.pos)
	}
	p.pos++ // skip }

	if len(fields) == 1 {
		return fields[0], nil
	}
	return &sequenceNode{children: fields}, nil
}

func (p *parser) parseStructField() (node, error) {
	// Parse optional name: fieldName:type or just type
	var name string
	start := p.pos
	for !p.eof() && p.peek() != ':' && p.peek() != ',' && p.peek() != '}' {
		if !isTypeLetter(p.peek()) && !unicode.IsLetter(p.peek()) && p.peek() != '_' {
			break
		}
		p.pos++
	}

	if p.peek() == ':' {
		name = p.input[start:p.pos]
		p.pos++ // skip :
	} else {
		// No name, reset position
		p.pos = start
	}

	// Parse field type
	if p.peek() == '%' {
		// Nested field (could be another struct or array); it is called what the struct calls it
		return p.parseFieldNamed(name, name != "")
	}

	token := p.parseTypeToken()
	if token == "" {
		return nil, fmt.Errorf("missing field type in struct at %d", p.pos)
	}

	specs, err := p.fieldSpec(token, 1)
	if err != nil {
		return nil, err
	}

	if name != "" {
		specs[0].Name = name
	}

	return &fieldNode{spec: specs[0]}, nil
}

func (p *parser) parseArrayOfStructs(count int, useStar bool, baseName string) (node, error) {
	p.pos++ // skip {

	// Parse struct fields
	structFields := make([]FieldSpec, 0)
	for {
		if p.peek() == '}' {
			break
		}

		// Parse field type
		token := p.parseTypeToken()
		if token == "" {
			return nil, fmt.Errorf("missing field type in array struct at %d", p.pos)
		}

		specs, err := p.fieldSpec(token, 1)
		if err != nil {
			return nil, err
		}
		structFields = append(structFields, specs[0])

		if p.peek() == ',' {
			p.pos++ // skip ,
			continue
		}
		if p.peek() == '}' {
			break
		}
		return nil, fmt.Errorf("expected , or } in array struct at %d", p.pos)
	}

	if p.peek() != '}' {
		return nil, fmt.Errorf("missing closing } in array struct at %d", p.pos)
	}
	p.pos++ // skip }

	return &arrayOfStructsNode{
		count:       count,
		useStar:     useStar,
		baseName:    baseName,
		structSpecs: structFields,
	}, nil
}

func (p *parser) parseArrayWithStar(token, name string) (node, error) {
	// %*type - read until exhausted
	specs, err := p.fieldSpec(token, 1)
	if err != nil {
		return nil, err
	}
	return &arrayWithStarNode{spec: specs[0], baseName: name}, nil
}
