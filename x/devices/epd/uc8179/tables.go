package uc8179

import "errors"

// The format of a drive table, as the chip reads it (a table is 42 bytes, the
// rest of it zero): groups of six bytes. Byte 0 of a group is the header 0x01;
// bytes 1 to 4 are up to four phases, each a level in bits 7-6 (00 GND, 01 VDH,
// 10 VDL) and a frame count in bits 5-0 (a count of 0 ends the phases); byte 5
// is the number of times the group repeats. A group header of 0 ends the table (the
// rest of the 42 bytes is zero). The refresh plays 163 + 19.8 x (the frames of the phases, as
// often as they repeat) milliseconds, and a partial-mode refresh (the fast updates)
// 43 + 19.8 x, which is the 103 ms of a 3-frame drive; the header and the repeat
// are not frames.
//
// Two ways of writing one wrong have both cost a refresh. A repeat of 0 in a
// group that has frames leaves a table that stops early, and a pixel whose
// table has ended is not parked at GND while the others still run: it is
// driven like the rest (the whole glass went black). A fifth phase byte written
// after the four lands in the repeat slot, or in the next group's header.

var (
	// ErrTableHeader means a group does not start with the header 0x01: the
	// first group of a table, or a sixth phase byte read as the next one's.
	ErrTableHeader = errors.New("table header")
	// ErrTableRepeat means a group with phase frames has a repeat of 0.
	ErrTableRepeat = errors.New("table repeat 0")
	// ErrTablePhases means a group has more than four phases: a fifth phase
	// byte sits in the repeat slot.
	ErrTablePhases = errors.New("table phases")
)

// CheckTables checks the five tables of a refresh with CheckTable.
func CheckTables(t *[5][42]byte) error {
	for i := range t {
		if err := CheckTable(&t[i]); err != nil {
			return err
		}
	}
	return nil
}

// CheckTable reports why a table is not in the shipped form, or nil. The shipped
// tables (the GC full update, the fast and UI drives, the grey tables, the
// speed modes) all pass; an experiment that writes the chip's other reading of a
// table (a header other than 0x01, the vendor's group bytes) is not one of them.
func CheckTable(t *[42]byte) error {
	for g := 0; g < len(t); g += 6 {
		h, r := t[g], t[g+5]
		switch {
		case h == 0 && g > 0: // the zero that follows the last group
			return nil
		case h != 0x01:
			return ErrTableHeader
		case r > 0x3F:
			return ErrTablePhases
		case r == 0 && (t[g+1]|t[g+2]|t[g+3]|t[g+4])&0x3F != 0:
			return ErrTableRepeat
		}
	}
	return nil
}
