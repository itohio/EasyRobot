package main

import (
	"bufio"
	"compress/gzip"
	"fmt"
	"io"
	"os"
	"path/filepath"
)

// CSVLedger writes one gzip CSV line per step, under a header that carries the pre-registration hash.
type CSVLedger struct {
	f  *os.File
	gz *gzip.Writer
	bw *bufio.Writer
}

// NewCSVLedger creates dir/<agent>-seed<seed>-tv<on|off>.csv.gz.
func NewCSVLedger(dir, agent string, seed int, tv string) (*CSVLedger, error) {
	f, err := os.Create(filepath.Join(dir, fmt.Sprintf("%s-seed%d-tv%s.csv.gz", agent, seed, tv)))
	if err != nil {
		return nil, err
	}
	l := &CSVLedger{f: f, gz: gzip.NewWriter(f)}
	l.bw = bufio.NewWriter(l.gz)
	fmt.Fprintf(l.bw, "# prereg_sha256=%s agent=%s seed=%d tv=%s\nstep,x,y,action,state,focus,reward,energy,probe,toy_solved,refused,near_tv\n", PreregSHA(), agent, seed, tv)
	return l, nil
}

// Step writes the record of one step.
func (l *CSVLedger) Step(step int, pos Point, a Action, lab Label, res Result, energy, probe float64, nearTV bool) error {
	_, err := fmt.Fprintf(l.bw, "%d,%d,%d,%d,%s,%s,%g,%.2f,%g,%t,%t,%t\n", step, pos.X, pos.Y, a, lab.State, lab.Focus, res.Valence, energy, probe, res.ToySolved, res.Refused, nearTV)
	return err
}

// Close flushes and closes the file.
func (l *CSVLedger) Close() error {
	if err := l.bw.Flush(); err != nil {
		return err
	}
	if err := l.gz.Close(); err != nil {
		return err
	}
	return l.f.Close()
}

var _ io.Closer = (*CSVLedger)(nil)
