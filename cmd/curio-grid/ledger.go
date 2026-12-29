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
	f   *os.File
	gz  *gzip.Writer
	bw  *bufio.Writer
	ff  *os.File
	fgz *gzip.Writer
	fbw *bufio.Writer
}

// NewCSVLedger creates dir/<agent>-seed<seed>-tv<on|off>.csv.gz.
func NewCSVLedger(dir, agent string, seed int, tv string) (*CSVLedger, error) {
	f, err := os.Create(filepath.Join(dir, fmt.Sprintf("%s-seed%d-tv%s.csv.gz", agent, seed, tv)))
	if err != nil {
		return nil, err
	}
	l := &CSVLedger{f: f, gz: gzip.NewWriter(f)}
	l.bw = bufio.NewWriter(l.gz)
	fmt.Fprintf(l.bw, "# prereg_sha256=%s agent=%s seed=%d tv=%s\nstep,x,y,action,state,focus,reason,reward,energy,probe,toy_solved,refused,near_tv\n", PreregSHA(), agent, seed, tv)
	return l, nil
}

// Step writes the record of one step.
func (l *CSVLedger) Step(step int, pos Point, a Action, lab Label, res Result, energy, probe float64, nearTV bool) error {
	_, err := fmt.Fprintf(l.bw, "%d,%d,%d,%d,%s,%s,%s,%g,%.2f,%g,%t,%t,%t\n", step, pos.X, pos.Y, a, lab.State, lab.Focus, lab.Reason, res.Valence, energy, probe, res.ToySolved, res.Refused, nearTV)
	return err
}

// Close flushes and closes the file.
func (l *CSVLedger) Close() error {
	if l.ff != nil {
		if err := l.fbw.Flush(); err != nil {
			return err
		}
		if err := l.fgz.Close(); err != nil {
			return err
		}
		if err := l.ff.Close(); err != nil {
			return err
		}
	}
	if err := l.bw.Flush(); err != nil {
		return err
	}
	if err := l.gz.Close(); err != nil {
		return err
	}
	return l.f.Close()
}

// Focus writes one focus decision to the companion file <life>.focus.csv.gz, created on the first call.
func (l *CSVLedger) Focus(life string, rec FocusRecord) error {
	if l.ff == nil {
		f, err := os.Create(filepath.Join(filepath.Dir(l.f.Name()), life+".focus.csv.gz"))
		if err != nil {
			return err
		}
		l.ff, l.fgz = f, gzip.NewWriter(f)
		l.fbw = bufio.NewWriter(l.fgz)
		fmt.Fprintf(l.fbw, "# prereg_sha256=%s life=%s\nstep,chooser,trigger,dominant,committed,g_nov,g_skill,g_val,g_en,trend_nov,trend_skill,trend_val,trend_en,since_nov,since_skill,since_val,since_en,owner_nov,owner_skill,owner_val,owner_en,share_nov,share_skill,share_val,share_en,w_nov,w_skill,w_val,w_en,prev_nov,prev_skill,prev_val,prev_en,out_nov,out_skill,out_val,out_en\n", PreregSHA(), life)
	}
	_, err := fmt.Fprintf(l.fbw, "%d,%s,%d,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n", rec.Step, rec.Chooser, rec.Trigger, rec.Dominant, rec.Committed,
		f4(rec.G[:]), f4(rec.Trend[:]), fi(rec.Since[:]), f4(rec.Owner[:]), f4(rec.Share[:]), f4(rec.W[:]), f4(rec.Prev[:]), f4(rec.Outcome[:]))
	return err
}

func f4(v []float64) string {
	s := ""
	for i, x := range v {
		if i > 0 {
			s += ","
		}
		s += fmt.Sprintf("%.4g", x)
	}
	return s
}

func fi(v []int) string {
	s := ""
	for i, x := range v {
		if i > 0 {
			s += ","
		}
		s += fmt.Sprint(x)
	}
	return s
}

var _ io.Closer = (*CSVLedger)(nil)
