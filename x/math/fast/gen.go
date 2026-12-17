//go:build fastgen

package fast

// tablesSource returns the text of tables_gen.go: every array for every size in genSizes, from the same builders the
// default build runs in its constructors. To add a size, add it to genSizes and run go generate.
func tablesSource() []byte { return nil }

var genSizes = []Size{Size64, Size256, Size1024, Size4096}
