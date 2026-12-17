//go:build !fasttables

package fast

//go:generate go test -tags fastgen -run ^TestWriteTables$ -count=1 .

// The default build computes each table when its constructor runs, on the heap (build.go, exp.go, fixed_build.go).
// Build with -tags fasttables to read generated arrays from flash instead (source_flash.go).

func sinSource(n Size) []float32   { return sinTable(n) }
func expSource(n Size) []float32   { return expTable(n) }
func logSource(n Size) []float32   { return logTable(n) }
func sinQ15Source(n Size) []int16  { return sinTableQ15(n) }
func expQ30Source(n Size) []uint32 { return expTableQ30(n) }
func logQ16Source(n Size) []uint16 { return logTableQ16(n) }
