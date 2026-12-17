//go:build !fasttables

package fast

// In the default build every power of two has a table and a constructor allocates it: one allocation at least.
const minNewAllocs = 1

func hasTable(Size) bool { return true }
