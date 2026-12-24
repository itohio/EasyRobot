package tensor

import (
	"sync"
	"sync/atomic"
	"testing"
	"time"

	tensorTypes "github.com/itohio/EasyRobot/x/math/tensor/types"
)

// releaseCounter is a Tensor whose Release is counted, standing in for a pooled buffer going back
// to its pool.
type releaseCounter struct {
	tensorTypes.Tensor
	releases atomic.Int32
}

func (r *releaseCounter) Release() { r.releases.Add(1) }

func newCounted() (*releaseCounter, *SharedTensor) {
	rc := &releaseCounter{Tensor: New(DTFP32, NewShape(2, 2))}
	return rc, WithRefcount(rc)
}

func refsOf(r *refCount) int64 { return atomic.LoadInt64(&r.count) }

// Release is idempotent per wrapper: a second Release of the same wrapper must not take away
// another holder's reference.
func TestSharedTensorReleaseTwiceKeepsTheOtherHoldersBuffer(t *testing.T) {
	rc, a := newCounted()
	refs := a.refs
	b := a.View()
	a.Release()
	a.Release()
	a.Release()
	if got := rc.releases.Load(); got != 0 {
		t.Fatalf("the buffer went back to the pool %d times while a view still holds it", got)
	}
	if got := refsOf(refs); got != 1 {
		t.Fatalf("ref count %d after one holder released three times, want 1", got)
	}
	b.Release()
	if got := rc.releases.Load(); got != 1 {
		t.Fatalf("the last Release returned the buffer %d times, want 1", got)
	}
}

func TestTensorViewReleaseTwiceKeepsTheOtherHoldersBuffer(t *testing.T) {
	rc, a := newCounted()
	v1, v2 := a.View(), a.View()
	v1.Release()
	v1.Release()
	if got := rc.releases.Load(); got != 0 {
		t.Fatalf("the buffer went back to the pool %d times while the creator and a view still hold it", got)
	}
	a.Release()
	if got := rc.releases.Load(); got != 0 {
		t.Fatalf("the buffer went back to the pool %d times while a view still holds it", got)
	}
	v2.Release()
	v2.Release()
	if got := rc.releases.Load(); got != 1 {
		t.Fatalf("the last Release returned the buffer %d times, want 1", got)
	}
}

// One Release per holder, in any order, returns the buffer exactly once, at the last.
func TestSharedTensorSingleReleasesAreUnchanged(t *testing.T) {
	rc, a := newCounted()
	v1, v2 := a.View(), a.View()
	for i, release := range []func(){v2.Release, a.Release} {
		release()
		if got := rc.releases.Load(); got != 0 {
			t.Fatalf("after release %d the buffer was already returned %d times", i+1, got)
		}
	}
	v1.Release()
	if got := rc.releases.Load(); got != 1 {
		t.Fatalf("returned %d times, want 1", got)
	}
}

// A wrapper that was never given a reference count (the zero value) still releases without panicking.
func TestSharedTensorZeroValueReleaseDoesNothing(t *testing.T) {
	(&SharedTensor{}).Release()
	(&TensorView{}).Release()
}

// Releasing one wrapper from many goroutines at once takes exactly one reference.
func TestReleaseFromManyGoroutinesTakesOneReference(t *testing.T) {
	const n = 64
	// Repeated: a check-then-set instead of a compare-and-swap lets two goroutines through only
	// now and then.
	for iter := 0; iter < 3000; iter++ {
		manyGoroutinesRelease(t, n)
	}
}

func manyGoroutinesRelease(t *testing.T, n int) {
	t.Helper()
	for _, name := range []string{"SharedTensor", "TensorView"} {
		rc, a := newCounted()
		refs := a.refs
		keep := a.View()
		var release func()
		var holders int64
		if name == "SharedTensor" {
			release, holders = a.Release, 2 // a and keep
		} else {
			v := a.View()
			release, holders = v.Release, 3 // a, keep and v
		}
		start := make(chan struct{})
		var wg sync.WaitGroup
		for i := 0; i < n; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				<-start
				release()
			}()
		}
		close(start)
		done := make(chan struct{})
		go func() { wg.Wait(); close(done) }()
		select {
		case <-done:
		case <-time.After(10 * time.Second):
			t.Fatalf("%s: the releasing goroutines did not finish", name)
		}
		if got := refsOf(refs); got != holders-1 {
			t.Errorf("%s: ref count %d after %d concurrent Releases of one wrapper, want %d", name, got, n, holders-1)
		}
		if got := rc.releases.Load(); got != 0 {
			t.Errorf("%s: the buffer went back to the pool %d times with holders left", name, got)
		}
		keep.Release()
		if name == "SharedTensor" {
			if got := rc.releases.Load(); got != 1 {
				t.Errorf("%s: returned %d times, want 1", name, got)
			}
		} else {
			a.Release()
			if got := rc.releases.Load(); got != 1 {
				t.Errorf("%s: returned %d times, want 1", name, got)
			}
		}
	}
}

// Every holder releasing from its own goroutine returns the buffer exactly once.
func TestLastReleaseAmongConcurrentHoldersReturnsTheBufferOnce(t *testing.T) {
	const n = 64
	rc, a := newCounted()
	views := make([]*TensorView, n)
	for i := range views {
		views[i] = a.View()
	}
	start := make(chan struct{})
	var wg sync.WaitGroup
	wg.Add(n + 1)
	go func() { defer wg.Done(); <-start; a.Release() }()
	for _, v := range views {
		v := v
		go func() { defer wg.Done(); <-start; v.Release(); v.Release() }()
	}
	close(start)
	done := make(chan struct{})
	go func() { wg.Wait(); close(done) }()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("the releasing goroutines did not finish")
	}
	if got := rc.releases.Load(); got != 1 {
		t.Errorf("the buffer went back %d times, want 1", got)
	}
}
