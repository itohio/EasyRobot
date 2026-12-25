package retrieve

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/knowledge"
	"github.com/itohio/EasyRobot/x/knowledge/store/memory"
)

// resolveFake logs every Resolve call and fails the ones in fail; everything else is the wrapped store.
type resolveFake struct {
	knowledge.Store
	log  []string
	gets []knowledge.DocID // GetDoc calls
	fail map[knowledge.NodeID]error
}

func (r *resolveFake) GetDoc(ctx context.Context, id knowledge.DocID) (knowledge.Doc, bool, error) {
	r.gets = append(r.gets, id)
	return r.Store.GetDoc(ctx, id)
}

func (r *resolveFake) Resolve(ctx context.Context, n knowledge.NodeID) (knowledge.DocID, bool, error) {
	r.log = append(r.log, string(n))
	if err := r.fail[n]; err != nil {
		return "", false, err
	}
	return r.Store.Resolve(ctx, n)
}

func exactCorpus(t *testing.T) *resolveFake {
	t.Helper()
	s := memory.New()
	t.Cleanup(func() { s.Close() })
	load(t, s,
		doc("notes/authority.md", sec{text: "Client authority model decision record. " + filler(30)}).definesID("DEV-061"),
		doc("code/keys/keys.go",
			sec{heading: "package keys", text: "package keys " + filler(20)},
			sec{heading: "ClientPermissions", symbol: "keys.ClientPermissions", text: "func ClientPermissions(p Client) Permissions { return build(p) }"},
		).definesSym("keys.ClientPermissions").prop("package", "keys"),
		doc("code/other/other.go",
			sec{heading: "ClientPermissions", symbol: "other.ClientPermissions", text: "func ClientPermissions() {}"},
		).definesSym("other.ClientPermissions").prop("package", "other"),
	)
	return &resolveFake{Store: s}
}

func whyOf(res knowledge.Result, id string) []string {
	for _, h := range res.Hits {
		if string(h.Doc) == id {
			return h.Why
		}
	}
	return nil
}

// The ids come first, then each identifier-like word as a symbol; a mixed-case word that did not resolve is tried
// qualified by the packages of the top lexical Go hits (best first), and the first package that resolves ends the tries.
func TestExactResolvesIDsThenSymbolsThenPackageQualified(t *testing.T) {
	f := exactCorpus(t)
	res := find(t, newRetriever(f), knowledge.Query{Text: "DEV-061 ClientPermissions"})
	if want := []string{"id:DEV-061", "sym:ClientPermissions", "sym:other.ClientPermissions"}; !slices.Equal(f.log, want) {
		t.Errorf("Resolve calls %q, want %q", f.log, want)
	}
	if got := whyOf(res, "code/other/other.go"); !slices.Equal(got, []string{"defines other.ClientPermissions"}) {
		t.Errorf("other.go why %q", got)
	}
	if got := whyOf(res, "notes/authority.md"); !slices.Equal(got, []string{"exact id DEV-061"}) {
		t.Errorf("authority.md why %q", got)
	}
	if got := whyOf(res, "code/keys/keys.go"); len(got) != 0 {
		t.Errorf("keys.go (the second package) why %q, want none", got)
	}
}

// A word with a dot and an upper-case-only word are resolved as written, never package-qualified.
func TestExactDoesNotQualifyDottedOrAcronymWords(t *testing.T) {
	f := exactCorpus(t)
	find(t, newRetriever(f), knowledge.Query{Text: "keys.ClientPermissions NATS"})
	if want := []string{"sym:keys.ClientPermissions", "sym:NATS"}; !slices.Equal(f.log, want) {
		t.Errorf("Resolve calls %q, want %q", f.log, want)
	}
}

// A document reached by an id and by its file name carries both reasons, in that order, once each; a document in Near
// is not an exact hit.
func TestExactMergesReasonsAndSkipsNear(t *testing.T) {
	f := exactCorpus(t)
	res := find(t, newRetriever(f), knowledge.Query{Text: "DEV-061 authority.md"})
	if got, want := whyOf(res, "notes/authority.md"), []string{"exact id DEV-061", "file name authority.md"}; !slices.Equal(got, want) {
		t.Errorf("why %q, want %q", got, want)
	}
	// the same reason twice (a symbol written in full, and bare and then qualified) is kept once
	s := memory.New()
	t.Cleanup(func() { s.Close() })
	load(t, s, doc("code/keys/keys.go",
		sec{heading: "ClientPermissions", symbol: "keys.ClientPermissions", text: "func ClientPermissions() {}"},
	).definesSym("keys.ClientPermissions").prop("package", "keys"))
	res = find(t, newRetriever(s), knowledge.Query{Text: "keys.ClientPermissions ClientPermissions"})
	if got, want := whyOf(res, "code/keys/keys.go"), []string{"defines keys.ClientPermissions"}; !slices.Equal(got, want) {
		t.Errorf("repeated symbol: why %q, want %q", got, want)
	}

	// a Near document is not looked up as an exact hit
	f = exactCorpus(t)
	res = find(t, newRetriever(f), knowledge.Query{Text: "DEV-061", Near: []knowledge.DocID{"notes/authority.md"}})
	if got := whyOf(res, "notes/authority.md"); slices.Contains(got, "exact id DEV-061") {
		t.Errorf("a Near document is an exact hit: %q", got)
	}
	if len(f.gets) != 0 {
		t.Errorf("GetDoc calls %q for a query whose only exact hit is in Near, want none", f.gets)
	}
}

func TestExactStoreErrorsAreWrapped(t *testing.T) {
	boom := errors.New("boom")
	for _, c := range []struct {
		name string
		node knowledge.NodeID
		text string
	}{
		{"id", "id:DEV-061", "DEV-061"},
		{"symbol", "sym:ClientPermissions", "ClientPermissions"},
		{"qualified symbol", "sym:other.ClientPermissions", "ClientPermissions"},
	} {
		f := exactCorpus(t)
		f.fail = map[knowledge.NodeID]error{c.node: boom}
		_, err := newRetriever(f).Find(context.Background(), knowledge.Query{Text: c.text})
		if !errors.Is(err, boom) || !strings.Contains(err.Error(), "retrieve: resolve "+string(c.node)+": ") {
			t.Errorf("%s: %v, want a wrapped boom naming %s", c.name, err, c.node)
		}
	}
}
