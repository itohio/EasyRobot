---
type: algorithm
status: partial
tags: [easyrobot, graph, planning, sampling]
workstream: [W3, W8]
module: "[[graph-and-planning]]"
summary: "Valid paths; still no steer/collision/choose-parent; Seed unused"
source: [x/math/graph/rrtstar.go]
tests: [x/math/graph/rrtstar_test.go, x/math/graph/rrtstar_valid_test.go, x/math/graph/generic_delete_edge_test.go]
test_result: pass
complete: no
correct: no
evidence: "ER-READ-CODE-67: -count=200 arm64 and -count=50 amd64 of RRTStar|DeleteEdge pass; seeded 100 runs: path valid, cost median 14.30 vs optimal 11.31, longest edge median 6.27 (max 11.83)"
---
# RRT* (sampling-based planner)

**What it does:** Grows a tree from start by connecting the nearest tree node to each user-sampled node, rewires nodes within a radius when the path through the new node is cheaper, returns a path when `goalChecker` accepts a new node.

**Where:** `x/math/graph/rrtstar.go`: `RRTStarGraph`/`Sampler`/`GoalChecker` types, `RRTStar` :27-39, `NewRRTStar` :60-87 (rng :71-75), `Search` :91-180 (goal inserted into node map :107; rewire call :154; fallback :171), `findNearest` :183, `connectNodes` :229, `rewire` :268-293, `getPathCostToRoot` :296, `removeParentEdge` :346, `estimateRewireRadius` :363, `ensureNodeInGraph` :387, `reconstructPath` :421.

**Inputs → outputs:** graph (Adder+Deleter), sampler, goal checker, options {RewireRadius, MaxIterations, Seed} → `Path[N,float32]`. Distance = `Node.Cost(other)`, i.e. the graph's cost calculator.

## Completeness review

- Complete: **no** — missing core RRT* steps: no *steer* (edge goes straight from nearest to the sample, any length), no collision/obstacle check hook, no choose-best-parent among near nodes (only rewire), radius not shrinking with n (γ(log n/n)^(1/d)). After `MaxIterations` it connects the nearest node directly to the goal regardless of distance (:171), so a "path" is (almost) always returned.
- Tested: `TestRRTStar_Simple2DGrid` (seeded: starts at start, edge-by-edge connected, ends near goal), `TestRRTStar_PathIsValid` (10 seeds, cost >= straight line), `TestRRTStar_UnreachableGoalReturnsNil`, `TestRRTStar_NoPath`, `TestGenericGraph_DeleteEdge_*`.
- Fixed (ER-READ-CODE-67): the old 40-50% failure of `Simple2DGrid` came from three defects, not from the 2.2 edge bound alone: `GenericGraph.DeleteEdge` patched the wrong edge and left every other node's edge list stale (panic on the last edge); the goal sat in the tree from the start and parented samples; the cached tree pointers went stale when `AddNode` reallocated node storage. Before the fixes 44 of 50 seeded paths did not start at the start node and an unreachable goal still returned a path (20/20). Search now returns nil when the goal is not reached.
- Still open: no steer, so edges are unbounded (longest edge on a 10x10 box: median 6.27, max 11.83; the test's old bound of 2.2 failed in 100/100 seeds); the first goal hit ends the search (cost median 14.30 vs optimal 11.31), so extra iterations do not improve the path; `Seed` is stored in an rng that nothing reads, so reproducibility comes only from a seeded sampler.
- Correct: partly (paths are valid; it lacks steer, choose-parent and a shrinking radius, so it is not asymptotically optimal RRT*).
- Performance: `findNearest` O(n) per sample; `getPathCostToRoot` scans all nodes' edges per hop (O(n·E) per call) and is called twice per node in `rewire` → O(n²·E) per iteration; many maps/allocations per call.

## TODOs

- [ ] Add steer (max step) + `CollisionChecker(from,to)` hook; choose-best-parent; shrinking radius — rrtstar.go:91-180,268-293 #p1 #ER-028
- [ ] Use `r.rng` (give samplers access) or delete `Seed`; make the test sampler deterministic — rrtstar.go:71-85, rrtstar_test.go:24 #p1 #ER-028
- [ ] Store parent pointer + cost-to-come per node instead of scanning edges — rrtstar.go:296,346,421 #p2

## Links

- Module: [[graph-and-planning]]; candidate use: foot/arm trajectory search in [[W3-legged-ik]]
