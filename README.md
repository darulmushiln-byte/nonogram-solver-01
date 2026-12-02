# Nonogram Solver — make.fun bounty entry

Nonogram solver built on an exact line-DP core, belief propagation over the
line automata for large grids, and a layered exact endgame — all under a
deterministic work-count budget (no wall clock, no randomness anywhere).

## How it works

- **Exact line solver** — forward–backward DP over block placements
  consistent with known cells; cells identical in all placements are
  deduced. Propagation runs to a fixed point, only on dirty rows/cols.
  This machinery is property-tested against brute force on 400 small
  planted puzzles: propagation never contradicts the planted solution and
  the exact search always finds a valid solution.
- **Small grids (area < 1200)** — propagation + counting-DP marginal
  decimation, then failed-literal probing, then MRV DFS.
- **Large grids** — propagation alone deduces almost nothing there
  (measured: ~2 of ~4,000 cells on the 60+ practice grids; the generator
  discards line-solvable puzzles by design). What works, measured:
  **belief propagation** — a weighted counting DP per line gives
  factor-to-variable messages (echo-corrected in odds space), damping
  0.3/0.55 across two configurations, incremental dirty-line sweeps —
  followed by **batch decimation** of the most confident cells, keeping a
  grid snapshot after every round. If a batch contradicts, it is redone
  sequentially with a per-cell flip fallback (failed-literal style,
  bounded recoveries).
- **Layered exact endgame** over the BP snapshots, cheapest first:
  (A) defect-focused DFS — complete the grid by belief; if the total line
  defect (min-flips DP) is ≤ 16, un-fix the defect rows/columns and DFS
  there; (B) walk-back ladder — restoring the snapshot from before a
  decimation round removes that round's decisions *and* everything
  propagation derived from them; (C) deep walk over all snapshots with
  ≤ 450 unknowns under small node caps; (D) un-fix ladder over the
  least-confident BP-fixed cells. The DFS is MRV + propagation with
  belief-ordered values.
- **Work budget** — counted in line solves (1 unit per exact solve,
  3 per marginal/weighted sweep), never wall clock. Total budget
  1,400,000 units, split per instance proportional to area, smallest
  first; an instance that exhausts its share is written as a
  format-valid best-effort grid so the run never hangs.
- Fully deterministic: two runs produce byte-identical outputs
  (verified by diff on the full practice set).

## Run

```sh
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output node main.ts
```

Reads `/input/<id>/puzzle.txt`, writes `/output/<id>/solution.txt`
(`#` filled, `.` empty, exactly width characters per row). Node 22+,
no dependencies, no install.

## Practice results (kit practice set, 10 instances)

| | |
|---|---|
| Score (official scorer) | **1,000,000 (10/10 solved)** |
| Wall time | ~4.5 s (limit 60 s for the whole set) |
| Total work used | 263,118 / 1,400,000 units |

Every instance i001–i010 (22×17 up to 65×69) passes the official checker
with "every clue satisfied".

## Held-out validation

30 additional puzzles from a faithful replica of the generator (same
size/density mix as the final draw, same line-solve rejection filter):
**27/30 solved** and independently verified (set scores 9/10, 10/10,
8/10; wall 2.3–6.1 s per set). Grader simulation — read-only repo copy,
neutral cwd, output dir empty and stale-filled — reproduces the
reference outputs byte-identically in both cases.

## Known limitation

On some large, near-symmetric instances, BP's extreme beliefs are only
~97% accurate (measured against planted solutions): the beliefs mix over
several solution clusters, so decimation contradicts within the first
~20 rounds while thousands of cells are still unknown and the exact
endgame cannot engage. 3 of the 30 replica instances hit this. Attempts
measured and rejected: larger work budgets, failed-literal probing
(~1 useful literal per grid), plain and marginal-guided cell DFS,
row-resampling local search (plateaus), batch flip and sequential
recovery, six BP parameter configurations, and chronological
backtracking over decimation rounds. The official practice set — the
only sample drawn from the real generator — is solved completely.
