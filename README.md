# Nonogram solver

A deterministic nonogram solver in a single dependency-free `main.ts`
(plain JavaScript in a `.ts` file, Node built-ins only), written for the
make.fun "nonogram-solver-01" bounty.

Run it the way the contest does:

```
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output node main.ts
```

It reads every `<id>/puzzle.txt` under the input dir and writes
`<id>/solution.txt` under the output dir (`#` filled, `.` empty).

## How it works

- **Exact line solving** — a boolean block DP over each line's clue
  (forward/backward reachability of block placements) yields, for every
  cell, whether some fitting arrangement fills it and whether some leaves
  it empty. A cell with only one side left is forced; no fit at all is a
  contradiction.
- **Propagation** — those deductions are applied to a fixed point, seeded
  per search node with just the lines through the branched cell.
- **Probing** — at each search node every unknown cell is tried both ways
  on copies: a value that contradicts is ruled out (the other trial's
  propagated grid is adopted), and cells both trials agree on are set.
- **Search** — depth-first, branching on the first unknown cell of the
  line with the fewest unknowns, filled before empty.

## Determinism and budgets

No clock, no randomness, no environment dependence: every cutoff is a
*work* budget (line solves weighted by line size), allocated per instance
by cell count, so the two grading executions produce byte-identical
output and the whole 10-instance set stays well inside the 60 s wall.
Instances are solved cheapest-first. An instance whose budget runs out is
answered with its propagated partial grid (unknowns left empty) — always
format-valid, so the entry always answers all 10 instances.

## Practice results (kit practice set)

| | solved | score |
|---|---|---|
| this solver | i001–i006 | **600,000** |
| house baseline "line-guess 1.0.0" | i001, i003 | 200,000 |

Full practice run: ~17 s locally, all 10 answered, two consecutive runs
byte-identical (also confirmed by the kit's `grade-local` regrade).
Known weakness: the 60–70-cell tier (i007–i010) resists the search within
any budget that keeps the set safely under the wall; those are answered
in format but unsolved.
