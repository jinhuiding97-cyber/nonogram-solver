// Nonogram solver v6 — hybrid engine. Deterministic: no clock and no
// randomness anywhere; every cutoff is a work count (line-solve work,
// SAT conflicts, SAT propagations), so repeated runs are byte-identical.
//
// Small instances (<= 900 cells) use the v2 engine: exact line solving
// by boolean block DP, queue propagation, probing with consensus, and
// DFS branching on whole lines / most-constrained cells.
//
// Mid (901..2500 cells) and big (> 2500 cells) instances use a CDCL SAT
// solver (watched literals, VSIDS, 1-UIP learning with LBD and learnt-
// clause minimisation, phase saving, Luby + LBD restarts) over a
// DP-circuit encoding of every line: boolean F/B reachability vars
// mirroring the line DP, unit propagation on which is exactly line arc
// consistency. Mids run sequentially with full minimisation under a
// small shared propagation pool. Big instances run a two-phase
// minimisation schedule — full minimisation for the first 10,000
// conflicts of each solver, then minimisation capped at 30 recursive
// pushes per learnt clause — served in ascending encoding-density
// order (SAT variables per cell): a shallow first pass gives every big
// solver the same propagation ceiling, then the remaining pool goes to
// the survivors in the same order. An instance still unsolved when its
// pool runs out is answered with the v2 propagation partial grid
// (unknowns left empty), which is always format-valid.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------- puzzle ----------

export function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(' ').map(Number);
  };
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ---------- solver ----------
//
// Exact line solving by a boolean block DP (blocks x positions): forward and
// backward reachability of block placements against the line's known cells,
// from which every cell's "can be filled" / "can be empty" follows; a cell
// with only one side left is forced, and no fit at all is a contradiction.
// Propagation applies these deductions to a fixed point. Each search node
// then probes: every unknown cell is tried both ways on copies; a value that
// contradicts is ruled out (the other trial's propagated grid is adopted),
// and cells both trials agree on are set. Branching takes the first unknown
// cell of the line with the fewest unknowns. All budgets are work counts
// (line solves weighted by size), never the clock.

let work = 0; // line-solve work units, the deterministic budget currency
let workLimit = 0;
let attemptLimit = 0; // per-attempt cap for restarts; >= workLimit when unused
let nodes = 0; // search nodes visited (diagnostics)

const DEBUG = 0;
const PROBE = 1;
const PROBE_DEPTH = Infinity;
const LINE_BRANCH_MAX = 64;

class Line {
  constructor(clue, n, isRow, idx) {
    this.clue = clue;
    this.n = n;
    this.k = clue.length;
    this.isRow = isRow;
    this.idx = idx;
    this.cells = new Int8Array(n);
    this.fwd = new Uint8Array((this.k + 1) * (n + 1));
    this.bwd = new Uint8Array((this.k + 1) * (n + 2));
    this.emptyBefore = new Int32Array(n + 1);
    this.filledBefore = new Int32Array(n + 1);
    this.fillMark = new Int32Array(n + 1);
    this.canEmpty = new Uint8Array(n);
    this.cnt = new Float64Array((this.k + 1) * (n + 1));
    this.placements = 0;
    this.forcedPos = new Int32Array(n);
    this.forcedVal = new Int8Array(n);
    this.forcedCount = 0;
  }
}

export class Solver {
  constructor(puzzle) {
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.lines = [];
    for (let r = 0; r < this.H; r++) this.lines.push(new Line(puzzle.rows[r], this.W, true, r));
    for (let c = 0; c < this.W; c++) this.lines.push(new Line(puzzle.cols[c], this.H, false, c));
  }

  cellIndex(line, i) {
    return line.isRow ? line.idx * this.W + i : i * this.W + line.idx;
  }
  crossLine(line, i) {
    return line.isRow ? this.H + i : i;
  }

  // Solve one line exactly against the grid. On success returns true and
  // fills line.forced* with the deductions for its unknown cells; returns
  // false when no arrangement of the blocks fits the known cells.
  solveLine(line, grid) {
    const { clue, n, k } = line;
    const cells = line.cells;
    for (let i = 0; i < n; i++) cells[i] = grid[this.cellIndex(line, i)];
    const emptyBefore = line.emptyBefore;
    const filledBefore = line.filledBefore;
    emptyBefore[0] = 0;
    filledBefore[0] = 0;
    for (let i = 0; i < n; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (cells[i] === 0 ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (cells[i] === 1 ? 1 : 0);
    }
    const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
    const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
    // fwd[j * W1 + i]: blocks 0..j-1 fit in [0, i).
    const W1 = n + 1;
    const fwd = line.fwd;
    fwd.fill(0);
    for (let i = 0; i <= n; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const rowJ = j * W1;
      const rowPrev = (j - 1) * W1;
      for (let i = 1; i <= n; i++) {
        let ok = fwd[rowJ + i - 1] === 1 && cells[i - 1] !== 1;
        const s = i - len;
        if (!ok && s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && cells[s - 1] !== 1 && fwd[rowPrev + s - 1] === 1;
        }
        fwd[rowJ + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + n] !== 1) return false;
    // Counting DP: same transitions, capped counts -> total placements.
    const cnt = line.cnt;
    cnt.fill(0);
    for (let i = 0; i <= n; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const rowJ = j * W1;
      const rowPrev = (j - 1) * W1;
      for (let i = 1; i <= n; i++) {
        let c = cells[i - 1] !== 1 ? cnt[rowJ + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) c += cnt[s];
          else if (s >= 1 && cells[s - 1] !== 1) c += cnt[rowPrev + s - 1];
        }
        cnt[rowJ + i] = c > 1e9 ? 1e9 : c;
      }
    }
    line.placements = cnt[k * W1 + n];
    // bwd[j * W2 + i]: blocks j..k-1 fit in [i, n).
    const W2 = n + 2;
    const bwd = line.bwd;
    bwd.fill(0);
    for (let i = 0; i <= n; i++) bwd[k * W2 + i] = noFilled(i, n) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const rowJ = j * W2;
      const rowNext = (j + 1) * W2;
      for (let i = n - 1; i >= 0; i--) {
        let ok = cells[i] !== 1 && bwd[rowJ + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= n && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < n && cells[e] !== 1 && bwd[rowNext + e + 1] === 1;
        }
        bwd[rowJ + i] = ok ? 1 : 0;
      }
    }
    // canEmpty[c]: some fit leaves c empty (a gap boundary aligns there).
    const canEmpty = line.canEmpty;
    canEmpty.fill(0);
    for (let c = 0; c < n; c++) {
      if (cells[c] === 1) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    // canFill[c]: some feasible block placement covers c (range marks).
    const fillMark = line.fillMark;
    fillMark.fill(0);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= n; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left =
          j === 0 ? fwd[s] === 1 : s >= 1 && cells[s - 1] !== 1 && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? bwd[k * W2 + e] === 1
            : e < n && cells[e] !== 1 && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    let fc = 0;
    for (let c = 0; c < n; c++) {
      run += fillMark[c];
      const canFill = run > 0;
      const canEmp = canEmpty[c] === 1;
      if (!canFill && !canEmp) return false;
      if (cells[c] === -1) {
        if (canFill && !canEmp) {
          line.forcedPos[fc] = c;
          line.forcedVal[fc] = 1;
          fc++;
        } else if (canEmp && !canFill) {
          line.forcedPos[fc] = c;
          line.forcedVal[fc] = 0;
          fc++;
        }
      }
    }
    line.forcedCount = fc;
    work += n * (k + 1);
    return true;
  }

  // Propagate deductions to a fixed point. Mutates grid. Seeds are the
  // lines to solve first; at the root every line is seeded, below it only
  // the two lines through the cell the parent set. False on contradiction.
  propagate(grid, seeds) {
    const lines = this.lines;
    const inQueue = new Uint8Array(lines.length);
    const queue = [];
    for (const li of seeds) {
      if (!inQueue[li]) {
        queue.push(li);
        inQueue[li] = 1;
      }
    }
    while (queue.length > 0) {
      const li = queue.pop();
      inQueue[li] = 0;
      const line = lines[li];
      if (!this.solveLine(line, grid)) return false;
      if (work > workLimit || work > attemptLimit) return true; // budget spent
      for (let f = 0; f < line.forcedCount; f++) {
        const i = line.forcedPos[f];
        const ci = this.cellIndex(line, i);
        if (grid[ci] !== -1) continue;
        grid[ci] = line.forcedVal[f];
        const cross = this.crossLine(line, i);
        if (!inQueue[cross]) {
          queue.push(cross);
          inQueue[cross] = 1;
        }
      }
    }
    return true;
  }

  // One probing trial: copy the grid, set cell ci to v, propagate.
  // Returns 'contradiction' | 'solved' | 'stuck'; on non-contradiction the
  // propagated copy is written into `out`.
  trial(grid, ci, v, out) {
    out.set(grid);
    out[ci] = v;
    const rowLi = (ci / this.W) | 0;
    const colLi = this.H + (ci % this.W);
    if (!this.propagate(out, [rowLi, colLi])) return 'contradiction';
    for (let i = 0; i < out.length; i++) if (out[i] === -1) return 'stuck';
    return 'solved';
  }

  // Probing to a fixed point: rule out values that contradict, adopt the
  // surviving trial's grid, and set cells both trials agree on. Mutates
  // grid. Returns 'contradiction' | 'solved' | 'stuck'.
  probe(grid) {
    const A = new Int8Array(grid.length);
    const B = new Int8Array(grid.length);
    const w0 = work;
    let u0 = 0;
    if (DEBUG) for (let i = 0; i < grid.length; i++) if (grid[i] === -1) u0++;
    const done = (r) => {
      if (DEBUG) {
        let u1 = 0;
        for (let i = 0; i < grid.length; i++) if (grid[i] === -1) u1++;
        console.error(`  probe: ${r} unknowns ${u0}->${u1} work=${work - w0}`);
      }
      return r;
    };
    let moved = true;
    while (moved) {
      moved = false;
      for (let ci = 0; ci < grid.length; ci++) {
        if (grid[ci] !== -1) continue;
        if (work > workLimit || work > attemptLimit) return done('stuck');
        const sa = this.trial(grid, ci, 1, A);
        if (sa === 'solved') {
          grid.set(A);
          return done('solved');
        }
        const sb = this.trial(grid, ci, 0, B);
        if (sb === 'solved' && sa === 'contradiction') {
          grid.set(B);
          return done('solved');
        }
        if (sa === 'contradiction' && sb === 'contradiction') return done('contradiction');
        if (sa === 'contradiction') {
          grid.set(B);
          moved = true;
          continue;
        }
        if (sb === 'contradiction') {
          grid.set(A);
          moved = true;
          continue;
        }
        // Consensus: cells both trials settled the same way.
        let changed = false;
        const seeds = [];
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === -1 && A[i] !== -1 && A[i] === B[i]) {
            grid[i] = A[i];
            seeds.push((i / this.W) | 0, this.H + (i % this.W));
            changed = true;
          }
        }
        if (changed) {
          if (!this.propagate(grid, seeds)) return done('contradiction');
          moved = true;
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === -1) return done('stuck');
    return done('solved');
  }

  // Depth-first search. Returns a solved grid or null.
  search(grid, seeds, depth = 0) {
    nodes++;
    if (!this.propagate(grid, seeds)) return null;
    if (work > workLimit || work > attemptLimit) return null;
    if (PROBE && depth <= PROBE_DEPTH) {
      const ps = this.probe(grid);
      if (ps === 'contradiction') return null;
      if (ps === 'solved') return grid;
      if (work > workLimit || work > attemptLimit) return null;
    }
    // Branch: if some line has few consistent placements left, branch on
    // the whole line (each placement fixes the line at once); otherwise
    // branch on the first unknown cell of the most constrained line.
    let branchLine = null;
    let branchCount = Infinity;
    let bestCell = -1;
    let bestCount = Infinity;
    for (let li = 0; li < this.lines.length; li++) {
      const line = this.lines[li];
      let n = 0;
      let first = -1;
      for (let i = 0; i < line.n; i++) {
        if (grid[this.cellIndex(line, i)] === -1) {
          n++;
          if (first < 0) first = this.cellIndex(line, i);
        }
      }
      if (n === 0) continue;
      if (line.placements >= 2 && line.placements < branchCount) {
        branchCount = line.placements;
        branchLine = line;
      }
      if (n < bestCount) {
        bestCount = n;
        bestCell = first;
      }
    }
    if (bestCell === -1 && branchLine === null) return grid; // fully assigned
    if (branchLine !== null && branchCount <= LINE_BRANCH_MAX) {
      const pats = this.genPlacements(branchLine, grid, LINE_BRANCH_MAX + 1);
      if (pats.length === 0) return null;
      if (pats.length <= LINE_BRANCH_MAX) {
        const seeds = [];
        for (let i = 0; i < branchLine.n; i++) seeds.push(this.crossLine(branchLine, i));
        seeds.push(branchLine.isRow ? branchLine.idx : this.H + branchLine.idx);
        for (const pat of pats) {
          const g2 = grid.slice();
          for (let i = 0; i < branchLine.n; i++) g2[this.cellIndex(branchLine, i)] = pat[i];
          const r = this.search(g2, seeds, depth + 1);
          if (r !== null) return r;
          if (work > workLimit || work > attemptLimit) return null;
        }
        return null;
      }
    }
    if (bestCell === -1) return grid;
    const rowLi = (bestCell / this.W) | 0;
    const colLi = this.H + (bestCell % this.W);
    for (const v of [1, 0]) {
      const g2 = grid.slice();
      g2[bestCell] = v;
      const r = this.search(g2, [rowLi, colLi], depth + 1);
      if (r !== null) return r;
      if (work > workLimit || work > attemptLimit) return null;
    }
    return null;
  }

  // Generate up to `cap` placements of a line consistent with the grid,
  // as full 0/1 patterns, guided by the line's fwd/bwd tables (refreshed
  // by a solveLine call first). Returns an array of Int8Array patterns.
  genPlacements(line, grid, cap) {
    if (!this.solveLine(line, grid)) return [];
    const { clue, n, k } = line;
    const cells = line.cells;
    const W1 = n + 1;
    const W2 = n + 2;
    const fwd = line.fwd;
    const bwd = line.bwd;
    const out = [];
    const pat = new Int8Array(n);
    const rec = (j, pos) => {
      if (out.length >= cap) return;
      if (j === k) {
        // The last block's `right` check (bwd[k][e] = noFilled(e, n))
        // already validated the separator cell and the whole tail.
        out.push(Int8Array.from(pat));
        return;
      }
      const len = clue[j];
      for (let s = pos; s + len <= n; s++) {
        // gap [pos, s) must contain no filled cell
        let gapOk = true;
        for (let x = pos; x < s; x++) if (cells[x] === 1) { gapOk = false; break; }
        if (!gapOk) break; // a filled cell further right only worsens
        let fit = true;
        for (let x = s; x < s + len; x++) if (cells[x] === 0) { fit = false; break; }
        if (!fit) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && cells[s - 1] !== 1 && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < n && cells[e] !== 1 && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        for (let x = s; x < e; x++) pat[x] = 1;
        rec(j + 1, e + 1);
        for (let x = s; x < e; x++) pat[x] = 0;
        if (out.length >= cap) return;
      }
    };
    rec(0, 0);
    return out;
  }

  solve(budget) {
    work = 0;
    nodes = 0;
    workLimit = budget;
    attemptLimit = Infinity;
    const all = this.lines.map((_, li) => li);
    const grid = new Int8Array(this.W * this.H).fill(-1);
    const solved = this.search(grid, all);
    if (DEBUG)
      console.error(
        `${this.W}x${this.H}: ${solved !== null ? 'SOLVED' : 'FAILED'} nodes=${nodes} work=${work} budget=${budget}`,
      );
    if (solved !== null) return solved;
    // Best effort: the root propagation state, unknowns left empty.
    const g = new Int8Array(this.W * this.H).fill(-1);
    work = 0;
    workLimit = budget;
    this.propagate(g, all);
    return g;
  }
}
// ---------- nonogram DP-circuit encoder ----------
//
// For every line (row/column) with clue blocks L[0..k-1] over cells x[0..n-1],
// boolean vars F[j][i] ("the first j blocks fit into the first i cells") and
// B[j][i] ("blocks j..k-1 fit into cells [i, n)") are defined by the exact
// reachability recurrences of the classic line DP, in CNF:
//   F[j][i] <-> (F[j][i-1] & ~x[i-1]) | (A & x[s..i))     s = i - L[j-1]
//     A = F[0][s]                       (j == 1)
//     A = F[j-1][s-1] & ~x[s-1]         (j > 1, absent when s == 0)
//   B[j][i] <-> (~x[i] & B[j][i+1]) | (A' & x[i..e))      e = i + L[j]
//     A' = B[k][e]                      (j == k-1)
//     A' = ~x[e] & B[j+1][e+1]          (j < k-1, absent when e == n)
// with F[0][0] = B[k][n] = true and units F[k][n], B[0][0] asserted.
// The conjunctions are distributed (no per-cell auxiliary vars), literals
// that are constant false are dropped from clauses, clauses containing the
// constant-true literal or a complementary pair are skipped, and
// reachability-infeasible F/B states are the constant false. Unit
// propagation on this encoding achieves full line arc consistency.

export function encodeLineDP(solver, x, clue, scratch, useB = true) {
  const n = x.length;
  const k = clue.length;
  if (k === 0) {
    for (let i = 0; i < n; i++) { scratch[0] = x[i] ^ 1; solver.addClause(scratch, 1); }
    return;
  }
  // constant-true variable (created once per solver, stored on it)
  if (solver.trueVar === undefined) {
    const tv = solver.newVar(false);
    solver.trueVar = tv;
    scratch[0] = 2 * tv;
    solver.addClause(scratch, 1);
  }
  const TRUE = 2 * solver.trueVar;
  const FALSE = TRUE ^ 1;
  // prefix/suffix minimum space
  const P = new Int32Array(k + 1);
  const S = new Int32Array(k + 1);
  for (let j = 1; j <= k; j++) P[j] = P[j - 1] + clue[j - 1] + (j > 1 ? 1 : 0);
  for (let j = k - 1; j >= 0; j--) S[j] = S[j + 1] + clue[j] + (j < k - 1 ? 1 : 0);
  const feasible = (j, i) => P[j] <= i && S[j] <= n - i;
  // F[j][i], j=0..k, i=0..n ; B[j][i], j=0..k, i=0..n+1
  const F = [];
  const B = [];
  for (let j = 0; j <= k; j++) {
    const frow = new Int32Array(n + 1).fill(FALSE);
    const brow = new Int32Array(n + 2).fill(FALSE);
    for (let i = 0; i <= n; i++) {
      if (feasible(j, i)) { frow[i] = 2 * solver.newVar(false); if (useB) brow[i] = 2 * solver.newVar(false); }
    }
    F.push(frow);
    B.push(brow);
  }
  F[0][0] = TRUE;
  B[k][n] = TRUE;

  const emit = (lits) => {
    // normalise: drop FALSE lits, skip tautologies / TRUE-containing clauses
    let w = 0;
    for (let i = 0; i < lits.length; i++) {
      const l = lits[i];
      if (l === FALSE) continue;
      if (l === TRUE) return;
      lits[w++] = l;
    }
    lits.length = w;
    // complementary-pair check (clauses here are tiny)
    for (let i = 0; i < w; i++) for (let j = i + 1; j < w; j++) if (lits[i] === (lits[j] ^ 1)) return;
    for (let i = 0; i < w; i++) scratch[i] = lits[i];
    solver.addClause(scratch, w);
  };

  // F[j][i] <-> (a & b) | block, block = conjunction of `blockLits` (or null)
  const iffF = (out, a, b, blockLits) => {
    if (blockLits === null) {
      emit([out ^ 1, a]);
      emit([out ^ 1, b]);
    } else {
      for (const t of blockLits) { emit([out ^ 1, a, t]); emit([out ^ 1, b, t]); }
      emit([a ^ 1, b ^ 1, out]);
      const back = blockLits.map((t) => t ^ 1);
      back.push(out);
      emit(back);
      return;
    }
    emit([a ^ 1, b ^ 1, out]);
  };

  // forward circuit
  for (let i = 1; i <= n; i++) iffF(F[0][i], F[0][i - 1], x[i - 1] ^ 1, null);
  for (let j = 1; j <= k; j++) {
    const L = clue[j - 1];
    for (let i = 1; i <= n; i++) {
      const out = F[j][i];
      if (out === FALSE) continue;
      const s = i - L;
      let block = null;
      if (s >= 0) {
        if (j === 1) {
          block = [F[0][s]];
        } else if (s > 0) {
          block = [F[j - 1][s - 1], x[s - 1] ^ 1];
        }
        if (block !== null) for (let t = s; t < i; t++) block.push(x[t]);
      }
      iffF(out, F[j][i - 1], x[i - 1] ^ 1, block);
    }
  }
  emit([F[k][n]]);
  if (!useB) return;
  // backward circuit
  for (let i = n - 1; i >= 0; i--) iffF(B[k][i], x[i] ^ 1, B[k][i + 1], null);
  for (let j = k - 1; j >= 0; j--) {
    const L = clue[j];
    for (let i = n - 1; i >= 0; i--) {
      const out = B[j][i];
      if (out === FALSE) continue;
      const e = i + L;
      let block = null;
      if (e <= n) {
        if (j === k - 1) {
          block = [B[k][e]];
        } else if (e < n) {
          block = [x[e] ^ 1, B[j + 1][e + 1]];
        }
        if (block !== null) for (let t = i; t < e; t++) block.push(x[t]);
      }
      iffF(out, x[i] ^ 1, B[j][i + 1], block);
    }
  }
  emit([B[0][0]]);
}

// Encode a whole puzzle; returns the cell variable grid (var ids, row-major).
// opts.useB: also encode the backward (suffix) circuit (default true).
// opts.useBCols / opts.useBRows allow asymmetric encodings.
const HDR_SIZE_MASK = 0xfffff;
const HDR_LEARNT = 1 << 20;
const HDR_REMOVED = 1 << 21;

export class SatSolver6 {
  constructor() {
    this.nVars = 0;
    this.ok = true;
    this.assigns = new Int8Array(1024).fill(-1);
    this.level = new Int32Array(1024);
    this.reason = new Int32Array(1024).fill(-1);
    this.activity = new Float64Array(1024);
    this.seen = new Uint8Array(1024);
    this.polarity = new Uint8Array(1024);
    this.isDecision = new Uint8Array(1 << 20).fill(1);
    this.trail = new Int32Array(1024);
    this.trailSize = 0;
    this.trailLim = [];
    this.qhead = 0;
    this.poolBuf = new ArrayBuffer(1 << 22);
    this.pool = new Int32Array(this.poolBuf);
    this.poolF = new Float32Array(this.poolBuf);
    this.poolTop = 0;
    // typed-array watcher lists: interleaved node = (cref, blocker, next),
    // head per lit
    this.wHead = new Int32Array(2048).fill(-1);
    this.wNode = new Int32Array(3 * (1 << 20));
    this.wTop = 0;
    // VSIDS heap
    this.heap = new Int32Array(1024);
    this.heapSize = 0;
    this.heapPos = new Int32Array(1024).fill(-1);
    this.varInc = 1;
    this.claInc = 1;
    this.learnts = [];
    this.maxLearnts = 2000;
    this.maxLearntsCap = 30000;
    this.conflicts = 0;
    this.decisions = 0;
    this.propagations = 0;
    this.restarts = 0;
    this.watchVisits = 0;
    this.lubyI = 1;
    this.stepStarted = false;
    this.varDecay = 0.95;
    this.lbdRestartFactor = 1.25;
    this.propBudget = Infinity;
    this.useMinimise = true;
    this.minCap = Infinity; // max litRedundant stack pushes per learnt clause
    this.minCapEarly = -1; // if >= 0: minCap while conflicts < minCapSwitchAt
    this.minCapLate = Infinity; // minCap after the switch
    this.minCapSwitchAt = Infinity;
    this.restartBase = 100; // conflicts per Luby unit
    this.minLeft = 0;
    this.lbdRecent = [];
    this.lbdRecentPos = 0;
    this.lbdRecentSum = 0;
    this.lbdGlobalSum = 0;
    this.restartWanted = false;
    this.touched = [];
    this.redundantStack = new Int32Array(1 << 15);
    this.levelStamp = new Int32Array(4096);
    this.stamp = 0;
    this.learntBuf = new Int32Array(1 << 16);
  }

  newVar(decision = true) {
    const v = this.nVars++;
    if (v >= this.assigns.length) {
      const n = this.assigns.length * 2;
      const grow = (old, make) => { const a = make(n); a.set(old); return a; };
      this.assigns = grow(this.assigns, (m) => new Int8Array(m));
      this.assigns.fill(-1, v);
      this.level = grow(this.level, (m) => new Int32Array(m));
      this.reason = grow(this.reason, (m) => new Int32Array(m));
      this.reason.fill(-1, v);
      this.activity = grow(this.activity, (m) => new Float64Array(m));
      this.seen = grow(this.seen, (m) => new Uint8Array(m));
      this.polarity = grow(this.polarity, (m) => new Uint8Array(m));
      this.trail = grow(this.trail, (m) => new Int32Array(m));
      this.heap = grow(this.heap, (m) => new Int32Array(m));
      const hp = new Int32Array(n).fill(-1);
      hp.set(this.heapPos);
      this.heapPos = hp;
    }
    if (2 * v + 2 > this.wHead.length) {
      const nh = new Int32Array(this.wHead.length * 2).fill(-1);
      nh.set(this.wHead);
      this.wHead = nh;
    }
    this.assigns[v] = -1;
    this.level[v] = -1;
    this.reason[v] = -1;
    this.isDecision[v] = decision ? 1 : 0;
    if (decision) this.heapInsert(v);
    return v;
  }

  litVal(l) {
    const a = this.assigns[l >> 1];
    return a < 0 ? -1 : a ^ (l & 1);
  }

  // ---------- heap ----------
  heapInsert(v) {
    if (this.heapPos[v] !== -1) return;
    this.heapPos[v] = this.heapSize;
    this.heap[this.heapSize++] = v;
    this.heapSiftUp(this.heapSize - 1);
  }
  heapSiftUp(i) {
    const v = this.heap[i];
    const act = this.activity;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (act[this.heap[p]] >= act[v]) break;
      this.heap[i] = this.heap[p];
      this.heapPos[this.heap[i]] = i;
      i = p;
    }
    this.heap[i] = v;
    this.heapPos[v] = i;
  }
  heapSiftDown(i) {
    const v = this.heap[i];
    const act = this.activity;
    const n = this.heapSize;
    for (;;) {
      const l = 2 * i + 1;
      const r = l + 1;
      let m = i;
      if (l < n && act[this.heap[l]] > act[v]) m = l;
      const mv = m === i ? v : this.heap[m];
      if (r < n && act[this.heap[r]] > act[mv]) m = r;
      if (m === i) break;
      this.heap[i] = this.heap[m];
      this.heapPos[this.heap[i]] = i;
      i = m;
    }
    this.heap[i] = v;
    this.heapPos[v] = i;
  }
  heapRemoveTop() {
    const top = this.heap[0];
    this.heapSize--;
    if (this.heapSize > 0) {
      this.heap[0] = this.heap[this.heapSize];
      this.heapPos[this.heap[0]] = 0;
      this.heapSiftDown(0);
    }
    this.heapPos[top] = -1;
    return top;
  }
  bumpVar(v) {
    let a = this.activity[v] + this.varInc;
    if (a > 1e100) {
      for (let i = 0; i < this.nVars; i++) this.activity[i] *= 1e-100;
      this.varInc *= 1e-100;
      a = this.activity[v] + this.varInc;
    }
    this.activity[v] = a;
    if (this.heapPos[v] !== -1) this.heapSiftUp(this.heapPos[v]);
  }

  // ---------- clauses ----------
  allocClause(len) {
    const need = len + 2;
    if (this.poolTop + need > this.pool.length) {
      let cap = this.pool.length * 2;
      while (this.poolTop + need > cap) cap *= 2;
      const buf = new ArrayBuffer(cap * 4);
      const np = new Int32Array(buf);
      np.set(this.pool);
      this.poolBuf = buf;
      this.pool = np;
      this.poolF = new Float32Array(buf);
    }
    const cref = this.poolTop;
    this.poolTop += need;
    return cref;
  }
  cSize(cr) { return this.pool[cr] & HDR_SIZE_MASK; }
  cLbd(cr) { return this.pool[cr] >>> 22; }

  wAlloc() {
    if (3 * this.wTop + 3 > this.wNode.length) {
      const a = new Int32Array(this.wNode.length * 2);
      a.set(this.wNode);
      this.wNode = a;
    }
    return this.wTop++;
  }
  attach(cr) {
    const p = this.pool;
    const c0 = p[cr + 2];
    const c1 = p[cr + 3];
    let nd = this.wAlloc();
    let nb = 3 * nd;
    this.wNode[nb] = cr; this.wNode[nb + 1] = c1;
    this.wNode[nb + 2] = this.wHead[c0 ^ 1]; this.wHead[c0 ^ 1] = nd;
    nd = this.wAlloc();
    nb = 3 * nd;
    this.wNode[nb] = cr; this.wNode[nb + 1] = c0;
    this.wNode[nb + 2] = this.wHead[c1 ^ 1]; this.wHead[c1 ^ 1] = nd;
  }
  detach(cr) {
    const p = this.pool;
    for (let pos = 0; pos < 2; pos++) {
      const list = p[cr + 2 + pos] ^ 1;
      let prev = -1;
      let nd = this.wHead[list];
      while (nd !== -1) {
        const nb = 3 * nd;
        if (this.wNode[nb] === cr) {
          const nx = this.wNode[nb + 2];
          if (prev === -1) this.wHead[list] = nx; else this.wNode[3 * prev + 2] = nx;
          break;
        }
        prev = nd;
        nd = this.wNode[nb + 2];
      }
    }
  }

  addClause(lits, len) {
    if (!this.ok) return false;
    if (len === 0) { this.ok = false; return false; }
    if (len === 1) {
      const l = lits[0];
      const val = this.litVal(l);
      if (val === 0) { this.ok = false; return false; }
      if (val === -1) this.enqueue(l, -1);
      return true;
    }
    const cr = this.allocClause(len);
    this.pool[cr] = len;
    this.pool[cr + 1] = 0;
    for (let i = 0; i < len; i++) this.pool[cr + 2 + i] = lits[i];
    this.attach(cr);
    return true;
  }

  addLearnt(lits, len, lbd) {
    const cr = this.allocClause(len);
    this.pool[cr] = len | HDR_LEARNT | (Math.min(lbd, 1023) << 22);
    this.poolF[cr + 1] = 0;
    for (let i = 0; i < len; i++) this.pool[cr + 2 + i] = lits[i];
    this.attach(cr);
    this.learnts.push(cr);
    return cr;
  }

  locked(cr) {
    const l0 = this.pool[cr + 2];
    return this.litVal(l0) === 1 && this.reason[l0 >> 1] === cr;
  }
  removeClause(cr) {
    this.pool[cr] |= HDR_REMOVED;
    this.detach(cr);
  }
  claBump(cr) {
    let a = this.poolF[cr + 1] + this.claInc;
    if (a > 1e20) {
      for (const c of this.learnts) this.poolF[c + 1] *= 1e-20;
      this.claInc *= 1e-20;
      a = this.poolF[cr + 1] + this.claInc;
    }
    this.poolF[cr + 1] = a;
  }

  // ---------- assignment ----------
  enqueue(lit, reason) {
    const v = lit >> 1;
    const cur = this.assigns[v];
    if (cur !== -1) return (cur ^ (lit & 1)) === 1;
    this.assigns[v] = 1 ^ (lit & 1);
    this.level[v] = this.trailLim.length;
    this.reason[v] = reason;
    this.trail[this.trailSize++] = lit;
    return true;
  }

  cancelUntil(level) {
    if (this.trailLim.length <= level) return;
    const target = this.trailLim[level];
    for (let i = this.trailSize - 1; i >= target; i--) {
      const v = this.trail[i] >> 1;
      this.polarity[v] = this.assigns[v];
      this.assigns[v] = -1;
      this.reason[v] = -1;
      if (this.isDecision[v] === 1) this.heapInsert(v);
    }
    this.trailSize = target;
    this.trailLim.length = level;
    this.qhead = this.trailSize;
  }

  // ---------- propagation (linked-list watchers, inlined enqueue) ----------
  propagate() {
    const pool = this.pool;
    const assigns = this.assigns;
    const wHead = this.wHead;
    const wNode = this.wNode;
    const trail = this.trail;
    const level = this.level;
    const reason = this.reason;
    const curLevel = this.trailLim.length;
    let confl = -1;
    let ts = this.trailSize;
    let props = 0;
    let visits = 0;
    let qh = this.qhead;
    while (qh < ts) {
      const p = trail[qh++];
      props++;
      const falseLit = p ^ 1;
      let prev = -1;
      let nd = wHead[p];
      while (nd !== -1) {
        const nb = 3 * nd;
        const next = wNode[nb + 2];
        visits++;
        const blocker = wNode[nb + 1];
        const bv = assigns[blocker >> 1];
        if (bv !== -1 && (bv ^ (blocker & 1)) === 1) { prev = nd; nd = next; continue; }
        const cr = wNode[nb];
        const base = cr + 2;
        if (pool[base] === falseLit) {
          pool[base] = pool[base + 1];
          pool[base + 1] = falseLit;
        }
        const first = pool[base];
        const fv = assigns[first >> 1];
        if (fv !== -1 && (fv ^ (first & 1)) === 1) {
          wNode[nb + 1] = first;
          prev = nd; nd = next; continue;
        }
        const sz = pool[cr] & HDR_SIZE_MASK;
        let moved = false;
        for (let k = 2; k < sz; k++) {
          const lk = pool[base + k];
          const kv = assigns[lk >> 1];
          if (kv === -1 || (kv ^ (lk & 1)) === 1) {
            pool[base + 1] = lk;
            pool[base + k] = falseLit;
            // unlink nd, insert into the new list
            if (prev === -1) wHead[p] = next; else wNode[3 * prev + 2] = next;
            wNode[nb + 1] = first;
            wNode[nb + 2] = wHead[lk ^ 1];
            wHead[lk ^ 1] = nd;
            moved = true;
            break;
          }
        }
        if (moved) { nd = next; continue; }
        if (fv === -1) {
          // unit: inline enqueue of `first` with reason cr
          const v = first >> 1;
          assigns[v] = 1 ^ (first & 1);
          level[v] = curLevel;
          reason[v] = cr;
          trail[ts++] = first;
          prev = nd; nd = next; continue;
        }
        // conflict
        confl = cr;
        qh = ts;
        nd = -1;
        break;
      }
      if (confl !== -1) break;
    }
    this.qhead = qh;
    this.propagations += props;
    this.watchVisits += visits;
    this.trailSize = ts;
    return confl;
  }

  // ---------- analysis ----------
  litRedundant(lit, absLevels) {
    let stack = this.redundantStack;
    let sp = 0;
    stack[sp++] = lit;
    if (--this.minLeft < 0) return false;
    const top = this.touched.length;
    while (sp > 0) {
      const v = stack[--sp] >> 1;
      const cr = this.reason[v];
      const base = cr + 2;
      const sz = this.pool[cr] & HDR_SIZE_MASK;
      for (let i = 1; i < sz; i++) {
        const l = this.pool[base + i];
        const lv = l >> 1;
        if (!this.seen[lv] && this.level[lv] > 0) {
          if (this.reason[lv] !== -1 && (this.abstractLevel(lv) & absLevels) !== 0) {
            this.seen[lv] = 1;
            this.touched.push(lv);
            if (sp >= stack.length) {
              const ns = new Int32Array(stack.length * 2);
              ns.set(stack);
              this.redundantStack = ns;
              stack = ns;
            }
            stack[sp++] = l;
            if (--this.minLeft < 0) {
              for (let j = top; j < this.touched.length; j++) this.seen[this.touched[j]] = 0;
              this.touched.length = top;
              return false;
            }
          } else {
            for (let j = top; j < this.touched.length; j++) this.seen[this.touched[j]] = 0;
            this.touched.length = top;
            return false;
          }
        }
      }
    }
    return true;
  }
  abstractLevel(v) { return 1 << (this.level[v] & 31); }

  analyze(conflCr) {
    const pool = this.pool;
    if (this.learntBuf.length < this.trailSize + 64) {
      const nb = new Int32Array(Math.max(this.learntBuf.length * 2, this.trailSize + 64));
      nb.set(this.learntBuf);
      this.learntBuf = nb;
    }
    const buf = this.learntBuf;
    let outLen = 1; // slot 0 reserved for the asserting literal
    let idx = this.trailSize - 1;
    let pathC = 0;
    let p = -1;
    let cr = conflCr;
    const curLevel = this.trailLim.length;
    do {
      if ((pool[cr] & HDR_LEARNT) !== 0) this.claBump(cr);
      const base = cr + 2;
      const sz = pool[cr] & HDR_SIZE_MASK;
      for (let j = p === -1 ? 0 : 1; j < sz; j++) {
        const q = pool[base + j];
        const v = q >> 1;
        if (!this.seen[v] && this.level[v] > 0) {
          this.bumpVar(v);
          this.seen[v] = 1;
          this.touched.push(v);
          if (this.level[v] >= curLevel) pathC++;
          else {
            if (outLen >= buf.length) {
              const nb = new Int32Array(buf.length * 2);
              nb.set(buf);
              this.learntBuf = nb;
            }
            this.learntBuf[outLen++] = q;
          }
        }
      }
      while (!this.seen[this.trail[idx--] >> 1]) {}
      p = this.trail[idx + 1];
      cr = this.reason[p >> 1];
      this.seen[p >> 1] = 0;
      pathC--;
    } while (pathC > 0);
    const out = this.learntBuf; // re-read: the buffer may have grown mid-analysis
    out[0] = p ^ 1;
    // LBD
    this.stamp++;
    if (this.stamp === 0x7fffffff) { this.levelStamp.fill(0); this.stamp = 1; }
    let lbd = 0;
    for (let i = 0; i < outLen; i++) {
      const lv = this.level[out[i] >> 1];
      if (lv >= this.levelStamp.length) {
        const nl = new Int32Array(lv * 2 + 64);
        nl.set(this.levelStamp);
        this.levelStamp = nl;
      }
      if (this.levelStamp[lv] !== this.stamp) { this.levelStamp[lv] = this.stamp; lbd++; }
    }
    // minimisation
    if (this.useMinimise) {
      this.minLeft = this.minCap;
      let absLevels = 0;
      for (let i = 1; i < outLen; i++) absLevels |= this.abstractLevel(out[i] >> 1);
      let w = 1;
      for (let i = 1; i < outLen; i++) {
        const l = out[i];
        if (this.minLeft < 0) { out[w++] = l; continue; }
        if (this.reason[l >> 1] === -1 || !this.litRedundant(l, absLevels)) out[w++] = l;
      }
      outLen = w;
    }
    for (const v of this.touched) this.seen[v] = 0;
    this.touched.length = 0;
    let bt = 0;
    for (let i = 1; i < outLen; i++) {
      const lv = this.level[out[i] >> 1];
      if (lv > bt) bt = lv;
    }
    return { len: outLen, btLevel: bt, lbd };
  }

  // ---------- reduction ----------
  reduceDB() {
    const L = this.learnts;
    const pf = this.poolF;
    L.sort((a, b) => pf[a + 1] - pf[b + 1]);
    const limit = L.length >> 1;
    let removed = 0;
    const keep = [];
    for (const cr of L) {
      if (removed < limit && this.cLbd(cr) > 2 && !this.locked(cr)) {
        this.removeClause(cr);
        removed++;
      } else keep.push(cr);
    }
    this.learnts = keep;
    this.maxLearnts = Math.min(this.maxLearntsCap, Math.floor(this.maxLearnts * 1.15) + 100);
  }

  // ---------- search ----------
  pickBranchingVar() {
    while (this.heapSize > 0) {
      const v = this.heapRemoveTop();
      if (this.assigns[v] === -1) return v;
    }
    return -1;
  }

  search(nofConflicts) {
    let conflictC = 0;
    for (;;) {
      const confl = this.propagate();
      if (confl !== -1) {
        this.conflicts++;
        conflictC++;
        if (this.trailLim.length === 0) return 'unsat';
        if (this.minCapEarly >= 0) {
          this.minCap = this.conflicts < this.minCapSwitchAt ? this.minCapEarly : this.minCapLate;
        }
        const { len, btLevel, lbd } = this.analyze(confl);
        this.lbdGlobalSum += lbd;
        if (this.lbdRecent.length === 100) this.lbdRecentSum -= this.lbdRecent[this.lbdRecentPos];
        else this.lbdRecent.push(0);
        this.lbdRecent[this.lbdRecentPos] = lbd;
        this.lbdRecentPos = (this.lbdRecentPos + 1) % 100;
        this.lbdRecentSum += lbd;
        if (this.lbdRecent.length === 100 &&
            this.lbdRecentSum / 100 > (this.lbdGlobalSum / this.conflicts) * this.lbdRestartFactor) {
          this.restartWanted = true;
        }
        const asserting = this.learntBuf[0];
        this.cancelUntil(btLevel);
        if (len === 1) {
          this.enqueue(asserting, -1);
        } else {
          // addLearnt copies out of the scratch buffer synchronously
          const cr = this.addLearnt(this.learntBuf, len, lbd);
          this.enqueue(asserting, cr);
        }
        this.varInc *= 1 / this.varDecay;
        this.claInc *= 1 / 0.999;
      } else {
        if (conflictC >= nofConflicts || this.restartWanted || this.propagations >= this.propBudget) {
          this.cancelUntil(0);
          return 'unknown';
        }
        if (this.learnts.length >= this.maxLearnts + this.trailLim.length) this.reduceDB();
        const next = this.pickBranchingVar();
        if (next === -1) return 'sat';
        this.decisions++;
        this.trailLim.push(this.trailSize);
        const lit = this.polarity[next] === 1 ? 2 * next : 2 * next + 1;
        this.enqueue(lit, -1);
      }
    }
  }

  // Segment-stepped solve: run exactly one Luby segment of the same
  // search solve() would run. All cross-segment state (Luby index, learnt
  // DB, VSIDS activities) persists, so a solver advanced segment by
  // segment follows exactly its one-shot trajectory; a driver may
  // interleave several solvers without perturbing any of them. Pool
  // accounting is the caller's job, done between segments (a segment may
  // overshoot a soft budget by its own length, as solve() does).
  solveSegment(conflictBudget) {
    this.propBudget = Infinity;
    if (!this.ok) return { status: 'unsat', conflicts: 0 };
    if (!this.stepStarted) {
      this.stepStarted = true;
      if (this.propagate() !== -1) return { status: 'unsat', conflicts: 0 };
    }
    this.restartWanted = false;
    this.lbdRecent = [];
    this.lbdRecentPos = 0;
    this.lbdRecentSum = 0;
    const r = this.search(luby(this.lubyI++) * this.restartBase);
    if (r !== 'unknown') return { status: r, conflicts: this.conflicts };
    this.restarts++;
    return { status: 'unknown', conflicts: this.conflicts };
  }

  solve(conflictBudget, propBudget = Infinity) {
    this.propBudget = propBudget;
    if (!this.ok) return { status: 'unsat', conflicts: 0 };
    if (this.propagate() !== -1) return { status: 'unsat', conflicts: 0 };
    let lubyI = 1;
    for (;;) {
      this.restartWanted = false;
      this.lbdRecent = [];
      this.lbdRecentPos = 0;
      this.lbdRecentSum = 0;
      const r = this.search(luby(lubyI++) * this.restartBase);
      if (r !== 'unknown') return { status: r, conflicts: this.conflicts };
      this.restarts++;
      if (this.conflicts >= conflictBudget || this.propagations >= this.propBudget) {
        return { status: 'unknown', conflicts: this.conflicts };
      }
    }
  }
}

function luby(i) {
  let size = 1;
  let seq = 0;
  while (size < i + 1) { seq++; size = 2 * size + 1; }
  while (size - 1 !== i) {
    size = (size - 1) >> 1;
    seq--;
    i = i % size;
  }
  return 1 << seq;
}

// Encode a whole puzzle with the DP circuit into a SatSolver6.
export function encodePuzzleDP6(solver, puzzle, opts = {}) {
  const { width: W, height: H, rows, cols } = puzzle;
  const useBRows = opts.useBRows !== undefined ? opts.useBRows : opts.useB !== false;
  const useBCols = opts.useBCols !== undefined ? opts.useBCols : opts.useB !== false;
  const cell = new Int32Array(W * H);
  for (let i = 0; i < W * H; i++) cell[i] = solver.newVar();
  const scratch = new Int32Array(256);
  for (let r = 0; r < H; r++) {
    const x = [];
    for (let c = 0; c < W; c++) x.push(2 * cell[r * W + c]);
    encodeLineDP(solver, x, rows[r], scratch, useBRows);
  }
  for (let c = 0; c < W; c++) {
    const x = [];
    for (let r = 0; r < H; r++) x.push(2 * cell[r * W + c]);
    encodeLineDP(solver, x, cols[c], scratch, useBCols);
  }
  return cell;
}


// ---------- v6 driver ----------

// Propagation-only partial grid from the v2 engine (format-valid fallback
// for a big instance whose SAT budget ran out).
function partialGridV2(puzzle) {
  const s = new Solver(puzzle);
  const grid = new Int8Array(s.W * s.H).fill(-1);
  work = 0;
  workLimit = Infinity;
  attemptLimit = Infinity;
  s.propagate(grid, s.lines.map((_, li) => li));
  return grid;
}

// Work budget per small instance (v2 engine). Only the small tier uses
// the v2 engine in v4: its rare hard instance can burn its whole budget
// (~7 s at this cap), so the cap stays at the v2 small-tier value.
function budgetForSmall(cells) {
  return 150_000_000;
}

// Mid tier (901..2500 cells): the v2 engine has an unbounded tail here
// (one corpus instance burned 400M work / ~18 s and still failed), while
// the CDCL solver with full minimisation solves every corpus mid in
// 0.7M-9.2M propagations. Mids therefore run CDCL, sequentially, under
// one shared propagation pool; unsolved mids fall back to the v2
// propagation partial grid.
const MID_PROP_POOL = 24000000;
const MID_CONFLICT_HARD = 1_000_000;

// Big-tier CDCL configuration (v5): two-phase learnt-clause minimisation
// — full minimisation for the first 10,000 conflicts, then minimisation
// capped at 30 litRedundant pushes per clause. On the practice big tier
// this uniform schedule costs 49.9M + 18.1M + 35.9M = 103.9M propagations
// (vs 213.0M for full minimisation throughout and >260M / 19.3M / 37.4M
// for capped minimisation throughout); see the v5 report.
const BIG_PROP_POOL = 144000000;
const BIG_CONFLICT_HARD = 4_000_000; // safety ceiling; the prop pool binds first

const jobs = readdirSync(I)
  .sort()
  .map((id) => ({ id, puzzle: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
jobs.sort((a, b) => a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height);

// Pass 1: small instances with the v2 engine; collect mid and big ones.
const midJobs = [];
const bigJobs = [];
const outGrids = new Map();
for (const { id, puzzle } of jobs) {
  const cells = puzzle.width * puzzle.height;
  if (cells <= 900) {
    outGrids.set(id, new Solver(puzzle).solve(budgetForSmall(cells)));
  } else if (cells <= 2500) {
    midJobs.push({ id, puzzle, cells });
  } else {
    bigJobs.push({ id, puzzle, cells });
  }
}

// Pass 1.5: mid instances with the CDCL solver (full minimisation).
let midPool = MID_PROP_POOL;
for (const mj of midJobs) {
  let grid = null;
  if (midPool > 0) {
    const solver = new SatSolver6();
    solver.varDecay = 0.80;
    const cellVars = encodePuzzleDP6(solver, mj.puzzle);
    const res = solver.solve(MID_CONFLICT_HARD, midPool);
    midPool -= solver.propagations;
    if (midPool < 0) midPool = 0;
    if (res.status === 'sat') {
      grid = new Int8Array(mj.cells);
      for (let i = 0; i < mj.cells; i++) grid[i] = solver.assigns[cellVars[i]] === 1 ? 1 : 0;
    }
  }
  outGrids.set(mj.id, grid !== null ? grid : partialGridV2(mj.puzzle));
}

// Pass 2: sequential CDCL on the big instances in two passes. Serving
// order is by ENCODING DENSITY (SAT variables per cell, ascending) —
// measured on 80 fresh corpus bigs, density is a strong difficulty
// signal (Spearman 0.68 vs solve cost, config-independent): sparse
// encodings are usually the tractable ones, so they are served first.
// Pass A gives every big solver a shallow 20M-propagation ceiling;
// pass B then hands the remaining pool to the survivors in the same
// order, so the most tractable survivor can finish outright instead
// of the pool being spread thin (Monte Carlo over the corpus cost
// tables: this shape roughly doubles expected big solves per fresh
// set vs v5's deep-first-pass shape). A hopeless instance burns at
// most its pass-A ceiling before the others are served.
// Solvers are advanced with solveSegment(), whose Luby index and all
// other search state persist across calls, so a solver stepped in two
// passes follows exactly its one-shot trajectory (calling solve()
// twice would restart the Luby sequence and change the search).
// Sequential order also keeps one solver's working set hot in cache
// at a time (interleaved round-robin measurably slowed every solver
// in v5 testing). All budgets are deterministic work counts
// (propagations), never the clock; pool accounting happens between
// segments, so a segment may overshoot a soft ceiling by its length.
const BIG_PASS_A_CAP = 5_000_000;
let poolLeft = BIG_PROP_POOL;
for (const bj of bigJobs) {
  bj.solver = new SatSolver6();
  bj.solver.varDecay = 0.80;
  bj.solver.minCapEarly = Infinity;
  bj.solver.minCapLate = 30;
  bj.solver.minCapSwitchAt = 10000;
  bj.cellVars = encodePuzzleDP6(bj.solver, bj.puzzle);
  bj.solved = false;
  bj.dead = false;
}
// Serving order: encoding density (vars per cell) ascending, compared
// exactly with integer cross-multiplication; ties fall back to cell
// count, then id, so the order is total and deterministic.
bigJobs.sort((a, b) => {
  const lhs = a.solver.nVars * b.cells;
  const rhs = b.solver.nVars * a.cells;
  if (lhs !== rhs) return lhs - rhs;
  if (a.cells !== b.cells) return a.cells - b.cells;
  return a.id < b.id ? -1 : 1;
});
function stepBig(bj, ceiling) {
  while (!bj.solved && !bj.dead && bj.solver.propagations < ceiling && poolLeft > 0) {
    const before = bj.solver.propagations;
    const res = bj.solver.solveSegment(BIG_CONFLICT_HARD);
    poolLeft -= bj.solver.propagations - before;
    if (res.status === 'sat') bj.solved = true;
    else if (res.status === 'unsat' || bj.solver.conflicts >= BIG_CONFLICT_HARD ||
             bj.solver.propagations - before === 0) bj.dead = true;
  }
}
for (const bj of bigJobs) stepBig(bj, BIG_PASS_A_CAP);
for (const bj of bigJobs) {
  if (bj.solved || bj.dead) continue;
  stepBig(bj, bj.solver.propagations + Math.max(0, poolLeft));
}
for (const bj of bigJobs) {
  let grid = null;
  if (bj.solved) {
    grid = new Int8Array(bj.cells);
    for (let i = 0; i < bj.cells; i++) grid[i] = bj.solver.assigns[bj.cellVars[i]] === 1 ? 1 : 0;
  }
  outGrids.set(bj.id, grid !== null ? grid : partialGridV2(bj.puzzle));
}

// Emit outputs in the original job order.
for (const { id, puzzle } of jobs) {
  const grid = outGrids.get(id);
  const rows = [];
  for (let r = 0; r < puzzle.height; r++) {
    let s = '';
    for (let c = 0; c < puzzle.width; c++) s += grid[r * puzzle.width + c] === 1 ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
