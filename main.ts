// Nonogram solver: exact line solving, constraint propagation, probing and
// depth-first search. Deterministic: no clock and no randomness anywhere;
// every cutoff is a work count (line solves weighted by size), so repeated
// runs produce byte-identical output.
//
// Line solving is a boolean block DP (blocks x positions): forward and
// backward reachability of the block placements against a line's known
// cells gives, for every cell, whether some fitting arrangement fills it
// and whether some leaves it empty; a cell with only one side left is
// forced, and no fit at all is a contradiction. Propagation applies these
// deductions to a fixed point. Search nodes then probe (each unknown cell
// tried both ways; contradictions rule values out, agreements are set) and
// branch on the first unknown cell of the line with the fewest unknowns.
// An instance whose work budget runs out is answered with the propagated
// partial grid (unknowns left empty), which is always format-valid.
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
const LINE_BRANCH_MAX = Number(process.env.LBM ?? 64);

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

// ---------- main ----------

// Work budget per instance, by cell count. Small and mid puzzles get far
// more than they ever need (they solve in a small fraction of it); the
// largest tier is capped so four of them cannot endanger the 60 s wall
// for the whole set even if none of them cracks.
function budgetFor(cells) {
  if (cells <= 900) return 150_000_000;
  if (cells <= 2500) return 400_000_000;
  return 90_000_000;
}

// Solve cheapest first: bank the easy instances before spending work on
// the big ones (the order does not affect any single instance's result).
const jobs = readdirSync(I)
  .sort()
  .map((id) => ({ id, puzzle: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
jobs.sort((a, b) => a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height);
for (const { id, puzzle } of jobs) {
  const grid = new Solver(puzzle).solve(budgetFor(puzzle.width * puzzle.height));
  const rows = [];
  for (let r = 0; r < puzzle.height; r++) {
    let s = '';
    for (let c = 0; c < puzzle.width; c++) s += grid[r * puzzle.width + c] === 1 ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
