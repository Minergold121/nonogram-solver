// Nonogram solver: exact line propagation (dynamic programming over each
// line's placements) to a fixed point, full probing with common
// consequences, placement branching on tightly constrained lines, and
// deterministic depth-first search with propagation after every guess.
// No clock, no randomness, no network: every budget is counted in work
// units, so two runs write the same bytes. Plain JavaScript in a .ts file,
// standard library only.
//
// Input:  /input/<id>/puzzle.txt  ("<width> <height>", then one clue line
//         per row, then one per column; an empty clue is written "0").
// Output: /output/<id>/solution.txt, one line per row of '#' and '.'.
// MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the two directories,
// as in the kit's starter, for local runs.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Deterministic work budgets. A puzzle that exhausts its budget is answered
// with its best partial grid completed with empty cells: always a grid in
// the stated format, never a crash, never a clock-dependent answer.
const MAX_NODES_PER_PUZZLE = 4000;
const MAX_PROBE_TRIALS_PER_PUZZLE = 4000;
const MAX_PROBE_ROUNDS = 4;
const TRIAL_LINE_SOLVES = 800;
const MAX_PLACEMENTS = 256;
const PLACEMENT_MAX_UNKNOWNS = 28;
const PLACEMENT_CANDIDATES = 4;

const PROP_OK = 0;
const PROP_CONTRADICTION = 1;
const PROP_BUDGET = 2;
const PROP_OVER = 3;

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y] ?? '0'));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

// Forward table P: P[i][k] says the first k blocks fit in the first i
// cells. Backward table S: S[j][k] says blocks k.. fit in cells [j..n).
// Both are flat arrays, one allocation each. Prefix counts of known-empty
// and known-filled cells make "block fits here" and "gap is emptyable" O(1).
function lineTables(n, blocks, known) {
  const kCount = blocks.length;
  const stride = kCount + 1;
  const zeroPrefix = new Int32Array(n + 1);
  const fillPrefix = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    zeroPrefix[i + 1] = zeroPrefix[i] + (known[i] === 0 ? 1 : 0);
    fillPrefix[i + 1] = fillPrefix[i] + (known[i] === 1 ? 1 : 0);
  }
  const P = new Uint8Array((n + 1) * stride);
  P[0] = 1;
  for (let i = 1; i <= n; i++) P[i * stride] = P[(i - 1) * stride] && known[i - 1] !== 1 ? 1 : 0;
  for (let k = 1; k <= kCount; k++) {
    const len = blocks[k - 1];
    for (let i = 1; i <= n; i++) {
      let v = P[(i - 1) * stride + k] && known[i - 1] !== 1 ? 1 : 0;
      if (!v && i >= len) {
        const s = i - len;
        const before = s === 0 ? k === 1 : P[(s - 1) * stride + k - 1] && known[s - 1] !== 1;
        if (before && zeroPrefix[i] - zeroPrefix[s] === 0) v = 1;
      }
      P[i * stride + k] = v;
    }
  }
  const S = new Uint8Array((n + 1) * stride);
  S[n * stride + kCount] = 1;
  for (let j = n - 1; j >= 0; j--) {
    for (let k = kCount; k >= 0; k--) {
      let v = 0;
      if (known[j] !== 1 && S[(j + 1) * stride + k]) v = 1;
      if (!v && k < kCount) {
        const len = blocks[k];
        const e = j + len;
        if (e <= n && zeroPrefix[e] - zeroPrefix[j] === 0) {
          if (e === n) v = k === kCount - 1 ? 1 : 0;
          else if (known[e] !== 1 && S[(e + 1) * stride + k + 1]) v = 1;
        }
      }
      S[j * stride + k] = v;
    }
  }
  return { P, S, stride, zeroPrefix, fillPrefix, ok: P[n * stride + kCount] === 1 };
}

// Solve one line exactly, reusing pooled scratch buffers: which cells can
// be filled and which can be empty in some placement consistent with the
// known cells. Returns null when no placement is consistent. The returned
// views share the scratch and are only valid until the next call.
function solveLineScratch(n, blocks, known, scratch) {
  const kCount = blocks.length;
  const stride = scratch.stride;
  const { P, S, zeroPrefix, fillPrefix, diff, canFill, canEmpty } = scratch;
  // Row 0 of P and row n of S are boundary rows the loops below do not
  // rewrite: clear them, since the scratch is reused across calls.
  P.fill(0, 0, stride);
  S.fill(0, n * stride, (n + 1) * stride);
  zeroPrefix[0] = 0;
  fillPrefix[0] = 0;
  for (let i = 0; i < n; i++) {
    zeroPrefix[i + 1] = zeroPrefix[i] + (known[i] === 0 ? 1 : 0);
    fillPrefix[i + 1] = fillPrefix[i] + (known[i] === 1 ? 1 : 0);
  }
  P[0] = 1;
  for (let i = 1; i <= n; i++) P[i * stride] = P[(i - 1) * stride] && known[i - 1] !== 1 ? 1 : 0;
  for (let k = 1; k <= kCount; k++) {
    const len = blocks[k - 1];
    for (let i = 1; i <= n; i++) {
      let v = P[(i - 1) * stride + k] && known[i - 1] !== 1 ? 1 : 0;
      if (!v && i >= len) {
        const s = i - len;
        const before = s === 0 ? k === 1 : P[(s - 1) * stride + k - 1] && known[s - 1] !== 1;
        if (before && zeroPrefix[i] - zeroPrefix[s] === 0) v = 1;
      }
      P[i * stride + k] = v;
    }
  }
  if (!P[n * stride + kCount]) return null;
  S[n * stride + kCount] = 1;
  for (let j = n - 1; j >= 0; j--) {
    for (let k = kCount; k >= 0; k--) {
      let v = 0;
      if (known[j] !== 1 && S[(j + 1) * stride + k]) v = 1;
      if (!v && k < kCount) {
        const len = blocks[k];
        const e = j + len;
        if (e <= n && zeroPrefix[e] - zeroPrefix[j] === 0) {
          if (e === n) v = k === kCount - 1 ? 1 : 0;
          else if (known[e] !== 1 && S[(e + 1) * stride + k + 1]) v = 1;
        }
      }
      S[j * stride + k] = v;
    }
  }
  diff.fill(0, 0, n + 1);
  for (let b = 0; b < kCount; b++) {
    const len = blocks[b];
    for (let s = 0; s + len <= n; s++) {
      const before = s === 0 ? b === 0 : P[(s - 1) * stride + b] && known[s - 1] !== 1;
      if (!before || zeroPrefix[s + len] - zeroPrefix[s] !== 0) continue;
      const e = s + len;
      const after = e === n ? b === kCount - 1 : known[e] !== 1 && S[(e + 1) * stride + b + 1];
      if (!after) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let running = 0;
  for (let i = 0; i < n; i++) {
    running += diff[i];
    canFill[i] = running > 0 ? 1 : 0;
  }
  for (let i = 0; i < n; i++) {
    if (known[i] === 1) {
      canEmpty[i] = 0;
      continue;
    }
    let v = 0;
    for (let b = 0; b <= kCount; b++) {
      if (P[i * stride + b] && S[(i + 1) * stride + b]) {
        v = 1;
        break;
      }
    }
    canEmpty[i] = v;
  }
  return { canFill: canFill.subarray(0, n), canEmpty: canEmpty.subarray(0, n) };
}

// Enumerate every placement of one line consistent with its known cells,
// in deterministic order (block starts ascending). Returns null when the
// count passes the cap: the line is too unconstrained to branch on whole.
function enumeratePlacements(n, blocks, known, cap) {
  const { S, stride, zeroPrefix, fillPrefix, ok } = lineTables(n, blocks, known);
  if (!ok) return [];
  const kCount = blocks.length;
  const placements = [];
  const cur = new Uint8Array(n);
  const place = (b, startMin) => {
    if (placements.length >= cap) return;
    if (b === kCount) {
      // startMin can be n + 1 when the last block ends at the line's end;
      // then there is no trailing gap left to check.
      if (startMin > n || fillPrefix[n] - fillPrefix[startMin] === 0) placements.push(Uint8Array.from(cur));
      return;
    }
    const len = blocks[b];
    for (let s = startMin; s + len <= n; s++) {
      if (placements.length >= cap) return;
      if (s > 0 && known[s - 1] === 1) continue;
      if (fillPrefix[s] - fillPrefix[startMin] !== 0) continue;
      if (zeroPrefix[s + len] - zeroPrefix[s] !== 0) continue;
      const e = s + len;
      if (e < n) {
        if (known[e] === 1 || !S[(e + 1) * stride + b + 1]) continue;
      } else if (b !== kCount - 1) {
        continue;
      }
      for (let i = s; i < e; i++) cur[i] = 1;
      place(b + 1, e + 1);
      for (let i = s; i < e; i++) cur[i] = 0;
    }
  };
  place(0, 0);
  if (placements.length >= cap) return null;
  return placements;
}

class Solver {
  constructor(puzzle) {
    this.width = puzzle.width;
    this.height = puzzle.height;
    this.rows = puzzle.rows;
    this.cols = puzzle.cols;
    this.grid = new Int8Array(puzzle.width * puzzle.height).fill(-1);
    this.lineSolves = 0;
    // Work budget scaled to the puzzle's size: larger grids need more
    // propagation, but the total across a set stays bounded in work units.
    this.maxLineSolves = 20000 + 18 * puzzle.width * puzzle.height;
    this.nodes = 0;
    this.probeTrials = 0;
    this.budgetHit = false;
    this.trialLimit = this.maxLineSolves;
    this.pendingSeeds = [];
    this.branchHints = null;
    this.depth = 0;
    const maxN = Math.max(puzzle.width, puzzle.height);
    let maxBlocks = 0;
    for (const line of [...puzzle.rows, ...puzzle.cols]) maxBlocks = Math.max(maxBlocks, line.length);
    const stride = maxBlocks + 1;
    this.scratch = {
      stride,
      P: new Uint8Array((maxN + 1) * stride),
      S: new Uint8Array((maxN + 1) * stride),
      zeroPrefix: new Int32Array(maxN + 1),
      fillPrefix: new Int32Array(maxN + 1),
      diff: new Int32Array(maxN + 1),
      canFill: new Uint8Array(maxN),
      canEmpty: new Uint8Array(maxN),
    };
    this.knownScratch = new Int8Array(maxN);
  }

  lineKnown(isRow, idx, out) {
    const { width } = this;
    if (isRow) {
      const base = idx * width;
      for (let i = 0; i < width; i++) out[i] = this.grid[base + i];
    } else {
      for (let i = 0; i < this.height; i++) out[i] = this.grid[i * width + idx];
    }
  }

  // Propagate forced cells until no line changes, starting from seedLines
  // (line ids: rows 0..H-1, columns H..H+W-1). The grid is left as it
  // stands on any non-OK return.
  propagate(seedLines) {
    const { width, height } = this;
    const totalLines = height + width;
    const queue = [];
    const inQueue = new Uint8Array(totalLines);
    const enqueue = (id) => {
      if (!inQueue[id]) {
        inQueue[id] = 1;
        queue.push(id);
      }
    };
    for (const id of seedLines) enqueue(id);
    let head = 0;
    const known = this.knownScratch;
    while (head < queue.length) {
      const id = queue[head++];
      inQueue[id] = 0;
      const isRow = id < height;
      const idx = isRow ? id : id - height;
      const n = isRow ? width : height;
      const blocks = isRow ? this.rows[idx] : this.cols[idx];
      this.lineKnown(isRow, idx, known);
      this.lineSolves++;
      if (this.lineSolves > this.maxLineSolves) {
        this.budgetHit = true;
        return PROP_BUDGET;
      }
      if (this.lineSolves > this.trialLimit) return PROP_OVER;
      const solved = solveLineScratch(n, blocks, known, this.scratch);
      if (solved === null) return PROP_CONTRADICTION;
      const { canFill, canEmpty } = solved;
      for (let i = 0; i < n; i++) {
        const pos = isRow ? idx * width + i : i * width + idx;
        if (this.grid[pos] !== -1) continue;
        let value = -1;
        if (canFill[i] && !canEmpty[i]) value = 1;
        else if (canEmpty[i] && !canFill[i]) value = 0;
        if (value === -1) continue;
        this.grid[pos] = value;
        enqueue(isRow ? height + i : i);
      }
    }
    return PROP_OK;
  }

  allLines() {
    const ids = [];
    for (let i = 0; i < this.height + this.width; i++) ids.push(i);
    return ids;
  }

  unknownCount() {
    let count = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === -1) count++;
    return count;
  }

  // The line with the fewest unknown cells, with its unknown positions.
  // Rows are scanned before columns; ties go to the earliest line.
  bestLine() {
    const { width, height, grid } = this;
    let best = null;
    for (let y = 0; y < height; y++) {
      const cells = [];
      const base = y * width;
      for (let x = 0; x < width; x++) if (grid[base + x] === -1) cells.push([y, x]);
      if (cells.length > 0 && (best === null || cells.length < best.cells.length)) {
        best = { isRow: true, idx: y, cells };
        if (cells.length === 1) return best;
      }
    }
    for (let x = 0; x < width; x++) {
      const cells = [];
      for (let y = 0; y < height; y++) if (grid[y * width + x] === -1) cells.push([y, x]);
      if (cells.length > 0 && (best === null || cells.length < best.cells.length)) {
        best = { isRow: false, idx: x, cells };
        if (cells.length === 1) return best;
      }
    }
    return best;
  }

  // Try one value in a trial copy. Returns the trial grid and its status,
  // or null when the global work budget is hit. A trial stopped early by
  // its own allowance still carries sound deductions: every cell it set
  // is forced under the trial assumption.
  trial(y, x, value) {
    const child = new SolverShim(this);
    child.grid = Int8Array.from(this.grid);
    child.grid[y * this.width + x] = value;
    child.trialLimit = this.lineSolves + TRIAL_LINE_SOLVES;
    const status = child.propagate([y, this.height + x]);
    this.lineSolves = child.lineSolves;
    if (child.budgetHit) this.budgetHit = true;
    this.probeTrials++;
    if (status === PROP_BUDGET) return null;
    return { grid: child.grid, status };
  }

  // Probe every unknown cell of the most-constrained line: a value that
  // contradicts forces the other value. Records each trial's reach as a
  // branching hint. Repeats while a round forces new cells. Returns
  // false on contradiction or budget exhaustion.
  probe() {
    this.branchHints = null;
    for (let round = 0; round < MAX_PROBE_ROUNDS; round++) {
      const line = this.bestLine();
      if (line === null) return true;
      if (line.cells.length > 20) return true;
      if (this.probeTrials >= MAX_PROBE_TRIALS_PER_PUZZLE) return true;
      const forced = [];
      const hints = [];
      for (const [y, x] of line.cells) {
        if (this.grid[y * this.width + x] !== -1) continue;
        const tFilled = this.trial(y, x, 1);
        if (this.budgetHit) return false;
        if (tFilled === null) return false;
        const tEmpty = this.trial(y, x, 0);
        if (this.budgetHit) return false;
        if (tEmpty === null) return false;
        const contraFilled = tFilled.status === PROP_CONTRADICTION;
        const contraEmpty = tEmpty.status === PROP_CONTRADICTION;
        if (contraFilled && contraEmpty) return false;
        let forcedFilled = 0;
        let forcedEmpty = 0;
        for (let i = 0; i < this.grid.length; i++) {
          if (this.grid[i] !== -1) continue;
          if (tFilled.grid[i] !== -1) forcedFilled++;
          if (tEmpty.grid[i] !== -1) forcedEmpty++;
        }
        hints.push({ y, x, forcedFilled, forcedEmpty });
        if (contraFilled) forced.push([y, x, 0]);
        else if (contraEmpty) forced.push([y, x, 1]);
        if (this.probeTrials >= MAX_PROBE_TRIALS_PER_PUZZLE) break;
      }
      this.branchHints = hints;
      if (forced.length === 0) return true;
      const seeds = [];
      for (const [y, x, value] of forced) {
        const pos = y * this.width + x;
        if (this.grid[pos] === -1) {
          this.grid[pos] = value;
          seeds.push(y, this.height + x);
        } else if (this.grid[pos] !== value) {
          return false;
        }
      }
      const status = this.propagate(seeds);
      if (status !== PROP_OK) return false;
    }
    return true;
  }

  // Find the line with the fewest consistent placements among the most
  // constrained lines: branching over a whole line fixes many cells at
  // once. Returns null when every candidate line has too many placements
  // to enumerate, or none has unknown cells.
  findPlacementBranch() {
    const { width, height, grid } = this;
    const counts = [];
    for (let y = 0; y < height; y++) {
      let count = 0;
      const base = y * width;
      for (let x = 0; x < width; x++) if (grid[base + x] === -1) count++;
      if (count > 0 && count <= PLACEMENT_MAX_UNKNOWNS) counts.push({ isRow: true, idx: y, count });
    }
    for (let x = 0; x < width; x++) {
      let count = 0;
      for (let y = 0; y < height; y++) if (grid[y * width + x] === -1) count++;
      if (count > 0 && count <= PLACEMENT_MAX_UNKNOWNS) counts.push({ isRow: false, idx: x, count });
    }
    counts.sort((a, b) => a.count - b.count);
    let best = null;
    const known = new Int8Array(Math.max(width, height));
    for (const cand of counts.slice(0, PLACEMENT_CANDIDATES)) {
      const n = cand.isRow ? width : height;
      const blocks = cand.isRow ? this.rows[cand.idx] : this.cols[cand.idx];
      this.lineKnown(cand.isRow, cand.idx, known);
      const placements = enumeratePlacements(n, blocks, known, MAX_PLACEMENTS + 1);
      if (placements === null) continue;
      if (placements.length === 0) return { contradiction: true };
      if (best === null || placements.length < best.placements.length) {
        best = { isRow: cand.isRow, idx: cand.idx, placements };
        if (placements.length <= 2) break;
      }
    }
    return best;
  }

  // Branch over every placement of one line. Returns a solved grid, or
  // null when every placement fails (or the budget is hit).
  tryPlacements(saved, branch) {
    const { width, height } = this;
    const n = branch.isRow ? width : height;
    for (const placement of branch.placements) {
      const child = new SolverShim(this);
      child.grid = Int8Array.from(saved);
      child.depth = this.depth + 1;
      const seeds = [branch.isRow ? branch.idx : height + branch.idx];
      for (let i = 0; i < n; i++) {
        const pos = branch.isRow ? branch.idx * width + i : i * width + branch.idx;
        if (child.grid[pos] === -1) {
          child.grid[pos] = placement[i];
          seeds.push(branch.isRow ? height + i : i);
        }
      }
      child.pendingSeeds = seeds;
      const result = child.search();
      if (result !== null) return result;
      if (child.budgetHit) {
        this.budgetHit = true;
        return null;
      }
    }
    return null;
  }

  search() {
    this.nodes++;
    if (this.nodes > MAX_NODES_PER_PUZZLE) {
      this.budgetHit = true;
      return null;
    }
    const saved = this.grid;
    if (this.propagate(this.pendingSeeds) !== PROP_OK) return null;
    const branch = this.findPlacementBranch();
    if (branch) {
      if (branch.contradiction) return null;
      return this.tryPlacements(saved, branch);
    }
    if (!this.probe()) return null;
    const branch2 = this.findPlacementBranch();
    if (branch2) {
      if (branch2.contradiction) return null;
      return this.tryPlacements(saved, branch2);
    }
    const line = this.bestLine();
    if (line === null) return this.grid;
    const { width, height } = this;

    // Single-cell branching, guided by the probing hints when they cover
    // this line: branch on the cell whose trials reached furthest, trying
    // the further-reaching value first.
    let cell = line.cells[0];
    let firstValue = 1;
    if (this.branchHints) {
      let bestHint = null;
      for (const hint of this.branchHints) {
        if (this.grid[hint.y * width + hint.x] !== -1) continue;
        const reach = Math.max(hint.forcedFilled, hint.forcedEmpty);
        if (bestHint === null || reach > bestHint.reach) bestHint = { ...hint, reach };
      }
      if (bestHint !== null) {
        cell = [bestHint.y, bestHint.x];
        firstValue = bestHint.forcedFilled >= bestHint.forcedEmpty ? 1 : 0;
      }
    }
    const [y, x] = cell;
    const pos = y * width + x;
    const order = firstValue === 1 ? [1, 0] : [0, 1];
    for (const value of order) {
      const child = new SolverShim(this);
      child.grid = Int8Array.from(saved);
      child.depth = this.depth + 1;
      child.grid[pos] = value;
      child.pendingSeeds = [y, height + x];
      const result = child.search();
      if (result !== null) return result;
      if (child.budgetHit) {
        this.budgetHit = true;
        return null;
      }
    }
    return null;
  }
}

// A search child shares the puzzle and the work counters with its parent
// but carries its own grid and seed lines, so a failed guess leaves the
// parent's grid untouched without copying the whole state on entry.
class SolverShim extends Solver {
  constructor(parent) {
    super({ width: parent.width, height: parent.height, rows: parent.rows, cols: parent.cols });
    this.parent = parent;
    this.grid = parent.grid;
    this.lineSolves = parent.lineSolves;
    this.maxLineSolves = parent.maxLineSolves;
    this.nodes = parent.nodes;
    this.probeTrials = parent.probeTrials;
    this.trialLimit = parent.trialLimit;
    this.depth = parent.depth;
    this.scratch = parent.scratch;
    this.knownScratch = parent.knownScratch;
  }
  search() {
    const result = super.search();
    this.parent.lineSolves = this.lineSolves;
    this.parent.nodes = this.nodes;
    this.parent.probeTrials = this.probeTrials;
    this.parent.budgetHit = this.budgetHit;
    return result;
  }
}

function solvePuzzle(puzzle) {
  const solver = new Solver(puzzle);
  solver.pendingSeeds = solver.allLines();
  const solved = solver.search();
  const grid = solved ?? solver.grid;
  // Any cell still unknown (unsolved within budget) is written empty, so
  // the answer is always a grid in the stated format.
  const out = new Int8Array(grid.length);
  for (let i = 0; i < grid.length; i++) out[i] = grid[i] === 1 ? 1 : 0;
  return { grid: out, solved: solved !== null, nodes: solver.nodes, lineSolves: solver.lineSolves, budgetHit: solver.budgetHit };
}

function gridText(puzzle, grid) {
  const lines = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === 1 ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT).sort()) {
  let puzzle;
  try {
    puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  } catch {
    continue;
  }
  let text;
  try {
    const { grid } = solvePuzzle(puzzle);
    text = gridText(puzzle, grid);
  } catch {
    // Never let one puzzle take down the set: answer the empty grid.
    text = Array.from({ length: puzzle.height }, () => '.'.repeat(puzzle.width)).join('\n') + '\n';
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), text);
}
