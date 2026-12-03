// Nonogram solver v4: exact line propagation (forward/backward DP over block
// placements), probing at the root (each unknown cell tried both ways; a
// value that contradicts is ruled out, and cells both trials agree on are
// kept), then deterministic depth-first search. At a stuck search node the
// solver counts placements per line (capped), branches over the whole line
// when its placement count is small, and otherwise branches on a cell of the
// most constrained line. If the first search exhausts its work budget, a
// second search runs with the opposite cell choice (most biased cell,
// minority value first) on its own budget. One work budget is shared by
// the whole set, which bounds the total running time. Cells: -1 unknown, 0 empty,
// 1 filled. No clock, no randomness, no environment reads: the search budget
// is counted in work units, so two runs on the same set write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;
const CAP = 4096;

function workLimit(w: number, h: number, attempt: number): number {
  const n = w * h;
  if (n <= 900) return 60000;
  if (n <= 2500) return attempt === 0 ? 200000 : 150000;
  return 70000;
}
function probeLimit(w: number, h: number, attempt: number): number {
  const n = w * h;
  if (n <= 900) return 20000;
  if (n <= 2500) return attempt === 0 ? 120000 : 100000;
  return 40000;
}

// One work budget is shared by the whole set of ten puzzles, so the total
// search effort (and with it the running time) stays bounded no matter how
// the individual puzzles behave. Work is counted, never timed, so the cap
// itself is deterministic.
const GLOBAL_WORK_LIMIT = 650000;
const sharedWork = { used: 0 };
function workRemaining(): number {
  return Math.max(0, GLOBAL_WORK_LIMIT - sharedWork.used);
}

// Solve one line: line holds current values, clue the block lengths. Writes
// every cell forced by all placements consistent with the line into out.
// Returns false on contradiction. Two-state forward/backward pass: state 0
// = previous cell is not part of a block, state 1 = a block just ended here.
// Prefix sums make block-clear tests O(1).
function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const n = line.length;
  const k = clue.length;
  const emptyPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
  const clear = (s: number, e: number): boolean => emptyPref[e]! - emptyPref[s]! === 0;
  const W = (k + 1) * 2;
  const idx = (i: number, j: number, s: number): number => (i * W) + j * 2 + s;
  const fwd = new Uint8Array((n + 1) * W);
  fwd[idx(0, 0, 0)] = 1;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= k; j++) {
      if (fwd[idx(i, j, 0)]) {
        if (line[i] !== FILLED) fwd[idx(i + 1, j, 0)] = 1;
        if (j < k) {
          const e = i + clue[j]!;
          if (e <= n && clear(i, e)) fwd[idx(e, j + 1, 1)] = 1;
        }
      }
      if (fwd[idx(i, j, 1)]) {
        if (line[i] !== FILLED) fwd[idx(i + 1, j, 0)] = 1;
      }
    }
  }
  const bwd = new Uint8Array((n + 1) * W);
  bwd[idx(n, k, 0)] = 1;
  bwd[idx(n, k, 1)] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = 0; j <= k; j++) {
      for (let s = 0; s < 2; s++) {
        let ok = false;
        if (s === 1) {
          if (line[i] !== FILLED && bwd[idx(i + 1, j, 0)]) ok = true;
        } else {
          if (line[i] !== FILLED && bwd[idx(i + 1, j, 0)]) ok = true;
          if (!ok && j < k) {
            const e = i + clue[j]!;
            if (e <= n && clear(i, e) && bwd[idx(e, j + 1, 1)]) ok = true;
          }
        }
        bwd[idx(i, j, s)] = ok ? 1 : 0;
      }
    }
  }
  if (!bwd[idx(0, 0, 0)]) return false;
  const canEmpty = new Uint8Array(n);
  for (let c = 0; c < n; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if ((fwd[idx(c, j, 0)] || fwd[idx(c, j, 1)]) && bwd[idx(c + 1, j, 0)]) { canEmpty[c] = 1; break; }
    }
  }
  const canFill = new Uint8Array(n);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s0 = 0; s0 + len <= n; s0++) {
      if (!fwd[idx(s0, j, 0)] || !clear(s0, s0 + len) || !bwd[idx(s0 + len, j + 1, 1)]) continue;
      for (let t = s0; t < s0 + len; t++) canFill[t] = 1;
    }
  }
  for (let c = 0; c < n; c++) {
    if (line[c] !== UNKNOWN) { out[c] = line[c]; continue; }
    const f = canFill[c] === 1;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

type Puzzle = { w: number; h: number; rows: number[][]; cols: number[][] };
type Budget = { work: number; limit: number };

// Propagate lines to a fixed point, starting from the given dirty lines
// (all lines when none are given). grid is changed in place.
// Returns 'solved' | 'stuck' | 'contradiction' | 'over' (work budget spent).
function propagate(p: Puzzle, grid: Int8Array, budget: Budget, initRow?: Uint8Array, initCol?: Uint8Array): string {
  const { w, h } = p;
  const rowDirty = initRow ? initRow.slice() : new Uint8Array(h).fill(1);
  const colDirty = initCol ? initCol.slice() : new Uint8Array(w).fill(1);
  const line = new Int8Array(Math.max(w, h));
  const out = new Int8Array(Math.max(w, h));
  for (;;) {
    let moved = false;
    for (let y = 0; y < h; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < w; x++) { line[x] = grid[y * w + x]!; if (line[x] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++budget.work > budget.limit) return 'over';
      const sub = line.subarray(0, w);
      const o = out.subarray(0, w);
      if (!solveLine(sub, p.rows[y]!, o)) return 'contradiction';
      for (let x = 0; x < w; x++) if (o[x] !== sub[x]) { grid[y * w + x] = o[x]!; colDirty[x] = 1; moved = true; }
    }
    for (let x = 0; x < w; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < h; y++) { line[y] = grid[y * w + x]!; if (line[y] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++budget.work > budget.limit) return 'over';
      const sub = line.subarray(0, h);
      const o = out.subarray(0, h);
      if (!solveLine(sub, p.cols[x]!, o)) return 'contradiction';
      for (let y = 0; y < h; y++) if (o[y] !== sub[y]) { grid[y * w + x] = o[y]!; rowDirty[y] = 1; moved = true; }
    }
    if (!moved) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

// Probing on grid (changed in place): after line propagation, try every
// unknown cell both ways (most constrained cells first). A value that
// contradicts is ruled out; cells both trials agree on are kept. Repeats
// until a full pass moves nothing, a trial solves the puzzle, or the probe
// work limit is spent. Returns the propagate-style status.
function probe(p: Puzzle, grid: Int8Array, budget: Budget, probeWork: number): string {
  const { w, h } = p;
  const probeBudget: Budget = { work: 0, limit: probeWork };
  let st = propagate(p, grid, budget);
  if (st !== 'stuck') return st;
  const rowUnk = new Int32Array(h);
  const colUnk = new Int32Array(w);
  for (let pass = 0; pass < 4; pass++) {
    // Order unknown cells by how constrained their lines are.
    rowUnk.fill(0); colUnk.fill(0);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (grid[y * w + x] === UNKNOWN) { rowUnk[y]++; colUnk[x]++; }
    const cells: number[] = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
    cells.sort((a, b) => {
      const sa = rowUnk[(a / w) | 0]! + colUnk[a % w]!;
      const sb = rowUnk[(b / w) | 0]! + colUnk[b % w]!;
      return sa - sb || a - b;
    });
    let moved = false;
    let triedSinceMove = 0;
    for (const cell of cells) {
      if (grid[cell] !== UNKNOWN) continue;
      if (probeBudget.work > probeBudget.limit) return 'stuck';
      const y = (cell / w) | 0;
      const x = cell % w;
      const dr = new Uint8Array(h); dr[y] = 1;
      const dc = new Uint8Array(w); dc[x] = 1;
      const trial = (value: number): { grid: Int8Array; status: string } => {
        const g = grid.slice();
        g[cell] = value;
        const tb: Budget = { work: 0, limit: probeBudget.limit - probeBudget.work };
        const s = propagate(p, g, tb, dr, dc);
        probeBudget.work += tb.work;
        return { grid: g, status: s };
      };
      const a = trial(FILLED);
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      const b = trial(EMPTY);
      if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return 'solved'; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') {
        grid.set(b.grid); moved = true; triedSinceMove = 0;
        st = propagate(p, grid, budget);
        if (st !== 'stuck') return st;
        continue;
      }
      if (b.status === 'contradiction') {
        grid.set(a.grid); moved = true; triedSinceMove = 0;
        st = propagate(p, grid, budget);
        if (st !== 'stuck') return st;
        continue;
      }
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
          grid[i] = a.grid[i]; changed = true;
        }
      }
      if (changed) {
        moved = true; triedSinceMove = 0;
        st = propagate(p, grid, budget);
        if (st !== 'stuck') return st;
      } else {
        triedSinceMove++;
        // Probing is paying nothing on this puzzle: stop early.
        if (triedSinceMove >= 600 && !moved) return 'stuck';
      }
    }
    if (!moved) break;
  }
  return 'stuck';
}

// Number of placements of one line consistent with its current values,
// capped at CAP. Forward counting pass only.
function countPlacements(line: Int8Array, clue: number[]): number {
  const n = line.length;
  const k = clue.length;
  const emptyPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
  const W = (k + 1) * 2;
  const idx = (i: number, j: number, s: number): number => (i * W) + j * 2 + s;
  const fwd = new Uint32Array((n + 1) * W);
  fwd[idx(0, 0, 0)] = 1;
  const add = (i: number, j: number, s: number, v: number): void => {
    const t = fwd[idx(i, j, s)]! + v;
    fwd[idx(i, j, s)] = t > CAP ? CAP : t;
  };
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= k; j++) {
      const v0 = fwd[idx(i, j, 0)];
      if (v0) {
        if (line[i] !== FILLED) add(i + 1, j, 0, v0);
        if (j < k) {
          const e = i + clue[j]!;
          if (e <= n && emptyPref[e]! - emptyPref[i]! === 0) add(e, j + 1, 1, v0);
        }
      }
      const v1 = fwd[idx(i, j, 1)];
      if (v1 && line[i] !== FILLED) add(i + 1, j, 0, v1);
    }
  }
  const t = fwd[idx(n, k, 0)]! + fwd[idx(n, k, 1)]!;
  return t > CAP ? CAP : t;
}

// For one line, the number of placements (capped) in which each cell is
// filled, using forward and backward counting passes.
function fillCounts(line: Int8Array, clue: number[]): { total: number; fill: Uint32Array } {
  const n = line.length;
  const k = clue.length;
  const emptyPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
  const clear = (s: number, e: number): boolean => emptyPref[e]! - emptyPref[s]! === 0;
  const W = (k + 1) * 2;
  const idx = (i: number, j: number, s: number): number => (i * W) + j * 2 + s;
  const fwd = new Uint32Array((n + 1) * W);
  fwd[idx(0, 0, 0)] = 1;
  const addF = (i: number, j: number, s: number, v: number): void => {
    const t = fwd[idx(i, j, s)]! + v;
    fwd[idx(i, j, s)] = t > CAP ? CAP : t;
  };
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= k; j++) {
      const v0 = fwd[idx(i, j, 0)];
      if (v0) {
        if (line[i] !== FILLED) addF(i + 1, j, 0, v0);
        if (j < k) { const e = i + clue[j]!; if (e <= n && clear(i, e)) addF(e, j + 1, 1, v0); }
      }
      const v1 = fwd[idx(i, j, 1)];
      if (v1 && line[i] !== FILLED) addF(i + 1, j, 0, v1);
    }
  }
  const bwd = new Uint32Array((n + 1) * W);
  bwd[idx(n, k, 0)] = 1;
  bwd[idx(n, k, 1)] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = 0; j <= k; j++) {
      for (let s = 0; s < 2; s++) {
        let v = 0;
        if (s === 1) {
          if (line[i] !== FILLED) v = bwd[idx(i + 1, j, 0)]!;
        } else {
          if (line[i] !== FILLED) v += bwd[idx(i + 1, j, 0)]!;
          if (j < k) { const e = i + clue[j]!; if (e <= n && clear(i, e)) v += bwd[idx(e, j + 1, 1)]!; }
        }
        bwd[idx(i, j, s)] = v > CAP ? CAP : v;
      }
    }
  }
  const total0 = fwd[idx(n, k, 0)]! + fwd[idx(n, k, 1)]!;
  const total = total0 > CAP ? CAP : total0;
  const fill = new Uint32Array(n);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s0 = 0; s0 + len <= n; s0++) {
      const pre = fwd[idx(s0, j, 0)]!;
      if (!pre || !clear(s0, s0 + len)) continue;
      const suf = bwd[idx(s0 + len, j + 1, 1)]!;
      if (!suf) continue;
      const ways = pre * suf > CAP ? CAP : pre * suf;
      for (let t = s0; t < s0 + len; t++) { const s = fill[t]! + ways; fill[t] = s > CAP ? CAP : s; }
    }
  }
  return { total, fill };
}

// All placements of one line consistent with its current values, as arrays
// of 0/1. Only called when the placement count is small.
function enumeratePlacements(line: Int8Array, clue: number[], limit: number): Int8Array[] {
  const n = line.length;
  const k = clue.length;
  const out: Int8Array[] = [];
  const cur = new Int8Array(n);
  const rec = (pos: number, j: number, needGap: boolean): void => {
    if (out.length >= limit) return;
    if (j === k) {
      for (let t = pos; t < n; t++) {
        if (line[t] === FILLED) return;
        cur[t] = EMPTY;
      }
      out.push(cur.slice());
      return;
    }
    if (needGap) {
      if (pos >= n || line[pos] === FILLED) return;
      cur[pos] = EMPTY;
      rec(pos + 1, j, false);
      return;
    }
    if (pos < n && line[pos] !== FILLED) {
      cur[pos] = EMPTY;
      rec(pos + 1, j, false);
    }
    const len = clue[j]!;
    const e = pos + len;
    if (e <= n) {
      let ok = true;
      for (let t = pos; t < e; t++) if (line[t] === EMPTY) { ok = false; break; }
      if (ok) {
        for (let t = pos; t < e; t++) cur[t] = FILLED;
        rec(e, j + 1, true);
      }
    }
  };
  rec(0, 0, false);
  return out;
}

function solvePuzzle(p: Puzzle): Int8Array {
  const budget: Budget = { work: 0, limit: Math.min(workLimit(p.w, p.h, 0), workRemaining()) };
  let aborted = false;
  const start = new Int8Array(p.w * p.h).fill(UNKNOWN);
  let strategy = 0;

  const lineBuf = new Int8Array(Math.max(p.w, p.h));

  const dfs = (grid: Int8Array, depth: number): Int8Array | null => {
    if (aborted) return null;
    let st: string;
    if (depth === 0) {
      st = probe(p, grid, budget, probeLimit(p.w, p.h, strategy));
      if (budget.work > budget.limit) { aborted = true; return null; }
    } else {
      st = propagate(p, grid, budget);
    }
    if (st === 'solved') return grid;
    if (st === 'contradiction') return null;
    if (st === 'over') { aborted = true; return null; }
    let bestCount = Infinity;
    let bestIsRow = true;
    let bestIdx = -1;
    for (let y = 0; y < p.h; y++) {
      let unknown = 0;
      for (let x = 0; x < p.w; x++) { lineBuf[x] = grid[y * p.w + x]!; if (lineBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++budget.work > budget.limit) { aborted = true; return null; }
      const c = countPlacements(lineBuf.subarray(0, p.w), p.rows[y]!);
      if (c < bestCount) { bestCount = c; bestIsRow = true; bestIdx = y; }
    }
    for (let x = 0; x < p.w; x++) {
      let unknown = 0;
      for (let y = 0; y < p.h; y++) { lineBuf[y] = grid[y * p.w + x]!; if (lineBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++budget.work > budget.limit) { aborted = true; return null; }
      const c = countPlacements(lineBuf.subarray(0, p.h), p.cols[x]!);
      if (c < bestCount) { bestCount = c; bestIsRow = false; bestIdx = x; }
    }
    if (bestIdx < 0) return null;
    if (bestCount <= 48) {
      const len = bestIsRow ? p.w : p.h;
      for (let t = 0; t < len; t++) lineBuf[t] = bestIsRow ? grid[bestIdx * p.w + t]! : grid[t * p.w + bestIdx]!;
      const clue = bestIsRow ? p.rows[bestIdx]! : p.cols[bestIdx]!;
      const placements = enumeratePlacements(lineBuf.subarray(0, len), clue, bestCount);
      for (const pl of placements) {
        const child = grid.slice();
        for (let t = 0; t < len; t++) {
          if (bestIsRow) child[bestIdx * p.w + t] = pl[t]!;
          else child[t * p.w + bestIdx] = pl[t]!;
        }
        const r = dfs(child, depth + 1);
        if (r) return r;
        if (aborted) return null;
      }
      return null;
    }
    const len = bestIsRow ? p.w : p.h;
    for (let t = 0; t < len; t++) lineBuf[t] = bestIsRow ? grid[bestIdx * p.w + t]! : grid[t * p.w + bestIdx]!;
    const clue = bestIsRow ? p.rows[bestIdx]! : p.cols[bestIdx]!;
    const { total, fill } = fillCounts(lineBuf.subarray(0, len), clue);
    let cell = -1;
    let bestBal = strategy === 0 ? Infinity : -1;
    let cellFill = 0;
    for (let t = 0; t < len; t++) {
      if (lineBuf[t] !== UNKNOWN) continue;
      const bal = Math.abs(fill[t]! * 2 - total);
      if (strategy === 0 ? bal < bestBal : bal > bestBal) {
        bestBal = bal;
        cell = bestIsRow ? bestIdx * p.w + t : t * p.w + bestIdx;
        cellFill = fill[t]!;
      }
    }
    if (cell < 0) return null;
    const majorityFirst = cellFill * 2 >= total;
    const order = strategy === 0
      ? (majorityFirst ? [FILLED, EMPTY] : [EMPTY, FILLED])
      : (majorityFirst ? [EMPTY, FILLED] : [FILLED, EMPTY]);
    for (const v of order) {
      const child = grid.slice();
      child[cell] = v;
      const r = dfs(child, depth + 1);
      if (r) return r;
      if (aborted) return null;
    }
    return null;
  };

  let solved = dfs(start, 0);
  sharedWork.used += budget.work;
  if (solved) return solved;
  // Second attempt with the alternate branching strategy (most biased cell
  // first, minority value first) on a fresh work budget.
  if (workRemaining() > 0) {
    strategy = 1;
    budget.limit = Math.min(workLimit(p.w, p.h, 1), workRemaining());
    budget.work = 0;
    aborted = false;
    solved = dfs(start, 0);
    sharedWork.used += budget.work;
    if (solved) return solved;
  }
  const fallback = new Int8Array(p.w * p.h).fill(UNKNOWN);
  const b2: Budget = { work: 0, limit: Math.min(workLimit(p.w, p.h, 0), workRemaining()) };
  propagate(p, fallback, b2);
  for (let i = 0; i < fallback.length; i++) if (fallback[i] === UNKNOWN) fallback[i] = EMPTY;
  return fallback;
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number);
  const parseClue = (s: string): number[] => {
    const t = s.trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < h!; y++) rows.push(parseClue(lines[1 + y] ?? '0'));
  for (let x = 0; x < w!; x++) cols.push(parseClue(lines[1 + h! + x] ?? '0'));
  return { w: w!, h: h!, rows, cols };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  const rows: string[] = [];
  for (let y = 0; y < puzzle.h; y++) {
    let s = '';
    for (let x = 0; x < puzzle.w; x++) s += grid[y * puzzle.w + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
