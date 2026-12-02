// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Written from scratch in this build session. Node 22, stdlib only.
// Fully deterministic: no clock, no randomness, no environment reads
// beyond MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR.
// Strategy, in words: exact line solving (dynamic programming over block
// placements, forced cells are those equal in every placement), placement
// probing (try each placement of a line, keep what survives propagation),
// then deterministic depth-first search with full propagation at every
// node. Work budgets are sized by grid area, never by wall time, so two
// executions are byte-identical.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Tuning, all counts of work (never time).
const PROBE_ROUNDS = 12; // probing rounds per instance at most
const PROBE_CAP = 60; // placements enumerated per probed line at most
const CELL_PROBE_TRIALS_PER_AREA = 20; // cell-probe trials per grid cell at most
const CELL_PROBE_PASSES = 8; // cell-probe passes at most
const BRANCH_CAP = 400; // placements enumerated per branched line at most
const GUESS_CAP = 200; // placements sampled per line for the fallback guess
const GLOBAL_NODE_LIMIT = 60000; // DFS nodes over the whole set at most

// ---------------------------------------------------------------------------
// Exact line solver: dynamic programming over the placements of one line.
// cells: Int8Array of length n, -1 unknown / 0 empty / 1 filled.
// clue: array of block lengths (empty array means the line must be empty).
// P[b][i]: first b blocks fit inside cells [0..i).
// Q[b][i]: first b blocks fit inside cells [0..i) and cell i-1 is a gap.
// PS[b][i]: blocks b.. fit inside cells [i..n).
// QS[b][i]: blocks b.. fit inside cells [i..n) and cell i is a gap.
// A cell can be filled iff some block has a valid start covering it; it can
// be empty iff some split leaves it in a gap. A cell forced in every
// placement is forced overall; no placement at all means contradiction.
// ---------------------------------------------------------------------------
class LineDP {
  constructor(maxM, maxN) {
    const S = (maxM + 1) * (maxN + 1);
    this.P = new Uint8Array(S);
    this.Q = new Uint8Array(S);
    this.PS = new Uint8Array(S);
    this.QS = new Uint8Array(S);
    this.prefEmpty = new Int32Array(maxN + 1);
    this.prefFilled = new Int32Array(maxN + 1);
    this.diff = new Int32Array(maxN + 1);
    this.minLen = new Int32Array(maxM + 2);
    this.cnt = new Float64Array(S);
    this.cntQ = new Float64Array(S);
  }

  // Fill every DP table for one line. Returns false when no placement fits.
  compute(clue, cells, n) {
    const m = clue.length;
    const st = n + 1;
    const { P, Q, PS, QS, prefEmpty, prefFilled } = this;
    this.m = m;
    this.n = n;
    this.clue = clue;
    this.cells = cells;
    prefEmpty[0] = 0;
    prefFilled[0] = 0;
    for (let i = 0; i < n; i++) {
      prefEmpty[i + 1] = prefEmpty[i] + (cells[i] === EMPTY ? 1 : 0);
      prefFilled[i + 1] = prefFilled[i] + (cells[i] === FILLED ? 1 : 0);
    }
    // Forward: P[0][i] is 1 iff the first i cells are all gaps.
    P[0] = 1;
    for (let i = 1; i <= n; i++) P[i] = P[i - 1] && cells[i - 1] !== FILLED ? 1 : 0;
    Q[0] = 1;
    for (let i = 1; i <= n; i++) Q[i] = P[i - 1] && cells[i - 1] !== FILLED ? 1 : 0;
    for (let b = 1; b <= m; b++) {
      const cb = clue[b - 1];
      const base = b * st;
      const prev = (b - 1) * st;
      for (let i = 0; i <= n; i++) {
        let q = 0;
        if (i > 0) q = P[base + i - 1] && cells[i - 1] !== FILLED ? 1 : 0;
        Q[base + i] = q;
        let p = q;
        if (!p && i >= cb && prefEmpty[i] - prefEmpty[i - cb] === 0 && Q[prev + i - cb]) p = 1;
        P[base + i] = p;
      }
    }
    // Backward: PS[m][i] is 1 iff cells [i..n) are all gaps.
    PS[m * st + n] = 1;
    for (let i = n - 1; i >= 0; i--) {
      PS[m * st + i] = PS[m * st + i + 1] && cells[i] !== FILLED ? 1 : 0;
    }
    QS[m * st + n] = 1;
    for (let i = n - 1; i >= 0; i--) {
      QS[m * st + i] = PS[m * st + i + 1] && cells[i] !== FILLED ? 1 : 0;
    }
    for (let b = m - 1; b >= 0; b--) {
      const cb = clue[b];
      const base = b * st;
      const next = (b + 1) * st;
      for (let i = n; i >= 0; i--) {
        let qs = 0;
        if (i < n) qs = PS[base + i + 1] && cells[i] !== FILLED ? 1 : 0;
        QS[base + i] = qs;
        let ps = qs;
        if (!ps && i + cb <= n && prefEmpty[i + cb] - prefEmpty[i] === 0 && QS[next + i + cb]) ps = 1;
        PS[base + i] = ps;
      }
    }
    return P[m * st + n] === 1;
  }

  // Solve one line in place: set every cell forced by the clue.
  // Returns -1 on contradiction, else the number of cells set.
  solveLine(clue, cells, n) {
    if (!this.compute(clue, cells, n)) return -1;
    const m = clue.length;
    const st = n + 1;
    const { P, PS, Q, QS, diff, prefEmpty } = this;
    diff.fill(0, 0, n + 1);
    for (let b = 0; b < m; b++) {
      const cb = clue[b];
      const qb = b * st;
      const qn = (b + 1) * st;
      for (let s = 0; s + cb <= n; s++) {
        if (Q[qb + s] && prefEmpty[s + cb] - prefEmpty[s] === 0 && QS[qn + s + cb]) {
          diff[s]++;
          diff[s + cb]--;
        }
      }
    }
    let run = 0;
    let changed = 0;
    for (let i = 0; i < n; i++) {
      run += diff[i];
      const canFill = run > 0;
      if (cells[i] === FILLED) {
        if (!canFill) return -1;
        continue;
      }
      let canEmpty = false;
      if (cells[i] !== FILLED) {
        for (let b = 0; b <= m; b++) {
          if (P[b * st + i] && PS[b * st + i + 1]) {
            canEmpty = true;
            break;
          }
        }
      }
      if (cells[i] === EMPTY) {
        if (!canEmpty) return -1;
      } else {
        if (!canFill && !canEmpty) return -1;
        if (!canFill) {
          cells[i] = EMPTY;
          changed++;
        } else if (!canEmpty) {
          cells[i] = FILLED;
          changed++;
        }
      }
    }
    return changed;
  }

  // Count the placements of one line that agree with its known cells,
  // saturating at cap (a saturated count just means "many"). Used only to
  // choose which line to branch or probe on: few placements, strong branch.
  countPlacements(clue, cells, n, cap) {
    const m = clue.length;
    const st = n + 1;
    const { cnt, cntQ, prefEmpty } = this;
    prefEmpty[0] = 0;
    for (let i = 0; i < n; i++) prefEmpty[i + 1] = prefEmpty[i] + (cells[i] === EMPTY ? 1 : 0);
    cnt[0] = 1;
    for (let i = 1; i <= n; i++) cnt[i] = cnt[i - 1] && cells[i - 1] !== FILLED ? 1 : 0;
    cntQ[0] = 1;
    for (let i = 1; i <= n; i++) cntQ[i] = cells[i - 1] !== FILLED ? cnt[i - 1] : 0;
    for (let b = 1; b <= m; b++) {
      const cb = clue[b - 1];
      const base = b * st;
      const prev = (b - 1) * st;
      for (let i = 0; i <= n; i++) {
        let wq = 0;
        if (i > 0) wq = cells[i - 1] !== FILLED ? cnt[base + i - 1] : 0;
        cntQ[base + i] = wq;
        let w = wq;
        if (i >= cb && prefEmpty[i] - prefEmpty[i - cb] === 0) w += cntQ[prev + i - cb];
        cnt[base + i] = w > cap ? cap : w;
      }
    }
    return cnt[m * st + n];
  }

  // Enumerate every placement of the line that agrees with its known cells.
  // A placement is an Int8Array of length n (FILLED on blocks, EMPTY else).
  // Returns null when there are more than cap placements (too many to use).
  enumPlacements(clue, cells, n, cap) {
    if (!this.compute(clue, cells, n)) return null;
    const m = clue.length;
    const st = n + 1;
    const { Q, QS, prefEmpty, prefFilled, minLen } = this;
    // minLen[b]: cells needed from block b on, separators included.
    let need = 0;
    for (let b = m - 1; b >= 0; b--) {
      need += clue[b] + (b < m - 1 ? 1 : 0);
      minLen[b] = need;
    }
    minLen[m] = 0;
    const out = [];
    const line = new Int8Array(n);
    const limit = cap + 1;
    const rec = (b, startMin) => {
      if (out.length >= limit) return true;
      if (b === m) {
        for (let i = startMin; i < n; i++) if (cells[i] === FILLED) return false;
        // Defensive check: the placement must agree with every known cell.
        for (let i = 0; i < n; i++) {
          if (cells[i] === FILLED && line[i] !== FILLED) return false;
          if (cells[i] === EMPTY && line[i] !== EMPTY) return false;
        }
        out.push(line.slice());
        return out.length >= limit;
      }
      const cb = clue[b];
      const maxS = n - minLen[b];
      for (let s = startMin; s <= maxS; s++) {
        if (prefEmpty[s + cb] - prefEmpty[s] !== 0) continue;
        if (!Q[b * st + s]) continue;
        if (!QS[(b + 1) * st + s + cb]) continue;
        // The gap between the previous block and this one holds no filled cell.
        if (prefFilled[s] - prefFilled[startMin - 1 < 0 ? 0 : startMin - 1] !== 0) continue;
        for (let i = s; i < s + cb; i++) line[i] = FILLED;
        const stop = rec(b + 1, s + cb + 1);
        for (let i = s; i < s + cb; i++) line[i] = EMPTY;
        if (stop) return true;
      }
      return false;
    };
    rec(0, 0);
    if (out.length > cap) return null;
    return out;
  }
}

// ---------------------------------------------------------------------------
// One puzzle: grid, propagation worklist, probing, DFS.
// A state is { g: Int8Array(W*H), u: number of unknown cells }.
// ---------------------------------------------------------------------------
class Solver {
  constructor(W, H, rowClues, colClues, shared) {
    this.W = W;
    this.H = H;
    this.rowClues = rowClues;
    this.colClues = colClues;
    this.shared = shared;
    let maxM = 0;
    for (const c of rowClues) maxM = Math.max(maxM, c.length);
    for (const c of colClues) maxM = Math.max(maxM, c.length);
    this.dp = new LineDP(maxM, Math.max(W, H));
    this.line = new Int8Array(Math.max(W, H));
    this.nodeBudget = 300 + W * H;
    this.nodes = 0;
    this.exhausted = false;
    this.best = null;
    this.bestUnknown = Infinity;
  }

  // Propagate line solving from the seeded dirty lines until a fixed point.
  // Returns 'ok' or 'bad' (contradiction). Mutates st in place.
  propagate(st, seedR, seedC) {
    const { W, H } = this;
    const q = [];
    const inQ = new Uint8Array(H + W);
    const push = (code) => {
      if (!inQ[code]) {
        inQ[code] = 1;
        q.push(code);
      }
    };
    for (const r of seedR) push(r);
    for (const c of seedC) push(H + c);
    let head = 0;
    while (head < q.length) {
      const code = q[head++];
      inQ[code] = 0;
      if (code < H) {
        const r = code;
        const base = r * W;
        for (let i = 0; i < W; i++) this.line[i] = st.g[base + i];
        const res = this.dp.solveLine(this.rowClues[r], this.line, W);
        if (res < 0) return 'bad';
        if (res > 0) {
          for (let i = 0; i < W; i++) {
            if (this.line[i] !== st.g[base + i]) {
              st.g[base + i] = this.line[i];
              st.u--;
              push(H + i);
            }
          }
        }
      } else {
        const c = code - H;
        for (let j = 0; j < H; j++) this.line[j] = st.g[j * W + c];
        const res = this.dp.solveLine(this.colClues[c], this.line, H);
        if (res < 0) return 'bad';
        if (res > 0) {
          for (let j = 0; j < H; j++) {
            if (this.line[j] !== st.g[j * W + c]) {
              st.g[j * W + c] = this.line[j];
              st.u--;
              push(j);
            }
          }
        }
      }
    }
    return 'ok';
  }

  // The line with the fewest unknown cells (rows first, then columns,
  // lowest index first on ties). Returns null when nothing is unknown.
  pickLine(st) {
    const { W, H } = this;
    let best = null;
    for (let r = 0; r < H; r++) {
      let u = 0;
      const base = r * W;
      for (let i = 0; i < W; i++) if (st.g[base + i] === UNKNOWN) u++;
      if (u > 0 && (!best || u < best.u)) best = { isRow: true, idx: r, u };
    }
    for (let c = 0; c < W; c++) {
      let u = 0;
      for (let j = 0; j < H; j++) if (st.g[j * W + c] === UNKNOWN) u++;
      if (u > 0 && (!best || u < best.u)) best = { isRow: false, idx: c, u };
    }
    return best;
  }

  // All lines with unknowns, ordered by unknown count (rows first on ties).
  candidateLines(st) {
    const { W, H } = this;
    const out = [];
    for (let r = 0; r < H; r++) {
      let u = 0;
      const base = r * W;
      for (let i = 0; i < W; i++) if (st.g[base + i] === UNKNOWN) u++;
      if (u > 0) out.push({ isRow: true, idx: r, u });
    }
    for (let c = 0; c < W; c++) {
      let u = 0;
      for (let j = 0; j < H; j++) if (st.g[j * W + c] === UNKNOWN) u++;
      if (u > 0) out.push({ isRow: false, idx: c, u });
    }
    out.sort((a, b) => a.u - b.u || (a.isRow === b.isRow ? 0 : a.isRow ? -1 : 1) || a.idx - b.idx);
    return out;
  }

  extractLine(st, pick) {
    const { W, H } = this;
    const line = this.line;
    if (pick.isRow) {
      for (let i = 0; i < W; i++) line[i] = st.g[pick.idx * W + i];
      return { clue: this.rowClues[pick.idx], n: W };
    }
    for (let j = 0; j < H; j++) line[j] = st.g[j * W + pick.idx];
    return { clue: this.colClues[pick.idx], n: H };
  }

  // Write a placement into a state. Returns the perpendicular indices that
  // changed, or null when the placement conflicts with a known cell.
  applyPlacement(st, pick, pl) {
    const { W, H } = this;
    const perp = [];
    if (pick.isRow) {
      const base = pick.idx * W;
      for (let i = 0; i < W; i++) {
        const cur = st.g[base + i];
        if (cur === UNKNOWN) {
          st.g[base + i] = pl[i];
          st.u--;
          perp.push(i);
        } else if (cur !== pl[i]) {
          return null;
        }
      }
    } else {
      const c = pick.idx;
      for (let j = 0; j < H; j++) {
        const cur = st.g[j * W + c];
        if (cur === UNKNOWN) {
          st.g[j * W + c] = pl[j];
          st.u--;
          perp.push(j);
        } else if (cur !== pl[j]) {
          return null;
        }
      }
    }
    return perp;
  }

  // The most constrained line: among the lines with the fewest unknown
  // cells, the one with the fewest placements (>= 2). Returns null when
  // nothing is unknown.
  pickBranch(st) {
    const cands = this.candidateLines(st).slice(0, 10);
    let best = null;
    for (const pick of cands) {
      const { clue, n } = this.extractLine(st, pick);
      const count = this.dp.countPlacements(clue, this.line, n, 4096);
      if (count >= 2 && (!best || count < best.count)) {
        best = { isRow: pick.isRow, idx: pick.idx, u: pick.u, count };
        if (count === 2) break;
      }
    }
    if (best) return best;
    const c = cands[0];
    if (!c) return null;
    return { isRow: c.isRow, idx: c.idx, u: c.u, count: Infinity };
  }

  // One probing round: try every placement of a most-constrained line,
  // propagate each, keep what survives. Returns 'solved' | 'progress' |
  // 'stuck' | 'bad'.
  probe(st) {
    const cands = this.candidateLines(st).slice(0, 6);
    const scored = [];
    for (const pick of cands) {
      const { clue, n } = this.extractLine(st, pick);
      const count = this.dp.countPlacements(clue, this.line, n, PROBE_CAP + 1);
      if (count >= 1 && count <= PROBE_CAP) scored.push({ pick, count });
    }
    scored.sort((a, b) => a.count - b.count);
    for (const { pick } of scored.slice(0, 2)) {
      const { clue, n } = this.extractLine(st, pick);
      const placements = this.dp.enumPlacements(clue, this.line, n, PROBE_CAP);
      if (!placements || placements.length === 0) continue;
      if (placements.length === 1) {
        const perp = this.applyPlacement(st, pick, placements[0]);
        if (perp === null) return 'bad';
        const seeds = pick.isRow ? { r: [pick.idx], c: perp } : { r: perp, c: [pick.idx] };
        if (this.propagate(st, seeds.r, seeds.c) === 'bad') return 'bad';
        return st.u === 0 ? 'solved' : 'progress';
      }
      const survivors = [];
      for (const pl of placements) {
        const child = { g: st.g.slice(), u: st.u };
        const perp = this.applyPlacement(child, pick, pl);
        if (perp === null) continue;
        const seeds = pick.isRow ? { r: [pick.idx], c: perp } : { r: perp, c: [pick.idx] };
        if (this.propagate(child, seeds.r, seeds.c) === 'bad') continue;
        if (child.u === 0) {
          st.g.set(child.g);
          st.u = 0;
          return 'solved';
        }
        survivors.push(child.g);
      }
      if (survivors.length === 0) return 'bad';
      if (survivors.length === 1) {
        st.g.set(survivors[0]);
        let u = 0;
        for (let i = 0; i < st.g.length; i++) if (st.g[i] === UNKNOWN) u++;
        st.u = u;
        return 'progress';
      }
      // Cells equal across every surviving placement are forced — but only
      // when the agreed value is a decided cell; agreement that a cell is
      // still unknown carries no information and must not touch the count.
      let applied = 0;
      const changedR = [];
      const changedC = [];
      for (let i = 0; i < st.g.length; i++) {
        if (st.g[i] !== UNKNOWN) continue;
        const v = survivors[0][i];
        if (v === UNKNOWN) continue;
        let same = true;
        for (let k = 1; k < survivors.length; k++) {
          if (survivors[k][i] !== v) {
            same = false;
            break;
          }
        }
        if (same) {
          st.g[i] = v;
          st.u--;
          applied++;
          changedR.push(Math.floor(i / this.W));
          changedC.push(i % this.W);
        }
      }
      if (applied > 0) {
        if (this.propagate(st, changedR, changedC) === 'bad') return 'bad';
        return st.u === 0 ? 'solved' : 'progress';
      }
      // This line taught nothing; try the next candidate.
    }
    return 'stuck';
  }

  // Cell probing, mirroring the reference probe: try every unknown cell
  // both ways with full propagation. A side that contradicts rules its
  // value out (the other trial's whole grid is kept); when both sides are
  // consistent, the cells they agree on are forced. Bounded by a trial
  // budget sized by grid area, and stops early when a pass barely moves.
  // Returns 'solved' | 'progress' | 'stuck' | 'bad'.
  cellProbe(st, trialBudget) {
    let trials = 0;
    let passes = 0;
    let moved = true;
    while (moved && passes < CELL_PROBE_PASSES) {
      moved = false;
      passes++;
      const startUnknown = st.u;
      for (let cell = 0; cell < st.g.length; cell++) {
        if (st.g[cell] !== UNKNOWN) continue;
        if (trials >= trialBudget) return 'stuck';
        const r = (cell / this.W) | 0;
        const c = cell % this.W;
        const a = { g: st.g.slice(), u: st.u };
        a.g[cell] = FILLED;
        a.u--;
        const ra = this.propagate(a, [r], [c]);
        trials++;
        if (ra === 'ok' && a.u === 0) {
          st.g.set(a.g);
          st.u = 0;
          return 'solved';
        }
        const b = { g: st.g.slice(), u: st.u };
        b.g[cell] = EMPTY;
        b.u--;
        const rb = this.propagate(b, [r], [c]);
        trials++;
        if (rb === 'ok' && b.u === 0) {
          st.g.set(b.g);
          st.u = 0;
          return 'solved';
        }
        if (ra === 'bad' && rb === 'bad') return 'bad';
        if (ra === 'bad') {
          st.g.set(b.g);
          st.u = b.u;
          moved = true;
        } else if (rb === 'bad') {
          st.g.set(a.g);
          st.u = a.u;
          moved = true;
        } else {
          let changed = false;
          const changedR = [];
          const changedC = [];
          for (let i = 0; i < st.g.length; i++) {
            if (st.g[i] !== UNKNOWN) continue;
            if (a.g[i] !== UNKNOWN && a.g[i] === b.g[i]) {
              st.g[i] = a.g[i];
              st.u--;
              changed = true;
              changedR.push((i / this.W) | 0);
              changedC.push(i % this.W);
            }
          }
          if (changed) {
            if (this.propagate(st, changedR, changedC) === 'bad') return 'bad';
            moved = true;
            if (st.u === 0) return 'solved';
          }
        }
      }
      // A pass that barely moves is not worth another one.
      if (moved && startUnknown - st.u < Math.max(1, (startUnknown / 50) | 0)) break;
    }
    return moved ? 'progress' : 'stuck';
  }

  // Depth-first search with full propagation at every node.
  dfs(st, seedR, seedC) {
    this.nodes++;
    this.shared.total++;
    if (this.nodes > this.nodeBudget || this.shared.total > GLOBAL_NODE_LIMIT) {
      this.exhausted = true;
      return null;
    }
    if (this.propagate(st, seedR, seedC) === 'bad') return null;
    if (st.u === 0) return st;
    if (st.u < this.bestUnknown) {
      this.bestUnknown = st.u;
      this.best = st.g.slice();
    }
    const pick = this.pickBranch(st);
    if (!pick) return null;
    const { clue, n } = this.extractLine(st, pick);
    const placements =
      pick.count <= BRANCH_CAP ? this.dp.enumPlacements(clue, this.line, n, BRANCH_CAP) : null;
    if (placements && placements.length >= 1) {
      for (const pl of placements) {
        const child = { g: st.g.slice(), u: st.u };
        const perp = this.applyPlacement(child, pick, pl);
        if (perp === null) continue;
        const seeds = pick.isRow ? { r: [pick.idx], c: perp } : { r: perp, c: [pick.idx] };
        const res = this.dfs(child, seeds.r, seeds.c);
        if (res) return res;
        if (this.exhausted) return null;
      }
      return null;
    }
    // Too many placements to branch on the whole line: branch on one cell.
    let cr = -1;
    let cc = -1;
    if (pick.isRow) {
      const base = pick.idx * this.W;
      for (let i = 0; i < this.W; i++) {
        if (st.g[base + i] === UNKNOWN) {
          cr = pick.idx;
          cc = i;
          break;
        }
      }
    } else {
      for (let j = 0; j < this.H; j++) {
        if (st.g[j * this.W + pick.idx] === UNKNOWN) {
          cr = j;
          cc = pick.idx;
          break;
        }
      }
    }
    if (cr < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const child = { g: st.g.slice(), u: st.u };
      child.g[cr * this.W + cc] = v;
      child.u--;
      const res = this.dfs(child, [cr], [cc]);
      if (res) return res;
      if (this.exhausted) return null;
    }
    return null;
  }

  // Best-effort completion of a partial grid: fill each unknown cell by the
  // average filled-fraction of its row and column placements.
  finishGuess(g) {
    const { W, H } = this;
    const out = g.slice();
    const rowFrac = new Float64Array(W * H).fill(0.5);
    const colFrac = new Float64Array(W * H).fill(0.5);
    const line = new Int8Array(Math.max(W, H));
    for (let r = 0; r < H; r++) {
      for (let i = 0; i < W; i++) line[i] = g[r * W + i];
      const pls = this.dp.enumPlacements(this.rowClues[r], line, W, GUESS_CAP);
      if (!pls || pls.length === 0) continue;
      for (let i = 0; i < W; i++) {
        let f = 0;
        for (const pl of pls) if (pl[i] === FILLED) f++;
        rowFrac[r * W + i] = f / pls.length;
      }
    }
    for (let c = 0; c < W; c++) {
      for (let j = 0; j < H; j++) line[j] = g[j * W + c];
      const pls = this.dp.enumPlacements(this.colClues[c], line, H, GUESS_CAP);
      if (!pls || pls.length === 0) continue;
      for (let j = 0; j < H; j++) {
        let f = 0;
        for (const pl of pls) if (pl[j] === FILLED) f++;
        colFrac[j * W + c] = f / pls.length;
      }
    }
    for (let i = 0; i < out.length; i++) {
      if (out[i] === UNKNOWN) out[i] = (rowFrac[i] + colFrac[i]) / 2 > 0.5 ? FILLED : EMPTY;
    }
    return out;
  }

  solve() {
    const { W, H } = this;
    const st = { g: new Int8Array(W * H).fill(UNKNOWN), u: W * H };
    const allR = [];
    const allC = [];
    for (let r = 0; r < H; r++) allR.push(r);
    for (let c = 0; c < W; c++) allC.push(c);
    if (this.propagate(st, allR, allC) === 'bad') {
      return new Int8Array(W * H).fill(EMPTY);
    }
    this.best = st.g.slice();
    this.bestUnknown = st.u;
    if (st.u === 0) {
      return st.g;
    }
    for (let round = 0; round < PROBE_ROUNDS; round++) {
      const p = this.probe(st);
      if (p === 'solved') {
        return st.g;
      }
      if (p !== 'progress') break;
      if (st.u === 0) {
        return st.g;
      }
      if (st.u < this.bestUnknown) {
        this.bestUnknown = st.u;
        this.best = st.g.slice();
      }
    }
    this.nodes = 0;
    this.exhausted = false;
    // Cell probing: expensive but it cracks puzzles where line probing
    // stalls (it resolved i005's practice instance almost completely).
    const cellResult = this.cellProbe(st, CELL_PROBE_TRIALS_PER_AREA * W * H);
    if (cellResult === 'solved') {
      return st.g;
    }
    if (cellResult === 'bad') {
      return this.finishGuess(this.best);
    }
    if (st.u < this.bestUnknown) {
      this.bestUnknown = st.u;
      this.best = st.g.slice();
    }
    const res = this.dfs(st, [], []);
    if (res) {
      return res.g;
    }
    return this.finishGuess(this.best);
  }
}

// ---------------------------------------------------------------------------
// Entry point: read every instance under the input dir, solve it, write its
// solution.txt. Instances are processed in sorted id order.
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const parseClue = (s) => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rowClues = [];
  for (let r = 0; r < H; r++) rowClues.push(parseClue(lines[1 + r]));
  const colClues = [];
  for (let c = 0; c < W; c++) colClues.push(parseClue(lines[1 + H + c]));
  return { W, H, rowClues, colClues };
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const shared = { total: 0 };
  for (const id of readdirSync(I).sort()) {
    const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
    const { W, H, rowClues, colClues } = parsePuzzle(text);
    const solver = new Solver(W, H, rowClues, colClues, shared);
    const grid = solver.solve();
    const rows = [];
    for (let r = 0; r < H; r++) {
      let s = '';
      for (let i = 0; i < W; i++) s += grid[r * W + i] === FILLED ? '#' : '.';
      rows.push(s);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

main();
