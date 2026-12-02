// Nonogram solver: exact line DP + propagation to fixed point + failed-literal
// probing (with agreement) + MRV DFS. Deterministic: every budget is counted in
// line-solves, never in wall time; no clock, no randomness, fixed iteration order.
// U=unknown, F=filled, E=empty. Grid is row-major Int8Array.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2;
let WORK = 0; // global line-solve count across the whole run
let CAP = 0;  // absolute WORK value at which the current instance must stop

// Total work budget for the whole set (line-solves). Calibrated from practice
// runs: see README. Per-instance share is proportional to area, small first.
const TOTAL_WORK = 1400000;

// ---- exact line marginals (counting DP) ------------------------------------
// out[i] = P(cell i filled) over all placements consistent with vals.
// Returns the placement count (0 = impossible, or work cap hit).
// Counts fit in doubles: at most C(70,35) ~ 1e20 placements per line.
function lineMarginals(vals, n, clues, out, sc) {
  WORK += 3; // three DP passes ~= three line solves, charged honestly
  if (WORK > CAP) return 0;
  const m = clues.length;
  if (m === 0) {
    for (let i = 0; i < n; i++) {
      if (vals[i] === F) return 0;
      out[i] = 0;
    }
    return 1;
  }
  const { ext, bad, fwd, bwd } = sc;
  for (let i = 0; i < n; i++) ext[i] = vals[i];
  ext[n] = E;
  bad[0] = 0;
  for (let i = 0; i <= n; i++) bad[i + 1] = bad[i] + (ext[i] === E ? 1 : 0);
  const Wm = m + 1;
  const PN = (n + 2) * Wm;
  fwd.fill(0, 0, PN);
  bwd.fill(0, 0, PN);
  fwd[0] = 1;
  for (let p = 0; p <= n; p++) {
    const base = p * Wm;
    for (let k = 0; k <= m; k++) {
      const v = fwd[base + k];
      if (v) {
        if (ext[p] !== F) fwd[base + Wm + k] += v;
        if (k < m) {
          const b = clues[k];
          if (p + b <= n && bad[p + b] - bad[p] === 0 && ext[p + b] !== F)
            fwd[(p + b + 1) * Wm + k + 1] += v;
        }
      }
    }
  }
  const total = fwd[(n + 1) * Wm + m];
  if (total === 0) return 0;
  bwd[(n + 1) * Wm + m] = 1;
  for (let p = n; p >= 0; p--) {
    const base = p * Wm;
    for (let k = m; k >= 0; k--) {
      let v = 0;
      if (ext[p] !== F) v += bwd[base + Wm + k];
      if (k < m) {
        const b = clues[k];
        if (p + b <= n && bad[p + b] - bad[p] === 0 && ext[p + b] !== F)
          v += bwd[(p + b + 1) * Wm + k + 1];
      }
      bwd[base + k] = v;
    }
  }
  for (let i = 0; i < n; i++) out[i] = 0;
  for (let k = 0; k < m; k++) {
    const b = clues[k];
    for (let s = 0; s + b <= n; s++) {
      // the block's cells must not be known-empty, and the separator after
      // the block must really be empty (bwd assumes it)
      if (ext[s + b] === F || bad[s + b] - bad[s] !== 0) continue;
      const w = fwd[s * Wm + k] * bwd[(s + b + 1) * Wm + k + 1];
      if (w) for (let i = s; i < s + b; i++) out[i] += w;
    }
  }
  for (let i = 0; i < n; i++) out[i] /= total;
  return total;
}

// ---- weighted line marginals (belief propagation) --------------------------
// Like lineMarginals, but every unknown cell carries a prior weight from the
// perpendicular direction: priorF[i] = P(filled) suggested by the crossing
// line's message. Placement weights are products of cell weights, so the DP
// is the counting DP with weighted transitions. out[i] = weighted P(filled).
// Returns the total placement weight: 0 = no positive-weight placement
// (contradiction), -2 = work cap hit. Charged 3 work units like a marginal.
function wLineMarg(vals, n, clues, priorF, out, sc) {
  WORK += 3;
  if (WORK > CAP) return -2;
  const m = clues.length;
  const { wF, wE, fwd, bwd, bw, diff } = sc;
  for (let i = 0; i < n; i++) {
    if (vals[i] === F) { wF[i] = 1; wE[i] = 0; }
    else if (vals[i] === E) { wF[i] = 0; wE[i] = 1; }
    else { wF[i] = priorF[i]; wE[i] = 1 - priorF[i]; }
  }
  if (m === 0) {
    let t = 1;
    for (let i = 0; i < n; i++) { t *= wE[i]; out[i] = 0; }
    return t;
  }
  const Wm = m + 1;
  const PN = (n + 1) * Wm;
  // Block weights bw[p*Wm+k]: product of wF over block k placed at p, times
  // the separator's wE. Sliding window per block (zero-count aware).
  for (let k = 0; k < m; k++) {
    const b = clues[k];
    let prod = 1, zeros = 0;
    for (let i = 0; i < b; i++) { if (wF[i] === 0) zeros++; else prod *= wF[i]; }
    for (let p = 0; p + b <= n; p++) {
      if (p > 0) {
        const outW = wF[p - 1], inW = wF[p + b - 1];
        if (outW === 0) zeros--; else prod /= outW;
        if (inW === 0) zeros++; else prod *= inW;
      }
      const w = zeros > 0 ? 0 : prod;
      bw[p * Wm + k] = (p + b === n) ? w : w * wE[p + b];
    }
  }
  fwd.fill(0, 0, PN);
  bwd.fill(0, 0, PN);
  fwd[0] = 1;
  for (let p = 0; p < n; p++) {
    for (let k = 0; k <= m; k++) {
      const v = fwd[p * Wm + k];
      if (!v) continue;
      fwd[(p + 1) * Wm + k] += v * wE[p];
      if (k < m && p + clues[k] <= n) {
        const b = clues[k];
        fwd[(p + b === n ? n : p + b + 1) * Wm + k + 1] += v * bw[p * Wm + k];
      }
    }
  }
  const total = fwd[n * Wm + m];
  if (total === 0) return 0;
  bwd[n * Wm + m] = 1;
  for (let p = n - 1; p >= 0; p--) {
    for (let k = m; k >= 0; k--) {
      let v = 0;
      const s1 = bwd[(p + 1) * Wm + k];
      if (s1) v += wE[p] * s1;
      if (k < m && p + clues[k] <= n) {
        const b = clues[k];
        const s2 = bwd[(p + b === n ? n : p + b + 1) * Wm + k + 1];
        if (s2) v += bw[p * Wm + k] * s2;
      }
      bwd[p * Wm + k] = v;
    }
  }
  // Marginal accumulation via a difference array (O(1) per placement).
  diff.fill(0, 0, n + 1);
  for (let k = 0; k < m; k++) {
    const b = clues[k];
    for (let s = 0; s + b <= n; s++) {
      const w = fwd[s * Wm + k] * bw[s * Wm + k] *
        bwd[(s + b === n ? n : s + b + 1) * Wm + k + 1];
      if (w) { diff[s] += w; diff[s + b] -= w; }
    }
  }
  let acc = 0;
  for (let i = 0; i < n; i++) { acc += diff[i]; out[i] = acc / total; }
  return total;
}

// Factor-to-variable message from a weighted marginal: the marginal M mixes
// the cell's own incoming prior P with the factor's evidence; dividing the
// prior back out (in odds) gives the factor's own message. Without this the
// perpendicular message echoes back and beliefs collapse to false certainty.
function msgFromMarg(M, P) {
  const mc = Math.min(Math.max(M, 1e-12), 1 - 1e-12);
  const pc = Math.min(Math.max(P, 1e-12), 1 - 1e-12);
  const o = (mc / pc) / ((1 - mc) / (1 - pc));
  return o / (1 + o);
}

// ---- exact line solver ----------------------------------------------------
// vals: Int8Array length n (0/1/2). clues: block lengths (empty = all empty).
// Writes the merged result into out (length n). Returns changed count,
// -1 on contradiction, -2 when the work cap is hit.
function solveLine(vals, n, clues, out, sc) {
  if (++WORK > CAP) return -2;
  const m = clues.length;
  if (m === 0) {
    let ch = 0;
    for (let i = 0; i < n; i++) {
      out[i] = E;
      if (vals[i] === F) return -1;
      if (vals[i] === U) ch++;
    }
    return ch;
  }
  // Fully determined line: skip the DP, but still verify it against the clues
  // (a directly-set cell may have completed it inconsistently).
  let hasU = false;
  for (let i = 0; i < n; i++) if (vals[i] === U) { hasU = true; break; }
  if (!hasU) {
    let k = 0, run = 0;
    for (let i = 0; i <= n; i++) {
      const filled = i < n && vals[i] === F;
      if (filled) run++;
      else if (run > 0) {
        if (k >= m || clues[k] !== run) return -1;
        k++; run = 0;
      }
    }
    if (k !== m) return -1;
    for (let i = 0; i < n; i++) out[i] = vals[i];
    return 0;
  }
  const { ext, bad, pref, suff, fillP, empP } = sc;
  for (let i = 0; i < n; i++) ext[i] = vals[i];
  ext[n] = E; // sentinel: every block is followed by a forced-empty cell
  bad[0] = 0;
  for (let i = 0; i <= n; i++) bad[i + 1] = bad[i] + (ext[i] === E ? 1 : 0);
  const Wm = m + 1;
  const PN = (n + 2) * Wm;
  pref.fill(0, 0, PN);
  suff.fill(0, 0, PN);
  pref[0] = 1;
  for (let p = 0; p <= n; p++) {
    const base = p * Wm;
    for (let k = 0; k <= m; k++) {
      if (!pref[base + k]) continue;
      if (ext[p] !== F) pref[base + Wm + k] = 1; // leave cell p empty
      if (k < m) {
        const b = clues[k];
        if (p + b <= n && bad[p + b] - bad[p] === 0 && ext[p + b] !== F)
          pref[(p + b + 1) * Wm + k + 1] = 1; // block k at p + separator
      }
    }
  }
  if (!pref[(n + 1) * Wm + m]) return -1;
  suff[(n + 1) * Wm + m] = 1;
  for (let p = n; p >= 0; p--) {
    const base = p * Wm;
    for (let k = m; k >= 0; k--) {
      let v = 0;
      if (ext[p] !== F && suff[base + Wm + k]) v = 1;
      if (!v && k < m) {
        const b = clues[k];
        if (p + b <= n && bad[p + b] - bad[p] === 0 && ext[p + b] !== F &&
            suff[(p + b + 1) * Wm + k + 1]) v = 1;
      }
      suff[base + k] = v;
    }
  }
  fillP.fill(0, 0, n);
  empP.fill(0, 0, n);
  for (let k = 0; k < m; k++) {
    const b = clues[k];
    for (let s = 0; s + b <= n; s++) {
      // the separator after the block must really be empty (suff assumes it)
      if (ext[s + b] === F) continue;
      if (pref[s * Wm + k] && bad[s + b] - bad[s] === 0 &&
          suff[(s + b + 1) * Wm + k + 1]) {
        for (let i = s; i < s + b; i++) fillP[i] = 1;
      }
    }
  }
  for (let i = 0; i < n; i++) {
    if (ext[i] === F) { empP[i] = 0; continue; }
    for (let k = 0; k <= m; k++) {
      if (!suff[(i + 1) * Wm + k]) continue;
      // prefix: either cell i-1 is empty (pref) or block k-1 ends at i-1
      if (pref[i * Wm + k]) { empP[i] = 1; break; }
      if (k > 0) {
        const b = clues[k - 1];
        if (i - b >= 0 && pref[(i - b) * Wm + k - 1] && bad[i] - bad[i - b] === 0) {
          empP[i] = 1; break;
        }
      }
    }
  }
  let ch = 0;
  for (let i = 0; i < n; i++) {
    const fp = fillP[i], ep = empP[i];
    if (!fp && !ep) return -1;
    if (fp && !ep) out[i] = F;
    else if (ep && !fp) out[i] = E;
    else out[i] = vals[i];
    if (out[i] !== vals[i]) ch++;
  }
  return ch;
}

// ---- propagation ----------------------------------------------------------
class Solver {
  constructor(W, H, rowClues, colClues) {
    this.W = W; this.H = H;
    this.rowClues = rowClues; this.colClues = colClues;
    const maxN = Math.max(W, H);
    let maxM = 0;
    for (const c of rowClues) maxM = Math.max(maxM, c.length);
    for (const c of colClues) maxM = Math.max(maxM, c.length);
    this.sc = {
      ext: new Int8Array(maxN + 1),
      bad: new Int32Array(maxN + 2),
      pref: new Uint8Array((maxN + 2) * (maxM + 1)),
      fwd: new Float64Array((maxN + 2) * (maxM + 1)),
      bwd: new Float64Array((maxN + 2) * (maxM + 1)),
      suff: new Uint8Array((maxN + 2) * (maxM + 1)),
      fillP: new Uint8Array(maxN),
      empP: new Uint8Array(maxN),
    };
    this.outR = new Int8Array(W);
    this.outC = new Int8Array(H);
    this.colBuf = new Int8Array(H);
    this.margLine = new Float64Array(Math.max(W, H));
    this.rp = new Float64Array(W * H);
    this.cp = new Float64Array(W * H);
    this.margP = new Float64Array(W * H);
    this.rFlag = new Uint8Array(H);
    this.cFlag = new Uint8Array(W);
    this.rStack = [];
    this.cStack = [];
    // Lines whose cells changed since the last marginal refresh (for
    // incremental marginals: a line's marginals depend only on its own cells).
    // Start dirty everywhere so the first refresh is a full sweep.
    this.chR = allRows(H);
    this.chC = allCols(W);
    this.chRFlag = new Uint8Array(H).fill(1);
    this.chCFlag = new Uint8Array(W).fill(1);
  }

  // Propagate dirty rows/cols to a fixed point. r0/c0: initial dirty lines.
  // Returns 0 ok, -1 contradiction, -2 work cap hit.
  propagate(g, r0, c0) {
    const { W, H, rowClues, colClues, sc, outR, outC, colBuf, rFlag, cFlag, rStack, cStack, chR, chC, chRFlag, chCFlag } = this;
    rStack.length = 0; cStack.length = 0;
    rFlag.fill(0); cFlag.fill(0); // a prior aborted propagate may leave flags set
    for (const r of r0) if (!rFlag[r]) { rFlag[r] = 1; rStack.push(r); }
    for (const c of c0) if (!cFlag[c]) { cFlag[c] = 1; cStack.push(c); }
    // Lines passed dirty may have had cells set directly before this call
    // (batch/guess/flip writes); their marginals must be refreshed even if
    // the line solver itself deduces nothing new on them.
    for (const r of r0) if (!chRFlag[r]) { chRFlag[r] = 1; chR.push(r); }
    for (const c of c0) if (!chCFlag[c]) { chCFlag[c] = 1; chC.push(c); }
    while (rStack.length || cStack.length) {
      while (rStack.length) {
        const r = rStack.pop(); rFlag[r] = 0;
        const off = r * W;
        const vals = g.subarray(off, off + W);
        const ch = solveLine(vals, W, rowClues[r], outR, sc);
        if (ch < 0) return ch;
        if (ch > 0) {
          if (!chRFlag[r]) { chRFlag[r] = 1; chR.push(r); }
          for (let x = 0; x < W; x++) {
            if (outR[x] !== vals[x]) {
              vals[x] = outR[x];
              if (!cFlag[x]) { cFlag[x] = 1; cStack.push(x); }
              if (!chCFlag[x]) { chCFlag[x] = 1; chC.push(x); }
            }
          }
        }
      }
      while (cStack.length) {
        const c = cStack.pop(); cFlag[c] = 0;
        for (let y = 0; y < H; y++) colBuf[y] = g[y * W + c];
        const ch = solveLine(colBuf, H, colClues[c], outC, sc);
        if (ch < 0) return ch;
        if (ch > 0) {
          if (!chCFlag[c]) { chCFlag[c] = 1; chC.push(c); }
          for (let y = 0; y < H; y++) {
            if (outC[y] !== colBuf[y]) {
              g[y * W + c] = outC[y];
              if (!rFlag[y]) { rFlag[y] = 1; rStack.push(y); }
              if (!chRFlag[y]) { chRFlag[y] = 1; chR.push(y); }
            }
          }
        }
      }
    }
    return 0;
  }

  unknowns(g) {
    let n = 0;
    for (let i = 0; i < g.length; i++) if (g[i] === U) n++;
    return n;
  }

  solved(g) { return this.unknowns(g) === 0; }


  // Recompute line marginals only for lines whose cells changed since the
  // last refresh. Returns 0 ok, -1 a line is impossible, -2 work cap hit.
  refreshMarginals(g) {
    const { W, H, rowClues, colClues, sc, margLine, rp, cp, colBuf, chR, chC, chRFlag, chCFlag } = this;
    for (const r of chR) {
      chRFlag[r] = 0;
      const vals = g.subarray(r * W, (r + 1) * W);
      let hasU = false;
      for (let x = 0; x < W; x++) if (vals[x] === U) { hasU = true; break; }
      if (!hasU) continue;
      const tot = lineMarginals(vals, W, rowClues[r], margLine, sc);
      if (!tot) return WORK > CAP ? -2 : -1;
      for (let x = 0; x < W; x++) rp[r * W + x] = margLine[x];
    }
    chR.length = 0;
    for (const c of chC) {
      chCFlag[c] = 0;
      let hasU = false;
      for (let y = 0; y < H; y++) if (g[y * W + c] === U) { hasU = true; break; }
      if (!hasU) continue;
      for (let y = 0; y < H; y++) colBuf[y] = g[y * W + c];
      const tot = lineMarginals(colBuf, H, colClues[c], margLine, sc);
      if (!tot) return WORK > CAP ? -2 : -1;
      for (let y = 0; y < H; y++) cp[y * W + c] = margLine[y];
    }
    chC.length = 0;
    return 0;
  }

  // Combined row+column marginals for every cell. margP[i] = P(filled) for
  // unknown cells, -1 for known ones. Returns 0 ok, -1 impossible line,
  // -2 work cap hit.
  combinedMarginals(g) {
    const { W, H, rp, cp, margP } = this;
    const rm = this.refreshMarginals(g);
    if (rm !== 0) return rm;
    for (let i = 0; i < g.length; i++) {
      if (g[i] !== U) { margP[i] = -1; continue; }
      const pr = rp[i], pc = cp[i];
      if (pr <= 0 || pc <= 0) margP[i] = 0;
      else if (pr >= 1 || pc >= 1) margP[i] = 1;
      else margP[i] = (pr * pc) / (pr * pc + (1 - pr) * (1 - pc));
    }
    return 0;
  }

  // One branch of a probe: set cell to v and propagate. Returns {st, g2}.
  branch(g, cell, v) {
    const g2 = g.slice();
    g2[cell] = v;
    const st = this.propagate(g2, [Math.floor(cell / this.W)], [cell % this.W]);
    return { st, g2 };
  }

  // Failed-literal probing with agreement, to a fixed point.
  // Returns 1 solved, 0 stuck, -1 contradiction, -2 work cap hit.
  probe(g) {
    const { W } = this;
    for (;;) {
      let progress = false;
      for (let cell = 0; cell < g.length; cell++) {
        if (g[cell] !== U) continue;
        const bf = this.branch(g, cell, F);
        if (bf.st === -1) { // filled contradicts -> empty
          g[cell] = E;
          const st = this.propagate(g, [Math.floor(cell / W)], [cell % W]);
          if (st < 0) return st;
          progress = true; continue;
        }
        if (bf.st === -2) return -2;
        const be = this.branch(g, cell, E);
        if (be.st === -1) { // empty contradicts -> filled
          g[cell] = F;
          const st = this.propagate(g, [Math.floor(cell / W)], [cell % W]);
          if (st < 0) return st;
          progress = true; continue;
        }
        if (be.st === -2) return -2;
        // agreement: cells equal in both branches and unknown here get set
        let agreed = 0;
        for (let i = 0; i < g.length; i++) {
          if (g[i] === U && bf.g2[i] !== U && bf.g2[i] === be.g2[i]) {
            g[i] = bf.g2[i]; agreed++;
          }
        }
        if (agreed > 0) {
          const st = this.propagate(g, allRows(this.H), allCols(this.W));
          if (st < 0) return st;
          progress = true;
        }
      }
      if (this.solved(g)) return 1;
      if (!progress) return 0;
    }
  }

  // Belief-propagation decimation: repeatedly set the most confident cells
  // (batch, halved on contradiction), propagate, recompute. No backtracking:
  // returns 1 solved, -1 contradiction, -2 work cap hit.
  decimate(g) {
    const { W, H } = this;
    for (;;) {
      if (this.solved(g)) return 1;
      if (WORK >= CAP) return -2;
      const cm = this.combinedMarginals(g);
      if (cm !== 0) return cm;
      const cells = [];
      let bestCell = -1, bestConf = -1, bestP = 0.5;
      for (let i = 0; i < g.length; i++) {
        if (g[i] !== U) continue;
        const p = this.margP[i];
        const conf = Math.abs(p - 0.5);
        if (conf > bestConf) { bestConf = conf; bestCell = i; bestP = p; }
        if (p >= 0.93) cells.push({ cell: i, v: F, conf });
        else if (p <= 0.07) cells.push({ cell: i, v: E, conf });
      }
      if (cells.length === 0)
        cells.push({ cell: bestCell, v: bestP >= 0.5 ? F : E, conf: bestConf });
      cells.sort((a, b) => b.conf - a.conf);
      const snap = g.slice();
      let n = cells.length;
      let ok = false;
      while (n > 0) {
        g.set(snap);
        for (let i = 0; i < n; i++) g[cells[i].cell] = cells[i].v;
        const [dr, dc] = dirtyLines(cells, n, W);
        const st = this.propagate(g, dr, dc);
        if (st === 0) { ok = true; break; }
        if (st === -2) return -2;
        n = Math.floor(n / 2);
      }
      if (!ok) {
        // Even the single most-confident cell failed at its confident value:
        // try the flip; if that fails too, this path is contradictory.
        g.set(snap);
        const c = cells[0];
        g[c.cell] = c.v === F ? E : F;
        const st = this.propagate(g, [Math.floor(c.cell / W)], [c.cell % W]);
        if (st === -1) return -1;
        if (st === -2) return -2;
      }
    }
  }


  // DFS with MRV line choice; probing at shallow depth only.
  // Returns a solved grid, or null (contradiction / budget out).
  dfs(g, depth) {
    const { W, H } = this;
    let bestN = Infinity, bestCell = -1;
    for (let r = 0; r < H; r++) {
      let n = 0, first = -1;
      for (let x = 0; x < W; x++) {
        if (g[r * W + x] === U) { if (first < 0) first = r * W + x; n++; }
      }
      if (n > 0 && n < bestN) { bestN = n; bestCell = first; }
    }
    for (let c = 0; c < W; c++) {
      let n = 0, first = -1;
      for (let y = 0; y < H; y++) {
        if (g[y * W + c] === U) { if (first < 0) first = y * W + c; n++; }
      }
      if (n > 0 && n < bestN) { bestN = n; bestCell = first; }
    }
    if (bestCell < 0) return g; // solved
    for (const v of [F, E]) {
      if (WORK >= CAP) return null;
      const g2 = g.slice();
      g2[bestCell] = v;
      const st = this.propagate(g2, [Math.floor(bestCell / W)], [bestCell % W]);
      if (st === -1) continue;
      if (st === -2) return null;
      if (this.solved(g2)) return g2;
      if (depth < 2) {
        const pr = this.probe(g2);
        if (pr === -1) continue;
        if (pr === -2) return null;
        if (pr === 1) return g2;
      }
      const r = this.dfs(g2, depth + 1);
      if (r) return r;
      if (WORK >= CAP) return null;
    }
    return null;
  }
}

// ---- belief propagation + decimation --------------------------------------
// msgR/msgC hold each line factor's current P(filled) message per cell.
// Sweeps alternate rows and columns; a round's sweeps stop early when the
// largest message change falls below 1e-3. After each round, cells whose
// belief passes the threshold are fixed in one batch (most confident first)
// and propagated. On a batch contradiction the state BEFORE the batch is
// returned (it is consistent) together with fixedConf: every BP-fixed cell
// mapped to its confidence |belief - 0.5| at fix time — the endgame's
// suspect ranking. Starts from g0 (an already-propagated grid).
function bpSolve(s, g0, opts) {
  const { W, H } = s;
  const N = W * H;
  const g = g0.slice();
  const maxN = Math.max(W, H);
  let maxM = 0;
  for (const c of s.rowClues) maxM = Math.max(maxM, c.length);
  for (const c of s.colClues) maxM = Math.max(maxM, c.length);
  const sc = {
    wF: new Float64Array(maxN), wE: new Float64Array(maxN),
    fwd: new Float64Array((maxN + 1) * (maxM + 1)),
    bwd: new Float64Array((maxN + 1) * (maxM + 1)),
    bw: new Float64Array((maxN + 1) * (maxM + 1)),
    diff: new Float64Array(maxN + 1),
  };
  // states[j] = the consistent grid after j successful decimation rounds
  // (states[0] = the starting grid). The endgame walks these backwards.
  const states = [g.slice()];
  const msgR = new Float64Array(N).fill(0.5);
  const msgC = new Float64Array(N).fill(0.5);
  const prior = new Float64Array(maxN), outM = new Float64Array(maxN);
  const vals = new Int8Array(maxN);
  const belief = new Float64Array(N);
  const fixedConf = new Map();
  const damp = opts.damp;
  // Snapshot the current beliefs (used by the endgame for value ordering).
  const snapBelief = () => {
    const b = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      if (g[i] !== U) { b[i] = g[i] === F ? 1 : 0; continue; }
      const a = msgR[i] * msgC[i], c = (1 - msgR[i]) * (1 - msgC[i]);
      b[i] = (a + c) === 0 ? 0.5 : a / (a + c);
    }
    return b;
  };
  // Incremental BP: a line is recomputed only when it is dirty — a cell in
  // it changed value, or a perpendicular message for one of its cells moved
  // by more than EPS. Late sweeps touch almost no lines.
  const EPS = 1e-3;
  const rowDirty = new Uint8Array(H).fill(1);
  const colDirty = new Uint8Array(W).fill(1);
  let flips = 0; // batch-contradiction recoveries used in this run
  for (let round = 0; round < opts.maxRounds; round++) {
    if (s.solved(g)) return { ok: true, g, fixedConf, belief: snapBelief(), states };
    // BP sweeps over dirty lines only; a sweep that processes no line has
    // converged.
    let stop = 0; // 1 = contradiction, 2 = budget out
    for (let sw = 0; sw < opts.maxSweeps && !stop; sw++) {
      let processed = 0;
      for (let r = 0; r < H && !stop; r++) {
        if (!rowDirty[r]) continue;
        rowDirty[r] = 0; processed++;
        for (let x = 0; x < W; x++) { vals[x] = g[r * W + x]; prior[x] = msgC[r * W + x]; }
        const t = wLineMarg(vals, W, s.rowClues[r], prior, outM, sc);
        if (t === 0) { stop = 1; break; }
        if (t === -2) { stop = 2; break; }
        for (let x = 0; x < W; x++) {
          const i = r * W + x;
          if (g[i] === U) {
            const nv = damp * msgR[i] + (1 - damp) * msgFromMarg(outM[x], prior[x]);
            if (Math.abs(nv - msgR[i]) > EPS) colDirty[x] = 1;
            msgR[i] = nv;
          }
        }
      }
      for (let c = 0; c < W && !stop; c++) {
        if (!colDirty[c]) continue;
        colDirty[c] = 0; processed++;
        for (let y = 0; y < H; y++) { vals[y] = g[y * W + c]; prior[y] = msgR[y * W + c]; }
        const t = wLineMarg(vals, H, s.colClues[c], prior, outM, sc);
        if (t === 0) { stop = 1; break; }
        if (t === -2) { stop = 2; break; }
        for (let y = 0; y < H; y++) {
          const i = y * W + c;
          if (g[i] === U) {
            const nv = damp * msgC[i] + (1 - damp) * msgFromMarg(outM[y], prior[y]);
            if (Math.abs(nv - msgC[i]) > EPS) rowDirty[y] = 1;
            msgC[i] = nv;
          }
        }
      }
      if (processed === 0) break;
    }
    if (stop === 1) return { ok: false, why: 'bp-contra', g, fixedConf, belief: snapBelief(), states };
    if (stop === 2) return { ok: false, why: 'budget', g, fixedConf, belief: snapBelief(), states };
    // beliefs
    for (let i = 0; i < N; i++) {
      if (g[i] !== U) { belief[i] = g[i] === F ? 1 : 0; continue; }
      const a = msgR[i] * msgC[i], b = (1 - msgR[i]) * (1 - msgC[i]);
      belief[i] = (a + b) === 0 ? 0.5 : a / (a + b);
    }
    // decimation batch: threshold cells, most confident first
    const cand = [];
    let bCell = -1, bConf = -1;
    for (let i = 0; i < N; i++) {
      if (g[i] !== U) continue;
      const conf = Math.abs(belief[i] - 0.5);
      if (conf > bConf) { bConf = conf; bCell = i; }
      if (belief[i] >= opts.thresh || belief[i] <= 1 - opts.thresh) cand.push(i);
    }
    cand.sort((a, b) => Math.abs(belief[b] - 0.5) - Math.abs(belief[a] - 0.5));
    if (cand.length > opts.maxFix) cand.length = opts.maxFix;
    if (cand.length === 0 && bCell >= 0) cand.push(bCell);
    if (cand.length === 0) break;
    const gBefore = g.slice();
    const rowsD = new Set(), colsD = new Set();
    for (const i of cand) {
      if (!fixedConf.has(i)) fixedConf.set(i, Math.abs(belief[i] - 0.5));
      g[i] = belief[i] >= 0.5 ? F : E;
      rowsD.add(Math.floor(i / W)); colsD.add(i % W);
    }
    let st = s.propagate(g, [...rowsD], [...colsD]);
    if (st === -1 && flips < 10) {
      // Batch contradiction, surfaced at this batch: on hard instances BP's
      // extreme beliefs are only ~97% accurate (mixture over near-symmetric
      // solution clusters), so a 60-cell batch carries wrong cells. Redo
      // the batch sequentially — set each cell alone, propagate, and flip
      // the cell whose setting contradicts (failed-literal style). Cells
      // set earlier in the sequence stay as context. Bounded recoveries.
      flips++;
      g.set(gBefore);
      let dead = false;
      for (const i of cand) {
        if (g[i] !== U) continue;
        const snap = g.slice();
        const want = belief[i] >= 0.5 ? F : E;
        g[i] = want;
        st = s.propagate(g, [Math.floor(i / W)], [i % W]);
        if (st === -1) {
          g.set(snap);
          g[i] = want === F ? E : F;
          st = s.propagate(g, [Math.floor(i / W)], [i % W]);
          if (st === -1) { g.set(snap); dead = true; break; }
        }
        if (st === -2) return { ok: false, why: 'budget', g: gBefore, fixedConf, belief, states };
      }
      if (dead) return { ok: false, why: 'decimate-contra', g: gBefore, fixedConf, belief, states };
      st = 0;
    }
    if (st === -1) return { ok: false, why: 'decimate-contra', g: gBefore, fixedConf, belief, states };
    if (st === -2) return { ok: false, why: 'budget', g: gBefore, fixedConf, belief, states };
    // Lines through cells changed by the batch or the cascade are dirty.
    for (let i = 0; i < N; i++) {
      if (g[i] !== gBefore[i]) { rowDirty[Math.floor(i / W)] = 1; colDirty[i % W] = 1; }
    }
    states.push(g.slice());
    if (s.solved(g)) return { ok: true, g, fixedConf, belief, states };
    if (opts.endgame && s.unknowns(g) <= opts.endgame)
      return { ok: false, why: 'endgame', g, fixedConf, belief, states };
  }
  return { ok: s.solved(g), why: 'rounds-out', g, fixedConf, belief: snapBelief(), states };
}

// ---- endgame: exact DFS over the residual ----------------------------------
// Plain MRV DFS with propagation only (no probing), node-capped via ctr.
// pref (optional beliefs) orders the values tried at each branch.
function dfsPlain(s, g, ctr, pref) {
  if (ctr.nodes >= ctr.cap || WORK > CAP) return null;
  ctr.nodes++;
  const { W, H } = s;
  let bestN = Infinity, bestCell = -1;
  for (let r = 0; r < H; r++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) {
      if (g[r * W + x] === U) { if (first < 0) first = r * W + x; n++; }
    }
    if (n > 0 && n < bestN) { bestN = n; bestCell = first; }
  }
  for (let c = 0; c < W; c++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) {
      if (g[y * W + c] === U) { if (first < 0) first = y * W + c; n++; }
    }
    if (n > 0 && n < bestN) { bestN = n; bestCell = first; }
  }
  if (bestCell < 0) return g; // solved
  const ord = pref && pref[bestCell] < 0.5 ? [E, F] : [F, E];
  for (const v of ord) {
    if (ctr.nodes >= ctr.cap || WORK > CAP) return null;
    const g2 = g.slice();
    g2[bestCell] = v;
    const st = s.propagate(g2, [Math.floor(bestCell / W)], [bestCell % W]);
    if (st === -1) continue;
    if (st === -2) return null;
    if (s.solved(g2)) return g2;
    const r = dfsPlain(s, g2, ctr, pref);
    if (r) return r;
  }
  return null;
}

// Min-flip cost of a complete 0/1 line against its clue (forward min-plus
// DP, same recurrence as the exact line counter): 0 iff the line is valid.
function minFlipsLine(bits, n, clue, fwd, pref) {
  const m = clue.length;
  pref[0] = 0;
  for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + bits[i];
  const Wm = m + 1, PN = (n + 1) * Wm;
  fwd.fill(Infinity, 0, PN);
  fwd[0] = 0;
  for (let p = 0; p < n; p++) {
    for (let k = 0; k <= m; k++) {
      const v = fwd[p * Wm + k];
      if (v === Infinity) continue;
      const e = v + bits[p]; // empty at p: flip cost if the cell is filled
      if (e < fwd[(p + 1) * Wm + k]) fwd[(p + 1) * Wm + k] = e;
      if (k < m) {
        const b = clue[k];
        if (p + b <= n) {
          const bc = b - (pref[p + b] - pref[p]); // zeros inside the block
          if (p + b === n) { const t = v + bc; if (t < fwd[n * Wm + k + 1]) fwd[n * Wm + k + 1] = t; }
          else { const t = v + bc + bits[p + b]; if (t < fwd[(p + b + 1) * Wm + k + 1]) fwd[(p + b + 1) * Wm + k + 1] = t; }
        }
      }
    }
  }
  return fwd[n * Wm + m];
}

// Layered exact endgame over a BP run's snapshots. Measured failure anatomy
// (practice i008): a confidently-wrong batch cell can enter in an early
// round, poison every later snapshot, and only surface as a contradiction
// dozens of rounds later. Thin poisoned states prove non-extendable in a
// handful of DFS nodes; the snapshot just before the poison round solves in
// tens of nodes; the belief-completed grid sits within a few flips of a
// solution. Attempts, cheapest first:
//  A) defect-focused DFS: complete the last state by belief; if the total
//     line defect is small, un-fix the defect rows/columns and DFS there.
//  B) walk-back ladder over the newest snapshots — restoring the snapshot
//     from before a round removes that round's decisions AND everything
//     propagation derived from them.
//  C) deep walk over all remaining snapshots with <=450 unknowns, small
//     per-state cap, skipping ahead after a cap-abort (expensive band).
//  D) un-fix ladder: drop the least-confident batch cells of the last state.
function endgame(s, bp) {
  const states = bp.states;
  if (!states || !states.length) return null;
  const lastIdx = states.length - 1;
  const maxN = Math.max(s.W, s.H);
  let maxM = 0;
  for (const c of s.rowClues) maxM = Math.max(maxM, c.length);
  for (const c of s.colClues) maxM = Math.max(maxM, c.length);
  const mfFwd = new Float64Array((maxN + 1) * (maxM + 1));
  const mfPref = new Int32Array(maxN + 1);
  // A) defect-focused DFS on the belief completion of the last state
  {
    const full = bp.g.slice();
    for (let i = 0; i < full.length; i++)
      if (full[i] === U) full[i] = bp.belief && bp.belief[i] >= 0.5 ? F : E;
    const bits = new Uint8Array(full.length);
    for (let i = 0; i < full.length; i++) bits[i] = full[i] === F ? 1 : 0;
    const badRows = new Set(), badCols = new Set();
    let defect = 0;
    const lb = new Uint8Array(maxN);
    for (let y = 0; y < s.H; y++) {
      for (let x = 0; x < s.W; x++) lb[x] = bits[y * s.W + x];
      const d = minFlipsLine(lb, s.W, s.rowClues[y], mfFwd, mfPref);
      if (d > 0) { badRows.add(y); defect += d; }
    }
    for (let x = 0; x < s.W; x++) {
      for (let y = 0; y < s.H; y++) lb[y] = bits[y * s.W + x];
      const d = minFlipsLine(lb, s.H, s.colClues[x], mfFwd, mfPref);
      if (d > 0) { badCols.add(x); defect += d; }
    }
    if (defect > 0 && defect <= 16) {
      const g = bp.g.slice();
      for (let i = 0; i < g.length; i++) {
        const y = Math.floor(i / s.W), x = i % s.W;
        if (badRows.has(y) || badCols.has(x)) g[i] = U;
      }
      if (s.propagate(g, allRows(s.H), allCols(s.W)) === 0 && s.unknowns(g) <= 900) {
        if (s.solved(g)) return g;
        const sol = dfsPlain(s, g, { nodes: 0, cap: 8000 }, bp.belief);
        if (sol) return sol;
        if (WORK > CAP) return null;
      }
    }
  }
  // B) walk-back ladder over the newest snapshots
  const backs = [0, 1, 2, 4, 8, 16, 32];
  const caps = [10000, 10000, 12000, 16000, 20000, 24000, 32000];
  const tried = new Set();
  for (let a = 0; a < backs.length; a++) {
    const idx = lastIdx - backs[a];
    if (idx < 0) break;
    if (WORK > CAP) return null;
    tried.add(idx);
    const g = states[idx].slice();
    if (s.unknowns(g) > 900) continue;
    if (s.solved(g)) return g;
    const sol = dfsPlain(s, g, { nodes: 0, cap: caps[a] }, bp.belief);
    if (sol) return sol;
  }
  // C) deep walk over the remaining snapshots with <=450 unknowns
  {
    let budget = 22000, skip = 0;
    for (let idx = lastIdx; idx >= 0 && budget > 0; idx--) {
      if (WORK > CAP) return null;
      if (tried.has(idx)) continue;
      const g = states[idx];
      if (s.unknowns(g) > 450) continue;
      if (skip > 0) { skip--; continue; }
      const ctr = { nodes: 0, cap: 2000 };
      const sol = dfsPlain(s, g.slice(), ctr, bp.belief);
      budget -= ctr.nodes;
      if (sol) return sol;
      if (ctr.nodes >= ctr.cap) skip = 3; // cap-abort: expensive band, jump
    }
  }
  // D) un-fix ladder over the least-confident batch cells of the last state
  if (bp.fixedConf && bp.fixedConf.size) {
    const sorted = [...bp.fixedConf.entries()].sort((a, b) => a[1] - b[1]);
    for (const K of [128, 384]) {
      if (WORK > CAP) return null;
      if (sorted.length < 16) break;
      const g = bp.g.slice();
      const n = Math.min(K, sorted.length);
      for (let i = 0; i < n; i++) g[sorted[i][0]] = U;
      if (s.propagate(g, allRows(s.H), allCols(s.W)) !== 0) continue;
      if (s.unknowns(g) > 900) continue;
      if (s.solved(g)) return g;
      const sol = dfsPlain(s, g, { nodes: 0, cap: 10000 }, bp.belief);
      if (sol) return sol;
    }
  }
  return null;
}

function allRows(H) { const a = []; for (let i = 0; i < H; i++) a.push(i); return a; }
function allCols(W) { const a = []; for (let i = 0; i < W; i++) a.push(i); return a; }

// Unique rows/cols touched by the first n cells of a list.
function dirtyLines(cells, n, W) {
  const rows = [], cols = [];
  const rSeen = new Set(), cSeen = new Set();
  for (let i = 0; i < n; i++) {
    const r = Math.floor(cells[i].cell / W), c = cells[i].cell % W;
    if (!rSeen.has(r)) { rSeen.add(r); rows.push(r); }
    if (!cSeen.has(c)) { cSeen.add(c); cols.push(c); }
  }
  return [rows, cols];
}

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function solveInstance(p, cap) {
  CAP = cap;
  const s = new Solver(p.width, p.height, p.rows, p.cols);
  const g = new Int8Array(p.width * p.height);
  const startWork = WORK;
  const area = p.width * p.height;
  let st = s.propagate(g, allRows(p.height), allCols(p.width));
  let solved = false;
  if (st === 0) {
    if (s.solved(g)) solved = true;
    else if (area < 1200) {
      // Small grids: marginal decimation, then probing + DFS. Measured on
      // practice: this class falls to propagation + light search.
      const snap0 = g.slice();
      const d = s.decimate(g);
      if (d === 1) solved = true;
      else if (d === -1) {
        g.set(snap0);
        const pr = s.probe(g);
        if (pr === 1) solved = true;
        else if (pr === 0) {
          const r = s.dfs(g, 0);
          if (r) { g.set(r); solved = true; }
        }
      }
    } else {
      // Big grids: propagation alone deduces almost nothing here (measured:
      // ~2 of ~4,000 cells on the 60+ practice grids), probing finds ~1
      // failed literal, greedy decimation commits a wrong confident cell,
      // and cell-DFS explodes. What works (measured): belief propagation
      // over the line automata + batch decimation, then an exact endgame
      // that re-opens the least-confident BP decisions.
      const snap0 = g.slice();
      let bestG = null; // consistent state with the fewest unknowns so far
      const configs = [
        { damp: 0.3, thresh: 0.99 },
        { damp: 0.55, thresh: 0.995 },
      ];
      for (const cfg of configs) {
        if (solved || WORK > CAP) break;
        const bp = bpSolve(s, snap0, {
          damp: cfg.damp, thresh: cfg.thresh,
          maxFix: 60, maxSweeps: 25, maxRounds: 400, endgame: 0,
        });
        if (bp.ok) { g.set(bp.g); solved = true; break; }
        if (!bestG || s.unknowns(bp.g) < s.unknowns(bestG)) bestG = bp.g;
        const sol = endgame(s, bp);
        if (sol) { g.set(sol); solved = true; break; }
      }
      if (!solved && bestG) g.set(bestG);
    }
  }
  return { grid: g, solved, work: WORK - startWork, unknowns: s.unknowns(g) };
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const puzzles = ids.map((id) => {
    const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    return { id, ...p, area: p.width * p.height };
  });
  const totalArea = puzzles.reduce((a, p) => a + p.area, 0);
  // Small instances first: cheap wins banked, big ones keep the reserve.
  const order = [...puzzles].sort((a, b) => a.area - b.area);
  let remaining = TOTAL_WORK;
  for (const p of order) {
    const share = Math.max(120000, Math.floor(TOTAL_WORK * p.area / totalArea));
    const cap = WORK + Math.min(share, remaining);
    const res = solveInstance(p, cap);
    remaining = Math.max(0, TOTAL_WORK - WORK);
    const lines = [];
    for (let y = 0; y < p.height; y++) {
      let row = '';
      for (let x = 0; x < p.width; x++) row += res.grid[y * p.width + x] === F ? '#' : '.';
      lines.push(row);
    }
    mkdirSync(join(O, p.id), { recursive: true });
    writeFileSync(join(O, p.id, 'solution.txt'), lines.join('\n') + '\n');
    console.error(`${p.id} ${p.width}x${p.height} solved=${res.solved} unknowns=${res.unknowns} work=${res.work} totalWork=${WORK}`);
  }
}

main();
