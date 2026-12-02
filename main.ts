import {
  closeSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  renameSync,
  statSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs';
import { join } from 'node:path';

const EMPTY = 1;
const FILLED = 2;
const UNKNOWN = 3;
const MAX_DIM = 512;
const MAX_AREA = 65536;

interface Puzzle {
  id: string;
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

interface ParseResult {
  ok: boolean;
  puzzle?: Puzzle;
  recoverableDims?: { width: number; height: number };
  error?: string;
}

interface LineInfo {
  clue: Int32Array;
  lo: Int32Array;
  len: number;
  slack: number;
  isRow: boolean;
  index: number;
}

function parseClueStrict(raw: string, maxLen: number): { ok: boolean; clue: number[]; error?: string } {
  const t = raw.trim();
  if (t === '' || t === '0') return { ok: true, clue: [] };
  const parts = t.split(/\s+/);
  const out: number[] = [];
  let sum = 0;
  for (let i = 0; i < parts.length; i++) {
    const tok = parts[i]!;
    if (!/^\d+$/.test(tok)) {
      return { ok: false, clue: [], error: `invalid clue token "${tok}"` };
    }
    const v = Number(tok);
    if (!Number.isSafeInteger(v) || v < 1 || v > maxLen) {
      return { ok: false, clue: [], error: `clue run ${tok} out of range 1..${maxLen}` };
    }
    out.push(v);
    sum += v;
  }
  const minLen = sum + out.length - 1;
  if (minLen > maxLen) {
    return { ok: false, clue: [], error: `clue runs require ${minLen} cells > line length ${maxLen}` };
  }
  return { ok: true, clue: out };
}

function parsePuzzle(id: string, text: string): ParseResult {
  const body = text.endsWith('\r\n')
    ? text.slice(0, -2)
    : text.endsWith('\n')
      ? text.slice(0, -1)
      : text;
  const lines = body.split(/\r?\n/);
  const headerRaw = (lines[0] ?? '').trim();
  const dims = headerRaw === '' ? [] : headerRaw.split(/\s+/);
  if (dims.length !== 2 || !/^\d+$/.test(dims[0]!) || !/^\d+$/.test(dims[1]!)) {
    return { ok: false, error: `invalid header "${headerRaw}"` };
  }
  const width = Number(dims[0]);
  const height = Number(dims[1]);
  if (
    !Number.isSafeInteger(width) ||
    !Number.isSafeInteger(height) ||
    width < 1 ||
    height < 1 ||
    width > MAX_DIM ||
    height > MAX_DIM ||
    width * height > MAX_AREA
  ) {
    return { ok: false, error: `dimensions ${width}x${height} out of supported bounds` };
  }

  const expectedLines = 1 + height + width;
  if (lines.length !== expectedLines) {
    return {
      ok: false,
      recoverableDims: { width, height },
      error: `expected ${expectedLines} lines, got ${lines.length}`,
    };
  }

  const rows: number[][] = [];
  for (let y = 0; y < height; y++) {
    const r = parseClueStrict(lines[1 + y]!, width);
    if (!r.ok) {
      return {
        ok: false,
        recoverableDims: { width, height },
        error: `row ${y}: ${r.error}`,
      };
    }
    rows.push(r.clue);
  }
  const cols: number[][] = [];
  for (let x = 0; x < width; x++) {
    const c = parseClueStrict(lines[1 + height + x]!, height);
    if (!c.ok) {
      return {
        ok: false,
        recoverableDims: { width, height },
        error: `col ${x}: ${c.error}`,
      };
    }
    cols.push(c.clue);
  }
  return { ok: true, puzzle: { id, width, height, rows, cols } };
}

function verifyGrid(p: Puzzle, grid: Uint8Array): boolean {
  const { width: W, height: H, rows, cols } = p;
  if (grid.length !== W * H) return false;
  for (let y = 0; y < H; y++) {
    const clue = rows[y]!;
    let ci = 0;
    let run = 0;
    const base = y * W;
    for (let x = 0; x < W; x++) {
      if (grid[base + x] === FILLED) {
        run++;
      } else if (run > 0) {
        if (ci >= clue.length || clue[ci] !== run) return false;
        ci++;
        run = 0;
      }
    }
    if (run > 0) {
      if (ci >= clue.length || clue[ci] !== run) return false;
      ci++;
    }
    if (ci !== clue.length) return false;
  }
  for (let x = 0; x < W; x++) {
    const clue = cols[x]!;
    let ci = 0;
    let run = 0;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === FILLED) {
        run++;
      } else if (run > 0) {
        if (ci >= clue.length || clue[ci] !== run) return false;
        ci++;
        run = 0;
      }
    }
    if (run > 0) {
      if (ci >= clue.length || clue[ci] !== run) return false;
      ci++;
    }
    if (ci !== clue.length) return false;
  }
  return true;
}

function formatGrid(p: Puzzle, grid: Uint8Array): string {
  const { width: W, height: H } = p;
  const out: string[] = new Array(H);
  for (let y = 0; y < H; y++) {
    let s = '';
    const base = y * W;
    for (let x = 0; x < W; x++) {
      s += grid[base + x] === FILLED ? '#' : '.';
    }
    out[y] = s;
  }
  return out.join('\n') + '\n';
}

function luby(i: number): number {
  let k = 1;
  while ((1 << k) - 1 < i) k++;
  if (i === (1 << k) - 1) return 1 << (k - 1);
  return luby(i - (1 << (k - 1)) + 1);
}

class Solver {
  readonly p: Puzzle;
  readonly W: number;
  readonly H: number;
  readonly N: number;
  readonly numLines: number;
  readonly lines: LineInfo[];
  readonly lineBaseTight: Float64Array;

  readonly grid: Uint8Array;
  readonly lineUnknowns: Int32Array;
  unknownTotal: number;

  // Cell trail + BFS head for root 2-SAT implication propagation
  readonly trailPos: Int32Array;
  trailLen: number;
  implHead: number;

  // Permanent root-valid binary implication graph: impl[lit] = list of implied lits
  // lit = (pos << 1) | (val === FILLED ? 1 : 0); negation = lit ^ 1
  readonly impl: number[][];
  totalImplEdges: number;
  readonly maxImplEdges: number;

  // Priority queue (min-heap) of dirty lines
  readonly inQueue: Uint8Array;
  readonly heap: Int32Array;
  readonly heapKey: Int32Array;
  heapSize: number;

  // Conflict weights
  readonly lineWeight: Float64Array;

  // Reusable line DP buffers
  readonly lineBuf: Uint8Array;
  readonly prefNoFill: Int32Array;
  readonly fillDiff: Int32Array;
  readonly emptyDiff: Int32Array;
  readonly fwd: Uint8Array;

  // Probing scratch buffers
  readonly probeMark: Int32Array;
  readonly probeVal: Uint8Array;
  readonly savedPos: Int32Array;
  readonly savedVal: Uint8Array;
  readonly commonPos: Int32Array;
  readonly commonVal: Uint8Array;
  readonly fp2Mark: Int32Array;
  readonly fp2Val: Uint8Array;
  readonly fp2CommonPos: Int32Array;
  readonly fp2CommonVal: Uint8Array;
  probeStamp: number;
  fp2PairStamp: number;

  // Root-only FP1 propagation cache (NEVER mutated at depth > 0!)
  readonly lastF: Int32Array;
  readonly lastE: Int32Array;
  readonly skipMask: Uint8Array;
  readonly lineTouchStamp: Int32Array;
  touchStamp: number;
  readonly cellCandStamp: Int32Array;
  candStamp: number;
  readonly candPos: Int32Array;
  readonly candScore: Float64Array;
  readonly fp2Survived: Int32Array;
  fp2Stamp: number;
  readonly fp2SurvivedA: Int32Array;
  fp2StampA: number;
  fp2UnkA: number;
  readonly fp2SurvivedB: Int32Array;
  fp2StampB: number;
  fp2UnkB: number;

  // Root DFS candidate rotation (avoid repeating stalled depth-0 literal on consecutive restarts)
  readonly rootTried: Int32Array;
  rootEpoch: number;

  // Edge dedup stamp per literal
  readonly edgeSeen: Int32Array;
  edgeStamp: number;

  // Work & restart accounting (100% deterministic)
  work: number;
  workLimit: number;
  subLimit: number; // soft per-stage budget cap (never sets global `aborted`)
  subCapHit: boolean;
  conflictsInRun: number;
  restartConflictLimit: number;
  aborted: boolean;
  restartTriggered: boolean;
  rootTrailLen: number;

  // Live probe output for last probed cell (used by depth>0 without touching root cache!)
  lastProbeF: number;
  lastProbeE: number;

  // Resumable phase state (for deterministic multi-round scheduling)
  phase1Done: boolean;
  phase2Done: boolean;
  p2PreferB: boolean;
  lastFullFP1Unk: number;
  dfsRun: number;
  bestPartial: Uint8Array;
  bestUnk: number;
  solved: boolean;
  unsat: boolean;

  constructor(p: Puzzle, workLimit: number) {
    this.p = p;
    this.W = p.width;
    this.H = p.height;
    this.N = p.width * p.height;
    this.numLines = p.height + p.width;

    this.grid = new Uint8Array(this.N);
    this.grid.fill(UNKNOWN);
    this.unknownTotal = this.N;

    this.lineUnknowns = new Int32Array(this.numLines);
    this.lines = new Array(this.numLines);
    this.lineBaseTight = new Float64Array(this.numLines);

    const maxLen = Math.max(this.W, this.H);
    let maxDp = 1;

    for (let y = 0; y < this.H; y++) {
      const c = p.rows[y]!;
      const info = this.makeLineInfo(c, this.W, true, y);
      this.lines[y] = info;
      this.lineUnknowns[y] = this.W;
      this.lineBaseTight[y] = 1.0 / (Math.max(0, info.slack) + 1);
      const dp = c.length * (Math.max(0, info.slack) + 1);
      if (dp > maxDp) maxDp = dp;
    }
    for (let x = 0; x < this.W; x++) {
      const c = p.cols[x]!;
      const info = this.makeLineInfo(c, this.H, false, x);
      this.lines[this.H + x] = info;
      this.lineUnknowns[this.H + x] = this.H;
      this.lineBaseTight[this.H + x] = 1.0 / (Math.max(0, info.slack) + 1);
      const dp = c.length * (Math.max(0, info.slack) + 1);
      if (dp > maxDp) maxDp = dp;
    }

    this.trailPos = new Int32Array(this.N + 4);
    this.trailLen = 0;
    this.implHead = 0;

    this.impl = Array.from({ length: this.N * 2 }, () => []);
    this.totalImplEdges = 0;
    this.maxImplEdges = Math.min(600_000, this.N * 120);

    this.inQueue = new Uint8Array(this.numLines);
    this.heap = new Int32Array(this.numLines + 4);
    this.heapKey = new Int32Array(this.numLines);
    this.heapSize = 0;

    this.lineWeight = new Float64Array(this.numLines);
    this.lineWeight.fill(1);

    this.lineBuf = new Uint8Array(maxLen);
    this.prefNoFill = new Int32Array(maxLen + 1);
    this.fillDiff = new Int32Array(maxLen + 2);
    this.emptyDiff = new Int32Array(maxLen + 2);
    this.fwd = new Uint8Array(maxDp + 4);

    this.probeMark = new Int32Array(this.N);
    this.probeVal = new Uint8Array(this.N);
    this.savedPos = new Int32Array(this.N);
    this.savedVal = new Uint8Array(this.N);
    this.commonPos = new Int32Array(this.N);
    this.commonVal = new Uint8Array(this.N);
    this.fp2Mark = new Int32Array(this.N);
    this.fp2Val = new Uint8Array(this.N);
    this.fp2CommonPos = new Int32Array(this.N);
    this.fp2CommonVal = new Uint8Array(this.N);
    this.probeStamp = 0;
    this.fp2PairStamp = 0;

    this.lastF = new Int32Array(this.N);
    this.lastE = new Int32Array(this.N);
    this.skipMask = new Uint8Array(this.N);
    this.lineTouchStamp = new Int32Array(this.numLines);
    this.touchStamp = 0;
    this.cellCandStamp = new Int32Array(this.N);
    this.candStamp = 0;
    this.candPos = new Int32Array(this.N);
    this.candScore = new Float64Array(this.N);
    this.fp2Survived = new Int32Array(this.N * 2);
    this.fp2Stamp = 0;
    this.fp2SurvivedA = new Int32Array(this.N * 2);
    this.fp2StampA = 0;
    this.fp2UnkA = this.N;
    this.fp2SurvivedB = new Int32Array(this.N * 2);
    this.fp2StampB = 0;
    this.fp2UnkB = this.N;

    this.rootTried = new Int32Array(this.N * 2);
    this.rootEpoch = 1;

    this.edgeSeen = new Int32Array(this.N * 2);
    this.edgeStamp = 0;

    this.work = 0;
    this.workLimit = workLimit;
    this.subLimit = workLimit;
    this.subCapHit = false;
    this.conflictsInRun = 0;
    this.restartConflictLimit = 0;
    this.aborted = false;
    this.restartTriggered = false;
    this.rootTrailLen = 0;
    this.lastProbeF = 1;
    this.lastProbeE = 1;

    this.phase1Done = false;
    this.phase2Done = false;
    this.p2PreferB = false;
    this.lastFullFP1Unk = this.N;
    this.dfsRun = 0;
    this.bestPartial = new Uint8Array(this.N);
    this.bestPartial.fill(UNKNOWN);
    this.bestUnk = this.N;
    this.solved = false;
    this.unsat = false;
  }

  private makeLineInfo(clueArr: number[], len: number, isRow: boolean, index: number): LineInfo {
    const k = clueArr.length;
    const clue = new Int32Array(k);
    const lo = new Int32Array(k);
    let pos = 0;
    for (let j = 0; j < k; j++) {
      clue[j] = clueArr[j]!;
      lo[j] = pos;
      pos += clue[j]! + 1;
    }
    const minLen = k === 0 ? 0 : pos - 1;
    return { clue, lo, len, slack: len - minLen, isRow, index };
  }

  private checkBudget(): boolean {
    if (this.work >= this.workLimit) {
      this.aborted = true;
      return false;
    }
    if (this.work >= this.subLimit) {
      this.subCapHit = true;
      return false;
    }
    return true;
  }

  private recordImplications(srcLit: number, start: number, end: number): number {
    if (this.totalImplEdges >= this.maxImplEdges) return 0;
    const grid = this.grid;
    const impl = this.impl;
    const srcList = impl[srcLit]!;
    if (srcList.length >= 96) return 0;

    const stamp = ++this.edgeStamp;
    const seen = this.edgeSeen;
    for (let i = 0; i < srcList.length; i++) seen[srcList[i]!] = stamp;
    seen[srcLit] = stamp;

    const negSrc = srcLit ^ 1;
    let added = 0;
    for (let t = start; t < end; t++) {
      if (this.totalImplEdges >= this.maxImplEdges || srcList.length >= 96) break;
      const pos = this.trailPos[t]!;
      const dstLit = (pos << 1) | (grid[pos] === FILLED ? 1 : 0);
      if (seen[dstLit] === stamp) continue;
      seen[dstLit] = stamp;
      srcList.push(dstLit);
      this.totalImplEdges++;
      added++;

      const negDst = dstLit ^ 1;
      const revList = impl[negDst]!;
      if (revList.length < 96) {
        let hasRev = false;
        for (let r = 0; r < revList.length; r++) {
          if (revList[r] === negSrc) {
            hasRev = true;
            break;
          }
        }
        if (!hasRev) {
          revList.push(negSrc);
          this.totalImplEdges++;
          added++;
        }
      }
    }
    return added;
  }

  private enqueue(li: number): void {
    if (this.inQueue[li]) return;
    this.inQueue[li] = 1;
    const info = this.lines[li]!;
    const unk = this.lineUnknowns[li]!;
    const key = unk === 0 ? 0 : (Math.max(0, info.slack) + 1) * (info.clue.length + 1) + unk * 4;
    this.heapKey[li] = key;
    let idx = this.heapSize++;
    const heap = this.heap;
    const hKey = this.heapKey;
    while (idx > 0) {
      const parent = (idx - 1) >> 1;
      const pLi = heap[parent]!;
      const pKey = hKey[pLi]!;
      if (key < pKey || (key === pKey && li < pLi)) {
        heap[idx] = pLi;
        idx = parent;
      } else {
        break;
      }
    }
    heap[idx] = li;
  }

  private popQueue(): number {
    const heap = this.heap;
    const hKey = this.heapKey;
    const top = heap[0]!;
    this.inQueue[top] = 0;
    const n = --this.heapSize;
    if (n > 0) {
      const last = heap[n]!;
      const lastKey = hKey[last]!;
      let idx = 0;
      while (true) {
        const left = (idx << 1) + 1;
        if (left >= n) break;
        let smallest = left;
        let sLi = heap[left]!;
        let sKey = hKey[sLi]!;
        const right = left + 1;
        if (right < n) {
          const rLi = heap[right]!;
          const rKey = hKey[rLi]!;
          if (rKey < sKey || (rKey === sKey && rLi < sLi)) {
            smallest = right;
            sLi = rLi;
            sKey = rKey;
          }
        }
        if (sKey < lastKey || (sKey === lastKey && sLi < last)) {
          heap[idx] = sLi;
          idx = smallest;
        } else {
          break;
        }
      }
      heap[idx] = last;
    }
    return top;
  }

  private clearQueue(): void {
    const heap = this.heap;
    const inQ = this.inQueue;
    for (let i = 0; i < this.heapSize; i++) inQ[heap[i]!] = 0;
    this.heapSize = 0;
  }

  private assignCell(pos: number, val: number): boolean {
    const cur = this.grid[pos]!;
    if (cur === val) return true;
    if ((cur & val) === 0) return false;
    this.grid[pos] = val;
    this.trailPos[this.trailLen++] = pos;
    this.unknownTotal--;
    const y = (pos / this.W) | 0;
    const x = pos - y * this.W;
    this.lineUnknowns[y]!--;
    this.lineUnknowns[this.H + x]!--;
    this.enqueue(y);
    this.enqueue(this.H + x);
    return true;
  }

  private rollback(mark: number): void {
    const grid = this.grid;
    const trail = this.trailPos;
    const W = this.W;
    const H = this.H;
    const lu = this.lineUnknowns;
    let len = this.trailLen;
    while (len > mark) {
      const pos = trail[--len]!;
      grid[pos] = UNKNOWN;
      const y = (pos / W) | 0;
      const x = pos - y * W;
      lu[y]!++;
      lu[H + x]!++;
      this.unknownTotal++;
    }
    this.trailLen = mark;
    this.implHead = mark;
    this.clearQueue();
  }

  private solveLine(li: number): boolean {
    const info = this.lines[li]!;
    const L = info.len;
    const clue = info.clue;
    const K = clue.length;
    const S = info.slack;
    const grid = this.grid;
    const line = this.lineBuf;
    const W = this.W;
    const isRow = info.isRow;
    const idx = info.index;
    const startPos = isRow ? idx * W : idx;
    const step = isRow ? 1 : W;

    if (S < 0) return false;

    if (isRow) {
      for (let i = 0; i < L; i++) line[i] = grid[startPos + i]!;
    } else {
      let p = startPos;
      for (let i = 0; i < L; i++) {
        line[i] = grid[p]!;
        p += W;
      }
    }

    if (this.lineUnknowns[li] === 0) {
      this.work += L;
      let ci = 0;
      let run = 0;
      for (let i = 0; i < L; i++) {
        if (line[i] === FILLED) {
          run++;
        } else if (run > 0) {
          if (ci >= K || clue[ci] !== run) return false;
          ci++;
          run = 0;
        }
      }
      if (run > 0) {
        if (ci >= K || clue[ci] !== run) return false;
        ci++;
      }
      return ci === K;
    }

    if (K === 0) {
      this.work += L;
      for (let i = 0; i < L; i++) {
        if (line[i] === FILLED) return false;
      }
      for (let i = 0; i < L; i++) {
        if (line[i] === UNKNOWN) {
          if (!this.assignCell(startPos + i * step, EMPTY)) return false;
        }
      }
      return true;
    }

    const stride = S + 1;
    this.work += K * stride + L;

    const prefNoFill = this.prefNoFill;
    let nf = 0;
    prefNoFill[0] = 0;
    for (let i = 0; i < L; i++) {
      if (line[i] === EMPTY) nf++;
      prefNoFill[i + 1] = nf;
    }

    const lo = info.lo;
    const fwd = this.fwd;

    let sMin = S + 1;
    {
      const b0 = clue[0]!;
      let prefOk = 1;
      for (let s = 0; s <= S; s++) {
        if (s > 0 && line[s - 1] === FILLED) prefOk = 0;
        if (
          prefOk === 1 &&
          prefNoFill[s + b0] === prefNoFill[s] &&
          (s + b0 === L || line[s + b0] !== FILLED)
        ) {
          fwd[s] = 1;
          if (s < sMin) sMin = s;
        } else {
          fwd[s] = 0;
        }
      }
      if (sMin > S) return false;
    }

    for (let j = 1; j < K; j++) {
      const bj = clue[j]!;
      const loj = lo[j]!;
      const prevBase = (j - 1) * stride;
      const curBase = j * stride;
      let prevOk = 0;
      let nextMin = S + 1;
      for (let s = 0; s < sMin; s++) fwd[curBase + s] = 0;
      for (let s = sMin; s <= S; s++) {
        const p = loj + s;
        if (line[p - 1] === FILLED) {
          prevOk = 0;
          fwd[curBase + s] = 0;
        } else {
          prevOk |= fwd[prevBase + s]!;
          if (
            prevOk === 1 &&
            prefNoFill[p + bj] === prefNoFill[p] &&
            (p + bj === L || line[p + bj] !== FILLED)
          ) {
            fwd[curBase + s] = 1;
            if (s < nextMin) nextMin = s;
          } else {
            fwd[curBase + s] = 0;
          }
        }
      }
      sMin = nextMin;
      if (sMin > S) return false;
    }

    const fillDiff = this.fillDiff;
    const emptyDiff = this.emptyDiff;
    for (let i = 0; i <= L; i++) {
      fillDiff[i] = 0;
      emptyDiff[i] = 0;
    }

    let minEndLast = L + 1;
    let sMax = -1;
    {
      const j = K - 1;
      const bj = clue[j]!;
      const loj = lo[j]!;
      const base = j * stride;
      let tailOk = 1;
      for (let s = S; s >= 0; s--) {
        const p = loj + s;
        const e = p + bj;
        if (e < L && line[e] === FILLED) tailOk = 0;
        if (tailOk === 1 && fwd[base + s] === 1) {
          if (s > sMax) sMax = s;
          minEndLast = e;
          fillDiff[p]!++;
          fillDiff[e]!--;
        } else {
          fwd[base + s] = 0;
        }
      }
    }

    if (sMax < 0) return false;
    if (minEndLast < L) {
      emptyDiff[minEndLast]!++;
      emptyDiff[L]!--;
    }

    for (let j = K - 2; j >= 0; j--) {
      const bj = clue[j]!;
      const loj = lo[j]!;
      const base = j * stride;
      const nextBase = (j + 1) * stride;
      let maxNextStart = -1;
      let nextMax = -1;
      for (let s = S; s > sMax; s--) fwd[base + s] = 0;
      for (let s = sMax; s >= 0; s--) {
        const p = loj + s;
        const e = p + bj;
        if (fwd[nextBase + s] === 1 && maxNextStart === -1) {
          maxNextStart = e + 1;
        }
        if (line[e] === FILLED) {
          maxNextStart = -1;
          fwd[base + s] = 0;
        } else if (fwd[base + s] === 1 && maxNextStart !== -1) {
          if (s > nextMax) nextMax = s;
          fillDiff[p]!++;
          fillDiff[e]!--;
          emptyDiff[e]!++;
          emptyDiff[maxNextStart]!--;
        } else {
          fwd[base + s] = 0;
        }
      }
      sMax = nextMax;
      if (sMax < 0) return false;
    }

    if (sMax > 0) {
      emptyDiff[0]!++;
      emptyDiff[sMax]!--;
    }

    let fCnt = 0;
    let eCnt = 0;
    for (let i = 0; i < L; i++) {
      fCnt += fillDiff[i]!;
      eCnt += emptyDiff[i]!;
      const mask = (eCnt > 0 ? EMPTY : 0) | (fCnt > 0 ? FILLED : 0);
      if (mask === 0) return false;
      if (mask !== UNKNOWN && line[i] === UNKNOWN) {
        if (!this.assignCell(startPos + i * step, mask)) return false;
      }
    }
    return true;
  }

  private propagate(recordConflict: boolean): boolean {
    const impl = this.impl;
    const grid = this.grid;
    const trail = this.trailPos;

    while (true) {
      while (this.implHead < this.trailLen) {
        const pos = trail[this.implHead++]!;
        const lit = (pos << 1) | (grid[pos] === FILLED ? 1 : 0);
        const list = impl[lit]!;
        const len = list.length;
        if (len > 0) {
          this.work += (len >> 3) + 1;
          for (let i = 0; i < len; i++) {
            const dst = list[i]!;
            const dPos = dst >> 1;
            const dVal = (dst & 1) ? FILLED : EMPTY;
            const cur = grid[dPos]!;
            if (cur === dVal) continue;
            if (cur !== UNKNOWN) {
              this.clearQueue();
              return false;
            }
            this.assignCell(dPos, dVal);
          }
        }
      }

      if (this.heapSize === 0) return true;
      if (!this.checkBudget()) {
        this.clearQueue();
        return false;
      }
      const li = this.popQueue();
      if (!this.solveLine(li)) {
        if (recordConflict) this.lineWeight[li]! += 1;
        this.clearQueue();
        return false;
      }
    }
  }

  // Probe a single cell both ways.
  // updateRootCache and recordImpl MUST ONLY be true at true root (depth === 0)!
  // Writes live propagation counts to this.lastProbeF / this.lastProbeE when both sides succeed.
  // returns: 2 = solved, -1 = unsat/budget-stop, 1 = deduced forced/common cell(s), 0 = no deduction
  private probeCell(pos: number, updateRootCache: boolean, useSkip: boolean, recordImpl: boolean): number {
    const grid = this.grid;
    if (grid[pos] !== UNKNOWN) return 0;
    if (!this.checkBudget()) return -1;

    const skip = this.skipMask;
    if (useSkip && skip[pos] === 3) {
      this.lastProbeF = 1;
      this.lastProbeE = 1;
      return 0;
    }

    let fCnt = 0;
    let didF = false;
    const stamp = ++this.probeStamp;
    const pMark = this.probeMark;
    const pVal = this.probeVal;
    const sPos = this.savedPos;
    const sVal = this.savedVal;

    if (!useSkip || (skip[pos]! & 2) === 0) {
      didF = true;
      const m0 = this.trailLen;
      let okF = this.assignCell(pos, FILLED);
      if (okF) okF = this.propagate(false);
      if (this.aborted || this.subCapHit) {
        this.rollback(m0);
        return -1;
      }
      if (okF && this.unknownTotal === 0) return 2;

      if (!okF) {
        this.rollback(m0);
        if (!this.assignCell(pos, EMPTY) || !this.propagate(true)) return -1;
        if (this.unknownTotal === 0) return 2;
        if (useSkip) skip.fill(0);
        return 1;
      }

      fCnt = this.trailLen - m0;
      if (recordImpl && fCnt > 1) {
        this.recordImplications((pos << 1) | 1, m0 + 1, this.trailLen);
      }
      for (let t = 0; t < fCnt; t++) {
        const cp = this.trailPos[m0 + t]!;
        const cv = grid[cp]!;
        if (useSkip) skip[cp]! |= cv;
        sPos[t] = cp;
        sVal[t] = cv;
        pMark[cp] = stamp;
        pVal[cp] = cv;
      }
      this.rollback(m0);
    }

    if (!useSkip || (skip[pos]! & 1) === 0) {
      const m1 = this.trailLen;
      let okE = this.assignCell(pos, EMPTY);
      if (okE) okE = this.propagate(false);
      if (this.aborted || this.subCapHit) {
        this.rollback(m1);
        return -1;
      }
      if (okE && this.unknownTotal === 0) return 2;

      if (!okE) {
        this.rollback(m1);
        if (didF) {
          for (let t = 0; t < fCnt; t++) {
            if (!this.assignCell(sPos[t]!, sVal[t]!)) return -1;
          }
        } else {
          if (!this.assignCell(pos, FILLED)) return -1;
        }
        if (!this.propagate(true)) return -1;
        if (this.unknownTotal === 0) return 2;
        if (useSkip) skip.fill(0);
        return 1;
      }

      const eCnt = this.trailLen - m1;
      if (recordImpl && eCnt > 1) {
        this.recordImplications(pos << 1, m1 + 1, this.trailLen);
      }
      let cCnt = 0;
      for (let t = 0; t < eCnt; t++) {
        const cp = this.trailPos[m1 + t]!;
        const cv = grid[cp]!;
        if (useSkip) skip[cp]! |= cv;
        if (didF && pMark[cp] === stamp && pVal[cp] === cv) {
          this.commonPos[cCnt] = cp;
          this.commonVal[cCnt] = cv;
          cCnt++;
        }
      }
      this.rollback(m1);

      if (cCnt > 0) {
        for (let t = 0; t < cCnt; t++) {
          if (!this.assignCell(this.commonPos[t]!, this.commonVal[t]!)) return -1;
        }
        if (!this.propagate(true)) return -1;
        if (this.unknownTotal === 0) return 2;
        if (useSkip) skip.fill(0);
        return 1;
      }

      if (didF) {
        this.lastProbeF = fCnt;
        this.lastProbeE = eCnt;
        if (updateRootCache) {
          this.lastF[pos] = fCnt;
          this.lastE[pos] = eCnt;
        }
      } else {
        this.lastProbeF = 1;
        this.lastProbeE = eCnt;
      }
    } else {
      this.lastProbeF = fCnt > 0 ? fCnt : 1;
      this.lastProbeE = 1;
    }
    return 0;
  }

  private collectTouchedCells(trailStart: number, trailEnd: number, maxCands: number): Int32Array {
    const W = this.W;
    const H = this.H;
    const grid = this.grid;
    const lTouch = this.lineTouchStamp;
    const cMark = this.cellCandStamp;
    const lTight = this.lineBaseTight;
    const lf = this.lastF;
    const le = this.lastE;
    const lw = this.lineWeight;

    const tStamp = ++this.touchStamp;
    for (let t = trailStart; t < trailEnd; t++) {
      const cp = this.trailPos[t]!;
      const y = (cp / W) | 0;
      const x = cp - y * W;
      lTouch[y] = tStamp;
      lTouch[H + x] = tStamp;
    }

    const cStamp = ++this.candStamp;
    let cnt = 0;
    let lowCnt = 0;
    for (let y = 0; y < H; y++) {
      if (lTouch[y] !== tStamp) continue;
      const base = y * W;
      for (let x = 0; x < W; x++) {
        const pos = base + x;
        if (grid[pos] === UNKNOWN && cMark[pos] !== cStamp) {
          cMark[pos] = cStamp;
          let adj = 0;
          if (x > 0 && grid[pos - 1] !== UNKNOWN) adj += 5;
          if (x + 1 < W && grid[pos + 1] !== UNKNOWN) adj += 5;
          if (y > 0 && grid[pos - W] !== UNKNOWN) adj += 5;
          if (y + 1 < H && grid[pos + W] !== UNKNOWN) adj += 5;
          const both = lTouch[H + x] === tStamp ? 28 : 0;
          const hot = lf[pos]! + le[pos]!;
          if (adj === 0 && both === 0 && hot < 3 && cnt >= maxCands) {
            lowCnt++;
            continue;
          }
          this.candPos[cnt] = pos;
          this.candScore[cnt] =
            both + adj + hot * 2 + (lTight[y]! + lTight[H + x]!) * 30 + (lw[y]! + lw[H + x]!) * 2;
          cnt++;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (lTouch[H + x] !== tStamp) continue;
      for (let y = 0; y < H; y++) {
        const pos = y * W + x;
        if (grid[pos] === UNKNOWN && cMark[pos] !== cStamp) {
          cMark[pos] = cStamp;
          let adj = 0;
          if (x > 0 && grid[pos - 1] !== UNKNOWN) adj += 5;
          if (x + 1 < W && grid[pos + 1] !== UNKNOWN) adj += 5;
          if (y > 0 && grid[pos - W] !== UNKNOWN) adj += 5;
          if (y + 1 < H && grid[pos + W] !== UNKNOWN) adj += 5;
          const hot = lf[pos]! + le[pos]!;
          if (adj === 0 && hot < 3 && cnt >= maxCands) {
            lowCnt++;
            continue;
          }
          this.candPos[cnt] = pos;
          this.candScore[cnt] =
            adj + hot * 2 + (lTight[y]! + lTight[H + x]!) * 30 + (lw[y]! + lw[H + x]!) * 2;
          cnt++;
        }
      }
    }
    void lowCnt;

    const k = cnt < maxCands ? cnt : maxCands;
    for (let i = 0; i < k; i++) {
      let best = i;
      let bS = this.candScore[i]!;
      let bP = this.candPos[i]!;
      for (let j = i + 1; j < cnt; j++) {
        const sc = this.candScore[j]!;
        const po = this.candPos[j]!;
        if (sc > bS || (sc === bS && po < bP)) {
          best = j;
          bS = sc;
          bP = po;
        }
      }
      if (best !== i) {
        this.candScore[best] = this.candScore[i]!;
        this.candPos[best] = this.candPos[i]!;
        this.candScore[i] = bS;
        this.candPos[i] = bP;
      }
    }
    const out = new Int32Array(k);
    for (let i = 0; i < k; i++) out[i] = this.candPos[i]!;
    return out;
  }

  private runFP1(
    trailStart: number,
    fullBoard: boolean,
    maxCandsPerRound: number,
    maxRounds: number,
    updateRootCache: boolean,
    recordImpl: boolean
  ): number {
    const N = this.N;
    const grid = this.grid;
    let curStart = trailStart;
    const useSkip = !updateRootCache && !recordImpl;
    if (useSkip) this.skipMask.fill(0);

    for (let round = 0; round < maxRounds; round++) {
      if (this.unknownTotal === 0) return 1;
      if (!this.checkBudget()) return -1;

      const prevTrail = this.trailLen;
      let progress = false;

      if (fullBoard && round === 0) {
        for (let pos = 0; pos < N; pos++) {
          if (grid[pos] !== UNKNOWN) continue;
          const r = this.probeCell(pos, updateRootCache, false, recordImpl);
          if (r === 2) return 1;
          if (r === -1) return -1;
          if (r === 1) progress = true;
        }
      } else {
        if (curStart >= this.trailLen) break;
        const cands = this.collectTouchedCells(curStart, this.trailLen, maxCandsPerRound);
        for (let i = 0; i < cands.length; i++) {
          const r = this.probeCell(cands[i]!, updateRootCache, useSkip, recordImpl);
          if (r === 2) return 1;
          if (r === -1) return -1;
          if (r === 1) progress = true;
        }
      }

      if (!progress) break;
      curStart = prevTrail;
    }
    return this.unknownTotal === 0 ? 1 : 0;
  }

  private runTargetedFP2(
    maxOuterPasses: number,
    maxLiteralsPerPass: number,
    innerCands: number,
    innerRounds: number,
    minGain: number,
    atRoot: boolean,
    lane: number = 0
  ): number {
    const N = this.N;
    const grid = this.grid;
    const lf = this.lastF;
    const le = this.lastE;
    const survived =
      lane === 1 ? this.fp2SurvivedA : lane === 2 ? this.fp2SurvivedB : this.fp2Survived;
    const survA = this.fp2SurvivedA;
    const survB = this.fp2SurvivedB;

    for (let pass = 0; pass < maxOuterPasses; pass++) {
      if (this.unknownTotal === 0) return 1;
      if (!this.checkBudget()) return 0;

      let passStamp: number;
      if (lane === 1) {
        if (pass > 0 || this.fp2StampA === 0 || this.fp2UnkA - this.unknownTotal >= 25) {
          this.fp2StampA++;
          this.fp2UnkA = this.unknownTotal;
        }
        passStamp = this.fp2StampA;
      } else if (lane === 2) {
        if (pass > 0 || this.fp2StampB === 0 || this.fp2UnkB - this.unknownTotal >= 25) {
          this.fp2StampB++;
          this.fp2UnkB = this.unknownTotal;
        }
        passStamp = this.fp2StampB;
      } else {
        passStamp = ++this.fp2Stamp;
      }
      let anyProgressInPass = false;
      const passWorkStart = this.work;
      const passUnkStart = this.unknownTotal;

      while (true) {
        if (this.unknownTotal === 0) return 1;
        if (!this.checkBudget()) return 0;

        const litPos: number[] = [];
        const litVal: number[] = [];
        const litGain: number[] = [];
        const W = this.W;
        const H = this.H;
        for (let pos = 0; pos < N; pos++) {
          if (grid[pos] !== UNKNOWN) continue;
          const f = lf[pos]!;
          const e = le[pos]!;
          const y = (pos / W) | 0;
          const x = pos - y * W;
          let adj = 0;
          if (x > 0 && grid[pos - 1] !== UNKNOWN) adj++;
          if (x + 1 < W && grid[pos + 1] !== UNKNOWN) adj++;
          if (y > 0 && grid[pos - W] !== UNKNOWN) adj++;
          if (y + 1 < H && grid[pos + W] !== UNKNOWN) adj++;
          const effMin = minGain <= 2 && adj > 0 ? 1 : minGain;
          const mult = 10 + adj * 8;
          if (f >= effMin && survived[pos * 2 + 1] !== passStamp) {
            litPos.push(pos);
            litVal.push(FILLED);
            litGain.push(f * mult + adj * 4);
          }
          if (e >= effMin && survived[pos * 2] !== passStamp) {
            litPos.push(pos);
            litVal.push(EMPTY);
            litGain.push(e * mult + adj * 4);
          }
        }
        if (litPos.length === 0) break;

        const idxArr = new Int32Array(litPos.length);
        for (let i = 0; i < idxArr.length; i++) idxArr[i] = i;
        idxArr.sort((a, b) => litGain[b]! - litGain[a]! || litPos[a]! - litPos[b]! || litVal[a]! - litVal[b]!);

        const lim = idxArr.length < maxLiteralsPerPass ? idxArr.length : maxLiteralsPerPass;
        let batchProgress = false;
        let batchGain = 0;

        for (let k = 0; k < lim; k++) {
          if (!this.checkBudget()) return 0;
          const id = idxArr[k]!;
          const pos = litPos[id]!;
          if (grid[pos] !== UNKNOWN) continue;
          const val = litVal[id]!;
          const litKey = pos * 2 + (val === FILLED ? 1 : 0);
          if (survived[litKey] === passStamp) continue;

          const m0 = this.trailLen;
          let ok = this.assignCell(pos, val) && this.propagate(false);
          if (this.aborted || this.subCapHit) {
            this.rollback(m0);
            return 0;
          }
          if (ok && this.unknownTotal === 0) return 1;

          if (ok) {
            const inner = this.runFP1(m0, false, innerCands, innerRounds, false, false);
            if (this.aborted || this.subCapHit) {
              this.rollback(m0);
              return 0;
            }
            if (inner === 1) return 1;
            if (inner === -1) ok = false;
          }

          if (ok && atRoot && this.trailLen > m0 + 1) {
            this.recordImplications(litKey, m0 + 1, this.trailLen);
          }

          if (ok) {
            // Surviving-cascade skip: any literal already deduced in this surviving FP2 state
            // belongs to the same consistent cascade, so skip re-testing it in this pass!
            for (let t = m0; t < this.trailLen; t++) {
              const cp = this.trailPos[t]!;
              survived[(cp << 1) | (grid[cp] === FILLED ? 1 : 0)] = passStamp;
            }
          }

          this.rollback(m0);

          if (!ok) {
            const opp = val === FILLED ? EMPTY : FILLED;
            const prevTrail = this.trailLen;
            if (!this.assignCell(pos, opp) || !this.propagate(true)) {
              return this.aborted || this.subCapHit ? 0 : -1;
            }
            if (this.unknownTotal === 0) return 1;
            // Clear survived stamps on lines touched by the new deduction (fast O(L) per touched line, no sort!)
            const lTouch = this.lineTouchStamp;
            const tStamp = ++this.touchStamp;
            for (let t = prevTrail; t < this.trailLen; t++) {
              const cp = this.trailPos[t]!;
              const cy = (cp / W) | 0;
              const cx = cp - cy * W;
              if (lTouch[cy] !== tStamp) {
                lTouch[cy] = tStamp;
                const rBase = cy * W;
                for (let x2 = 0; x2 < W; x2++) {
                  const tp = rBase + x2;
                  survived[tp * 2] = 0;
                  survived[tp * 2 + 1] = 0;
                  survA[tp * 2] = 0;
                  survA[tp * 2 + 1] = 0;
                  survB[tp * 2] = 0;
                  survB[tp * 2 + 1] = 0;
                }
              }
              if (lTouch[H + cx] !== tStamp) {
                lTouch[H + cx] = tStamp;
                for (let y2 = 0; y2 < H; y2++) {
                  const tp = y2 * W + cx;
                  survived[tp * 2] = 0;
                  survived[tp * 2 + 1] = 0;
                  survA[tp * 2] = 0;
                  survA[tp * 2 + 1] = 0;
                  survB[tp * 2] = 0;
                  survB[tp * 2 + 1] = 0;
                }
              }
            }
            const delta = this.trailLen - prevTrail;
            const refreshCands = delta * 5 + 10 < 36 ? delta * 5 + 10 : 36;
            const fp1 = this.runFP1(prevTrail, false, refreshCands, 2, atRoot, atRoot);
            if (fp1 === 1) return 1;
            if (fp1 === -1) return this.aborted || this.subCapHit ? 0 : -1;
            anyProgressInPass = true;
            batchProgress = true;
            batchGain += this.trailLen - prevTrail;
            if (batchGain >= 16) break;
          }
        }

        if (!batchProgress) break;
      }

      if (!anyProgressInPass) break;
      if (
        minGain >= 4 &&
        this.work - passWorkStart > 40_000_000 &&
        (passUnkStart - this.unknownTotal) * 1_500_000 < this.work - passWorkStart
      ) {
        break;
      }
    }
    return this.unknownTotal === 0 ? 1 : 0;
  }

  private runFP2Pairs(maxCells: number, innerCands: number, innerRounds: number): number {
    const N = this.N;
    const grid = this.grid;
    const lf = this.lastF;
    const le = this.lastE;

    const cands: number[] = [];
    const scores: number[] = [];
    const W = this.W;
    const H = this.H;
    for (let pos = 0; pos < N; pos++) {
      if (grid[pos] !== UNKNOWN) continue;
      const f = lf[pos]!;
      const e = le[pos]!;
      const y = (pos / W) | 0;
      const x = pos - y * W;
      let adj = 0;
      if (x > 0 && grid[pos - 1] !== UNKNOWN) adj++;
      if (x + 1 < W && grid[pos + 1] !== UNKNOWN) adj++;
      if (y > 0 && grid[pos - W] !== UNKNOWN) adj++;
      if (y + 1 < H && grid[pos + W] !== UNKNOWN) adj++;
      if (f + e < 4 && adj === 0) continue;
      cands.push(pos);
      scores.push(((f + 1) * (e + 1) + (f < e ? f : e) * 6) * (1 + adj * 2));
    }
    if (cands.length === 0) return 0;
    const ord = new Int32Array(cands.length);
    for (let i = 0; i < ord.length; i++) ord[i] = i;
    ord.sort((a, b) => scores[b]! - scores[a]! || cands[a]! - cands[b]!);

    const lim = ord.length < maxCells ? ord.length : maxCells;

    for (let k = 0; k < lim; k++) {
      if (this.unknownTotal === 0) return 1;
      if (!this.checkBudget()) return 0;
      const pos = cands[ord[k]!]!;
      if (grid[pos] !== UNKNOWN) continue;

      const m0 = this.trailLen;
      let okF = this.assignCell(pos, FILLED) && this.propagate(false);
      if (this.aborted || this.subCapHit) { this.rollback(m0); return 0; }
      if (okF && this.unknownTotal === 0) return 1;
      if (okF) {
        const inner = this.runFP1(m0, false, innerCands, innerRounds, false, false);
        if (this.aborted || this.subCapHit) { this.rollback(m0); return 0; }
        if (inner === 1) return 1;
        if (inner === -1) okF = false;
      }
      if (!okF) {
        this.rollback(m0);
        const prev = this.trailLen;
        if (!this.assignCell(pos, EMPTY) || !this.propagate(true)) {
          return this.aborted || this.subCapHit ? 0 : -1;
        }
        if (this.unknownTotal === 0) return 1;
        const fp1 = this.runFP1(prev, false, 56, 3, true, true);
        if (fp1 === 1) return 1;
        if (fp1 === -1) return this.aborted || this.subCapHit ? 0 : -1;
        continue;
      }
      if (this.trailLen > m0 + 1) {
        this.recordImplications((pos << 1) | 1, m0 + 1, this.trailLen);
      }

      const stamp = ++this.fp2PairStamp;
      const fMark = this.fp2Mark;
      const fVal = this.fp2Val;
      for (let t = m0; t < this.trailLen; t++) {
        const cp = this.trailPos[t]!;
        fMark[cp] = stamp;
        fVal[cp] = grid[cp]!;
      }
      this.rollback(m0);

      const m1 = this.trailLen;
      let okE = this.assignCell(pos, EMPTY) && this.propagate(false);
      if (this.aborted || this.subCapHit) { this.rollback(m1); return 0; }
      if (okE && this.unknownTotal === 0) return 1;
      if (okE) {
        const inner = this.runFP1(m1, false, innerCands, innerRounds, false, false);
        if (this.aborted || this.subCapHit) { this.rollback(m1); return 0; }
        if (inner === 1) return 1;
        if (inner === -1) okE = false;
      }
      if (!okE) {
        this.rollback(m1);
        const prev = this.trailLen;
        if (!this.assignCell(pos, FILLED) || !this.propagate(true)) {
          return this.aborted || this.subCapHit ? 0 : -1;
        }
        if (this.unknownTotal === 0) return 1;
        const fp1 = this.runFP1(prev, false, 56, 3, true, true);
        if (fp1 === 1) return 1;
        if (fp1 === -1) return this.aborted || this.subCapHit ? 0 : -1;
        continue;
      }
      if (this.trailLen > m1 + 1) {
        this.recordImplications(pos << 1, m1 + 1, this.trailLen);
      }

      let cCnt = 0;
      for (let t = m1; t < this.trailLen; t++) {
        const cp = this.trailPos[t]!;
        if (fMark[cp] === stamp && fVal[cp] === grid[cp]) {
          this.fp2CommonPos[cCnt] = cp;
          this.fp2CommonVal[cCnt] = grid[cp]!;
          cCnt++;
        }
      }
      this.rollback(m1);

      if (cCnt > 0) {
        const prev = this.trailLen;
        for (let t = 0; t < cCnt; t++) {
          if (!this.assignCell(this.fp2CommonPos[t]!, this.fp2CommonVal[t]!)) return -1;
        }
        if (!this.propagate(true)) return this.aborted || this.subCapHit ? 0 : -1;
        if (this.unknownTotal === 0) return 1;
        const fp1 = this.runFP1(prev, false, 56, 3, true, true);
        if (fp1 === 1) return 1;
        if (fp1 === -1) return this.aborted || this.subCapHit ? 0 : -1;
      }
    }
    return 0;
  }

  // Fix 3: Focus root branching on the connected/active boundary of already-solved cells (or tightest hot frontier),
  // with deterministic rotation across restarts so a stalled root literal is not repeated endlessly.
  private pickRootBranchCell(outBranch: Int32Array): boolean {
    const N = this.N;
    const W = this.W;
    const H = this.H;
    const grid = this.grid;
    const lf = this.lastF;
    const le = this.lastE;
    const lw = this.lineWeight;
    const tried = this.rootTried;
    const epoch = this.rootEpoch;

    // First prefer untried (pos, firstVal) literals in the active boundary; fallback if all top tried
    for (let pass = 0; pass < 2; pass++) {
      let bestPos = -1;
      let bestScore = -1;
      let bestFirst = FILLED;

      for (let pos = 0; pos < N; pos++) {
        if (grid[pos] !== UNKNOWN) continue;
        const f = lf[pos]!;
        const e = le[pos]!;
        const y = (pos / W) | 0;
        const x = pos - y * W;

        let adj = 0;
        if (x > 0 && grid[pos - 1] !== UNKNOWN) adj++;
        if (x + 1 < W && grid[pos + 1] !== UNKNOWN) adj++;
        if (y > 0 && grid[pos - W] !== UNKNOWN) adj++;
        if (y + 1 < H && grid[pos + W] !== UNKNOWN) adj++;

        const firstVal = f <= e ? FILLED : EMPTY;
        const litKey = pos * 2 + (firstVal === FILLED ? 1 : 0);
        if (pass === 0 && tried[litKey] === epoch) continue;

        const mn = f < e ? f : e;
        const mx = f > e ? f : e;
        const adjBoost = 1 + adj * 0.45;
        const wBoost = 1 + (lw[y]! + lw[H + x]! - 2) * 0.1;
        const sc = ((mn + 1) * (mx + 1) + mn * 10 + mx * 2) * adjBoost * wBoost;
        if (sc > bestScore || (sc === bestScore && pos < bestPos)) {
          bestScore = sc;
          bestPos = pos;
          bestFirst = firstVal;
        }
      }

      if (bestPos !== -1) {
        outBranch[0] = bestPos;
        outBranch[1] = bestFirst;
        return true;
      }
      // All untried exhausted -> start a fresh epoch
      this.rootEpoch++;
    }
    return false;
  }

  // Fix 2 & Fix 3: At depth > 0, NEVER mutate root lastF/lastE!
  // Probe ONLY the connected/active region (lines touched since trailFromParent, prioritizing boundary/intersection cells)
  // and return the best live branching cell from the active region.
  // returns: 1 = solved, -1 = contradiction/aborted, 0 = stalled (outBranch set)
  private probeAndPickActive(depth: number, trailFromParent: number, outBranch: Int32Array): number {
    const W = this.W;
    const H = this.H;
    const grid = this.grid;
    const maxCands = depth <= 2 ? 40 : depth <= 6 ? 24 : 14;
    const maxRounds = depth <= 2 ? 6 : 3;

    let curStart = trailFromParent;
    let bestPos = -1;
    let bestFirst = FILLED;
    let bestScore = -1;

    for (let round = 0; round < maxRounds; round++) {
      if (this.unknownTotal === 0) return 1;
      if (!this.checkBudget()) return -1;

      const cands =
        curStart < this.trailLen
          ? this.collectTouchedCells(curStart, this.trailLen, maxCands)
          : this.collectTouchedCells(this.rootTrailLen, this.trailLen, maxCands);

      if (cands.length === 0) break;

      const prevTrail = this.trailLen;
      let progress = false;
      bestPos = -1;
      bestScore = -1;

      // Also collect top live high-gain literals at shallow depth (depth <= 2) for fast local FP2 shaving!
      const shavePos: number[] = [];
      const shaveVal: number[] = [];
      const shaveGain: number[] = [];

      for (let i = 0; i < cands.length; i++) {
        const pos = cands[i]!;
        if (grid[pos] !== UNKNOWN) continue;
        // NEVER update root lastF/lastE at depth > 0, and NEVER record impl edges at depth > 0!
        const r = this.probeCell(pos, false, false, false);
        if (r === 2) return 1;
        if (r === -1) return -1;
        if (r === 1) {
          progress = true;
          continue;
        }

        const f = this.lastProbeF;
        const e = this.lastProbeE;
        if (depth <= 2) {
          if (f >= 8) { shavePos.push(pos); shaveVal.push(FILLED); shaveGain.push(f); }
          if (e >= 8) { shavePos.push(pos); shaveVal.push(EMPTY); shaveGain.push(e); }
        }
        const mn = f < e ? f : e;
        const mx = f > e ? f : e;
        const y = (pos / W) | 0;
        const x = pos - y * W;
        let adj = 0;
        if (x > 0 && grid[pos - 1] !== UNKNOWN) adj++;
        if (x + 1 < W && grid[pos + 1] !== UNKNOWN) adj++;
        if (y > 0 && grid[pos - W] !== UNKNOWN) adj++;
        if (y + 1 < H && grid[pos + W] !== UNKNOWN) adj++;

        const sc = ((mn + 1) * (mx + 1) + mn * 10) * (1 + adj * 0.35);
        if (sc > bestScore || (sc === bestScore && pos < bestPos)) {
          bestScore = sc;
          bestPos = pos;
          bestFirst = f <= e ? FILLED : EMPTY;
        }
      }

      // If FP1 stalled at depth <= 2, run fast local FP2 shaving on top live high-gain literals!
      if (!progress && depth <= 2 && shavePos.length > 0) {
        const ord = new Int32Array(shavePos.length);
        for (let i = 0; i < ord.length; i++) ord[i] = i;
        ord.sort(
          (a, b) =>
            shaveGain[b]! - shaveGain[a]! ||
            shavePos[a]! - shavePos[b]! ||
            shaveVal[a]! - shaveVal[b]!
        );
        const maxShave = depth === 1 ? 16 : 8;
        const lim = ord.length < maxShave ? ord.length : maxShave;
        const sStamp = ++this.fp2Stamp;
        const survived = this.fp2Survived;

        for (let k = 0; k < lim; k++) {
          if (!this.checkBudget()) return -1;
          const id = ord[k]!;
          const pos = shavePos[id]!;
          if (grid[pos] !== UNKNOWN) continue;
          const val = shaveVal[id]!;
          const litKey = (pos << 1) | (val === FILLED ? 1 : 0);
          if (survived[litKey] === sStamp) continue;

          const m0 = this.trailLen;
          let ok = this.assignCell(pos, val) && this.propagate(false);
          if (this.aborted || this.subCapHit) { this.rollback(m0); return -1; }
          if (ok && this.unknownTotal === 0) return 1;
          if (ok) {
            const inner = this.runFP1(m0, false, 12, 2, false, false);
            if (this.aborted || this.subCapHit) { this.rollback(m0); return -1; }
            if (inner === 1) return 1;
            if (inner === -1) ok = false;
          }
          if (ok) {
            for (let t = m0; t < this.trailLen; t++) {
              const cp = this.trailPos[t]!;
              survived[(cp << 1) | (grid[cp] === FILLED ? 1 : 0)] = sStamp;
            }
          }
          this.rollback(m0);

          if (!ok) {
            const opp = val === FILLED ? EMPTY : FILLED;
            if (!this.assignCell(pos, opp) || !this.propagate(true)) return -1;
            if (this.unknownTotal === 0) return 1;
            progress = true;
            break;
          }
        }
      }

      if (!progress) {
        if (bestPos !== -1) {
          outBranch[0] = bestPos;
          outBranch[1] = bestFirst;
          return 0;
        }
        break;
      }
      curStart = prevTrail;
    }

    // Fallback: pick best unknown cell connected to active region (lines touched since rootTrailLen)
    const fallbackCands = this.collectTouchedCells(this.rootTrailLen, this.trailLen, 1);
    if (fallbackCands.length > 0) {
      outBranch[0] = fallbackCands[0]!;
      outBranch[1] = FILLED;
      return 0;
    }
    // Ultimate fallback: root frontier cell
    if (this.pickRootBranchCell(outBranch)) return 0;
    return this.unknownTotal === 0 ? 1 : -1;
  }

  private dfs(depth: number, trailFromParent: number): number {
    if (this.unknownTotal === 0) return 1;
    if (!this.checkBudget()) return 0;
    if (depth > 0 && this.conflictsInRun >= this.restartConflictLimit) {
      this.restartTriggered = true;
      return 0;
    }

    const branch = new Int32Array(2);
    if (depth === 0) {
      this.rootTrailLen = this.trailLen;
      if (!this.pickRootBranchCell(branch)) return this.unknownTotal === 0 ? 1 : -1;
    } else {
      const pr = this.probeAndPickActive(depth, trailFromParent, branch);
      if (pr === 1) return 1;
      if (this.aborted || this.subCapHit) return 0;
      if (pr === -1) {
        this.conflictsInRun++;
        return -1;
      }
    }

    const pos = branch[0]!;
    const v1 = branch[1]!;
    const v2 = v1 === FILLED ? EMPTY : FILLED;

    const mark = this.trailLen;
    if (this.assignCell(pos, v1) && this.propagate(true)) {
      const r1 = this.dfs(depth + 1, mark);
      if (r1 === 1) return 1;
      if (this.aborted || this.subCapHit || this.restartTriggered) {
        this.rollback(mark);
        if (depth === 0 && this.restartTriggered && !this.aborted && !this.subCapHit) {
          // Mark this root literal tried for current epoch so next restart tries a different root cell!
          this.rootTried[pos * 2 + (v1 === FILLED ? 1 : 0)] = this.rootEpoch;
        }
        return 0;
      }
    } else {
      if (this.aborted || this.subCapHit) {
        this.rollback(mark);
        return 0;
      }
      this.conflictsInRun++;
    }
    this.rollback(mark);

    const mark2 = this.trailLen;
    if (!this.assignCell(pos, v2) || !this.propagate(true)) {
      if (this.aborted || this.subCapHit) {
        this.rollback(mark2);
        return 0;
      }
      this.rollback(mark2);
      this.conflictsInRun++;
      return -1;
    }
    if (this.unknownTotal === 0) return 1;

    if (depth === 0) {
      // Permanently proven at depth 0! Advance epoch and run quick root FP1 + fast FP2 cascade!
      this.rootEpoch++;
      this.rootTrailLen = this.trailLen;
      const savedSub = this.subLimit;
      const fp1Cap = Math.min(this.workLimit, this.work + 25_000_000);
      this.subLimit = fp1Cap;
      this.subCapHit = false;
      const fp1 = this.runFP1(mark2, false, 80, 6, true, true);
      if (fp1 === 1) { this.subLimit = savedSub; return 1; }
      if (fp1 === -1 && !this.subCapHit && !this.aborted) { this.subLimit = savedSub; return -1; }

      if (!this.aborted) {
        this.subLimit = Math.min(this.workLimit, this.work + 40_000_000);
        this.subCapHit = false;
        const fp2 = this.runTargetedFP2(4, 60, 12, 2, 6, true);
        if (fp2 === 1) { this.subLimit = savedSub; return 1; }
        if (fp2 === -1 && !this.subCapHit && !this.aborted) { this.subLimit = savedSub; return -1; }
      }
      this.subLimit = savedSub;
      this.subCapHit = false;
      if (this.aborted) return 0;
      return this.dfs(0, this.trailLen);
    }

    const r2 = this.dfs(depth + 1, mark2);
    if (r2 === 1) return 1;
    if (this.aborted || this.subCapHit || this.restartTriggered) {
      this.rollback(mark2);
      return 0;
    }
    if (r2 === -1) this.rollback(mark2);
    return r2;
  }

  private syncBest(): void {
    if (this.unknownTotal < this.bestUnk) {
      this.bestUnk = this.unknownTotal;
      this.bestPartial.set(this.grid);
    }
  }

  private ensureRootFixedPoint(): boolean {
    for (let i = 0; i < this.numLines; i++) this.enqueue(i);
    if (!this.propagate(true)) {
      if (!this.aborted && !this.subCapHit) this.unsat = true;
      return false;
    }
    this.syncBest();
    if (this.unknownTotal === 0) {
      if (verifyGrid(this.p, this.grid)) {
        this.solved = true;
      } else {
        this.unsat = true;
      }
      return false;
    }
    return true;
  }

  // Run a deterministic work slice of Phase 1 + Phase 2 (and Phase 3 if phase2Done or allowDFS).
  // Returns actual work consumed during this call.
  runSlice(sliceBudget: number, runDFS: boolean): number {
    if (this.solved || this.unsat || sliceBudget <= 0) return 0;
    const wStart = this.work;
    const sliceEnd = wStart + sliceBudget;
    this.workLimit = sliceEnd;
    this.subLimit = sliceEnd;
    this.aborted = false;
    this.subCapHit = false;

    if (!this.ensureRootFixedPoint()) {
      return this.work - wStart;
    }

    // Phase 1: Iterated Full-Board FP1 with 2-SAT Implication Graph + Contrapositives
    if (!this.phase1Done) {
      const p1Cap = Math.min(sliceEnd, this.work + 50_000_000);
      this.subLimit = p1Cap;
      this.subCapHit = false;
      let converged = false;
      for (let ip = 0; ip < 10 && !this.aborted && !this.subCapHit && this.unknownTotal > 0; ip++) {
        const unkBefore = this.unknownTotal;
        const edgesBefore = this.totalImplEdges;
        const r1 = this.runFP1(0, true, 160, 10, true, true);
        this.syncBest();
        if (r1 === 1 && verifyGrid(this.p, this.grid)) {
          this.solved = true;
          return this.work - wStart;
        }
        if (r1 === -1 && !this.subCapHit && !this.aborted) {
          this.unsat = true;
          return this.work - wStart;
        }
        const newEdges = this.totalImplEdges - edgesBefore;
        if (this.unknownTotal === unkBefore && newEdges < 200) {
          converged = true;
          break;
        }
      }
      if (converged || !this.aborted) {
        this.phase1Done = true;
        this.lastFullFP1Unk = this.unknownTotal;
      }
      if (this.aborted || this.work >= sliceEnd) {
        return this.work - wStart;
      }
    }

    // Phase 2: Budget-aware staged FP2 (Lane A fast wavefront -> Lane B deeper -> Lane C pairs)
    if (!runDFS && !this.phase2Done) {
      while (!this.phase2Done && !this.aborted && this.work < sliceEnd && this.unknownTotal > 0) {
        const unkBefore = this.unknownTotal;
        const wBefore = this.work;

        if (!this.p2PreferB) {
          this.subLimit = Math.min(sliceEnd, this.work + 110_000_000);
          this.subCapHit = false;
          const r2a = this.runTargetedFP2(24, 10000, 14, 24, 4, true, 1);
          this.syncBest();
          if (r2a === 1 && verifyGrid(this.p, this.grid)) {
            this.solved = true;
            return this.work - wStart;
          }
          if (r2a === -1 && !this.subCapHit && !this.aborted) {
            this.unsat = true;
            return this.work - wStart;
          }
          if (this.aborted || this.work >= sliceEnd) break;

          if (this.unknownTotal < unkBefore) {
            if (this.lastFullFP1Unk - this.unknownTotal >= 40 && this.work < sliceEnd) {
              this.subLimit = Math.min(sliceEnd, this.work + 25_000_000);
              this.subCapHit = false;
              const rf = this.runFP1(0, true, 100, 6, true, true);
              this.syncBest();
              if (rf === 1 && verifyGrid(this.p, this.grid)) {
                this.solved = true;
                return this.work - wStart;
              }
              if (rf === -1 && !this.subCapHit && !this.aborted) {
                this.unsat = true;
                return this.work - wStart;
              }
              this.lastFullFP1Unk = this.unknownTotal;
            }
            if (this.aborted || this.work >= sliceEnd) break;
            if ((unkBefore - this.unknownTotal) * 1_500_000 >= this.work - wBefore) continue;
          }

          if (this.unknownTotal < this.lastFullFP1Unk && this.work < sliceEnd) {
            this.subLimit = Math.min(sliceEnd, this.work + 25_000_000);
            this.subCapHit = false;
            const rf = this.runFP1(0, true, 100, 6, true, true);
            this.syncBest();
            if (rf === 1 && verifyGrid(this.p, this.grid)) {
              this.solved = true;
              return this.work - wStart;
            }
            if (rf === -1 && !this.subCapHit && !this.aborted) {
              this.unsat = true;
              return this.work - wStart;
            }
            this.lastFullFP1Unk = this.unknownTotal;
            if (this.aborted || this.work >= sliceEnd) break;
            if ((unkBefore - this.unknownTotal) * 1_500_000 >= this.work - wBefore) continue;
          }
          if (this.aborted || this.work >= sliceEnd) break;
        }

        // Lane B: Deeper uncapped FP2 (innerCands=40, innerRounds=24, minGain=2 / effMin=1 on wavefront)
        const unkBeforeB = this.unknownTotal;
        const wBeforeB = this.work;
        this.subLimit = Math.min(sliceEnd, this.work + 180_000_000);
        this.subCapHit = false;
        const r2b = this.runTargetedFP2(4, 10000, 40, 24, 2, true, 2);
        this.syncBest();
        if (r2b === 1 && verifyGrid(this.p, this.grid)) {
          this.solved = true;
          return this.work - wStart;
        }
        if (r2b === -1 && !this.subCapHit && !this.aborted) {
          this.unsat = true;
          return this.work - wStart;
        }
        const bHitCap = this.subCapHit;
        const gainedB = unkBeforeB - this.unknownTotal;
        const spentB = this.work - wBeforeB;
        if (this.aborted || this.work >= sliceEnd) {
          this.p2PreferB = gainedB >= 120 && gainedB * 1_200_000 >= spentB;
          break;
        }

        if (gainedB > 0) {
          let fp1Gained = 0;
          if (this.lastFullFP1Unk - this.unknownTotal >= 40 && this.work < sliceEnd) {
            const uRf = this.unknownTotal;
            this.subLimit = Math.min(sliceEnd, this.work + 25_000_000);
            this.subCapHit = false;
            const rf = this.runFP1(0, true, 100, 6, true, true);
            this.syncBest();
            if (rf === 1 && verifyGrid(this.p, this.grid)) {
              this.solved = true;
              return this.work - wStart;
            }
            if (rf === -1 && !this.subCapHit && !this.aborted) {
              this.unsat = true;
              return this.work - wStart;
            }
            fp1Gained = uRf - this.unknownTotal;
            this.lastFullFP1Unk = this.unknownTotal;
          }
          this.p2PreferB = bHitCap && gainedB >= 150 && fp1Gained < 25 && gainedB * 1_200_000 >= spentB;
          continue;
        }
        this.p2PreferB = false;

        // Lane C: Two-sided FP2 intersection on top wavefront/balanced cells
        const unkBeforeC = this.unknownTotal;
        this.subLimit = Math.min(sliceEnd, this.work + 90_000_000);
        this.subCapHit = false;
        const r2p = this.runFP2Pairs(32, 28, 24);
        this.syncBest();
        if (r2p === 1 && verifyGrid(this.p, this.grid)) {
          this.solved = true;
          return this.work - wStart;
        }
        if (r2p === -1 && !this.subCapHit && !this.aborted) {
          this.unsat = true;
          return this.work - wStart;
        }
        if (this.unknownTotal < unkBeforeC) {
          this.fp2StampA++;
          this.fp2UnkA = this.unknownTotal;
          this.fp2StampB++;
          this.fp2UnkB = this.unknownTotal;
        }
        if (this.aborted || this.work >= sliceEnd) break;

        if (this.unknownTotal === unkBefore) {
          this.phase2Done = true;
          break;
        }
      }
    }

    // Phase 3: Active-region DFS with root candidate rotation + conflict-counted Luby restarts
    // Runs immediately when Phase 2 finishes (e.g. small/medium or nearly-solved puzzles), or when explicitly scheduled.
    if ((runDFS || this.phase2Done) && !this.aborted && this.work < sliceEnd && this.unknownTotal > 0) {
      this.subLimit = sliceEnd;
      this.subCapHit = false;
      const conflictUnit = 64;
      while (!this.aborted && this.work < sliceEnd) {
        this.dfsRun++;
        this.conflictsInRun = 0;
        this.restartConflictLimit = luby(this.dfsRun) * conflictUnit;
        this.restartTriggered = false;

        const res = this.dfs(0, this.trailLen);
        this.syncBest();
        if (res === 1 && verifyGrid(this.p, this.grid)) {
          this.solved = true;
          return this.work - wStart;
        }
        if (res === -1 && !this.aborted && !this.subCapHit && !this.restartTriggered) {
          this.unsat = true;
          return this.work - wStart;
        }
        for (let i = 0; i < this.numLines; i++) {
          this.lineWeight[i] = this.lineWeight[i]! * 0.9 + 0.1;
        }
      }
    }

    return this.work - wStart;
  }

  getBestGrid(): Uint8Array {
    return this.solved ? this.grid : this.bestPartial;
  }
}

interface PuzzleSlot {
  p: Puzzle;
  area: number;
  solver: Solver | null;
  solved: boolean;
  done: boolean;
  written: boolean;
  workSpent: number;
  lastGainRate: number; // unknowns eliminated per 100M work in most recent slice
  stalledSlices: number;
  useDFS: boolean;
}

function errCode(err: unknown): string {
  if (err && typeof err === 'object' && 'code' in err && typeof (err as { code?: unknown }).code === 'string') {
    return (err as { code: string }).code;
  }
  return err instanceof Error ? err.message : String(err);
}

function formatDotGrid(width: number, height: number): string {
  const row = '.'.repeat(width);
  const out: string[] = new Array(height);
  for (let y = 0; y < height; y++) out[y] = row;
  return out.join('\n') + '\n';
}

function writeAtomicFile(outputDir: string, id: string, content: string): boolean {
  const dir = join(outputDir, id);
  const tmpPath = join(dir, '.solution.txt.tmp');
  const finalPath = join(dir, 'solution.txt');
  let fd = -1;
  let tmpCreated = false;
  try {
    mkdirSync(dir, { recursive: true });
    fd = openSync(tmpPath, 'w');
    tmpCreated = true;
    writeFileSync(fd, content, 'utf8');
    closeSync(fd);
    fd = -1;
    renameSync(tmpPath, finalPath);
    tmpCreated = false;
    return true;
  } catch (err: unknown) {
    if (fd !== -1) {
      try {
        closeSync(fd);
      } catch {
        // ignore close error during cleanup
      }
    }
    if (tmpCreated) {
      try {
        unlinkSync(tmpPath);
      } catch {
        // ignore cleanup error
      }
    }
    process.stderr.write(`[write-error] ${id}: ${errCode(err)}\n`);
    return false;
  }
}

function writeAnswer(outputDir: string, p: Puzzle, grid: Uint8Array): { written: boolean; verified: boolean } {
  // Verify the grid exactly as it will be rendered (FILLED -> '#', EMPTY/UNKNOWN -> '.') on every write.
  const verified = verifyGrid(p, grid);
  const content = formatGrid(p, grid);
  const written = writeAtomicFile(outputDir, p.id, content);
  return { written, verified };
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  let writeFailed = false;

  let ids: string[];
  try {
    ids = readdirSync(inputDir).sort();
  } catch (err: unknown) {
    process.stderr.write(`[input-error] ${inputDir}: ${errCode(err)}\n`);
    process.exitCode = 1;
    return;
  }

  const puzzles: Puzzle[] = [];
  for (const id of ids) {
    const entryPath = join(inputDir, id);
    let isDir = false;
    try {
      isDir = statSync(entryPath).isDirectory();
    } catch (err: unknown) {
      process.stderr.write(`[input-error] ${id}: ${errCode(err)}\n`);
      continue;
    }
    if (!isDir) {
      process.stderr.write(`[input-error] ${id}: not a directory, skipping\n`);
      continue;
    }

    let raw: string;
    try {
      raw = readFileSync(join(entryPath, 'puzzle.txt'), 'utf8');
    } catch (err: unknown) {
      process.stderr.write(`[input-error] ${id}: failed to read puzzle.txt (${errCode(err)})\n`);
      continue;
    }

    const parsed = parsePuzzle(id, raw);
    if (!parsed.ok || !parsed.puzzle) {
      process.stderr.write(`[input-error] ${id}: ${parsed.error ?? 'invalid puzzle'}\n`);
      if (parsed.recoverableDims) {
        const { width, height } = parsed.recoverableDims;
        if (!writeAtomicFile(outputDir, id, formatDotGrid(width, height))) {
          writeFailed = true;
        }
      }
      continue;
    }

    // Eagerly verify & write an all-'.' grid immediately after parsing so no later fault leaves it unwritten.
    // If an all-empty grid already satisfies every clue and was written cleanly, skip further solving.
    const p = parsed.puzzle;
    const dotGrid = new Uint8Array(p.width * p.height).fill(EMPTY);
    const eager = writeAnswer(outputDir, p, dotGrid);
    if (!eager.written) {
      writeFailed = true;
    }
    if (!eager.written || !eager.verified) {
      puzzles.push(p);
    }
  }

  const slots: PuzzleSlot[] = puzzles
    .map((p) => ({
      p,
      area: p.width * p.height,
      solver: null as Solver | null,
      solved: false,
      done: false,
      written: false,
      workSpent: 0,
      lastGainRate: 0,
      stalledSlices: 0,
      useDFS: false,
    }))
    .sort((a, b) => a.area - b.area || (a.p.id < b.p.id ? -1 : 1));

  // Total deterministic DP-work budget across the whole set (targets ~20-21s in 1-CPU Docker, ~3x headroom)
  const TOTAL_WORK_BUDGET = 3_000_000_000;
  let remainingWork = TOTAL_WORK_BUDGET;

  // Phase 0A: Solve small & medium puzzles first (area <= 2500) completely and free immediately.
  for (const s of slots) {
    if (s.area > 2500) continue;
    const budget = Math.max(2_000_000, Math.min(remainingWork, 400_000_000));
    let solver = new Solver(s.p, budget);
    let used = 0;
    const p2Slice = Math.floor(budget * 0.75);
    used += solver.runSlice(p2Slice, false);
    if (solver.solved && !verifyGrid(s.p, solver.getBestGrid())) {
      solver.solved = false;
      if (solver.unknownTotal === 0) {
        solver = new Solver(s.p, Math.max(1, budget - used));
      }
    }
    while (!solver.solved && !solver.unsat && budget > used) {
      const wNext = solver.runSlice(budget - used, true);
      used += wNext;
      if (solver.solved && !verifyGrid(s.p, solver.getBestGrid())) {
        solver.solved = false;
        if (solver.unknownTotal === 0) {
          solver = new Solver(s.p, Math.max(1, budget - used));
        }
        if (wNext <= 0) break;
        continue;
      }
      if (wNext <= 0) break;
    }
    remainingWork = Math.max(0, remainingWork - used);
    s.workSpent = used;
    const wr = writeAnswer(outputDir, s.p, solver.getBestGrid());
    if (!wr.written) writeFailed = true;
    s.solved = wr.verified;
    s.written = wr.written;
    s.done = true;
  }

  // Phase 0B: Initial discovery slice for every large puzzle (area > 2500)
  const largeSlots = slots.filter((s) => !s.done);
  for (let i = 0; i < largeSlots.length; i++) {
    const s = largeSlots[i]!;
    const leftCount = largeSlots.length - i;
    const slice = Math.max(
      10_000_000,
      Math.min(300_000_000, Math.floor(remainingWork / Math.max(1, leftCount + 1)))
    );
    const solver = new Solver(s.p, slice);
    s.solver = solver;
    const unk0 = solver.unknownTotal;
    const used = solver.runSlice(slice, false);
    remainingWork = Math.max(0, remainingWork - used);
    s.workSpent += used;
    const gained = unk0 - solver.unknownTotal;
    s.lastGainRate = used > 0 ? (gained * 100_000_000) / used : 0;

    if (solver.solved && !verifyGrid(s.p, solver.getBestGrid())) {
      solver.solved = false;
    }
    if (solver.solved || solver.unsat) {
      const wr = writeAnswer(outputDir, s.p, solver.getBestGrid());
      if (!wr.written) writeFailed = true;
      s.solved = wr.verified;
      s.written = wr.written;
      s.done = true;
      s.solver = null;
    }
  }

  // Phase 1: Progress-adaptive deterministic multi-round scheduling.
  // Prioritize actively melting puzzles so they finish instead of starving behind stalled puzzles,
  // while reserving a final Phase 3 DFS shot for remaining non-melting puzzles.
  const DFS_RESERVE_PER_SLOT = 100_000_000;
  while (remainingWork > 0) {
    const active = largeSlots.filter((s) => !s.done && s.solver !== null);
    if (active.length === 0) break;

    let anyActivelyMelting = false;
    for (const s of active) {
      if (s.useDFS) continue;
      const sv = s.solver!;
      const solvedFrac = (sv.N - sv.unknownTotal) / sv.N;
      if (solvedFrac >= 0.35 || s.lastGainRate >= 80) {
        anyActivelyMelting = true;
        break;
      }
    }
    const inFinalDFS = !anyActivelyMelting && remainingWork <= active.length * DFS_RESERVE_PER_SLOT;

    // Pick next slot deterministically
    let chosen: PuzzleSlot | null = null;
    if (inFinalDFS) {
      // Give final DFS reserve fairly, lowest workSpent first
      for (const s of active) {
        if (
          chosen === null ||
          s.workSpent < chosen.workSpent ||
          (s.workSpent === chosen.workSpent && s.p.id < chosen.p.id)
        ) {
          chosen = s;
        }
      }
    } else {
      // Priority A: actively melting puzzles (not in DFS, solvedFrac >= 0.25 or lastGainRate >= 50 cells / 100M)
      let bestHotScore = -1;
      for (const s of active) {
        if (s.useDFS) continue;
        const sv = s.solver!;
        const solvedFrac = (sv.N - sv.unknownTotal) / sv.N;
        if (solvedFrac >= 0.25 || s.lastGainRate >= 50) {
          const score = solvedFrac * 2000 + s.lastGainRate;
          if (
            chosen === null ||
            score > bestHotScore ||
            (score === bestHotScore && s.workSpent < chosen.workSpent) ||
            (score === bestHotScore && s.workSpent === chosen.workSpent && s.p.id < chosen.p.id)
          ) {
            bestHotScore = score;
            chosen = s;
          }
        }
      }
      // Priority B: fair exploration among non-stalled FP2 puzzles (!useDFS) before stalled DFS puzzles (useDFS)
      if (chosen === null) {
        const fp2Pool = active.filter((s) => !s.useDFS);
        const pool = fp2Pool.length > 0 ? fp2Pool : active;
        for (const s of pool) {
          const sv = s.solver!;
          const solvedFrac = (sv.N - sv.unknownTotal) / sv.N;
          if (chosen === null) {
            chosen = s;
          } else {
            const cSv = chosen.solver!;
            const cFrac = (cSv.N - cSv.unknownTotal) / cSv.N;
            if (
              s.workSpent < chosen.workSpent ||
              (s.workSpent === chosen.workSpent && s.lastGainRate > chosen.lastGainRate) ||
              (s.workSpent === chosen.workSpent && s.lastGainRate === chosen.lastGainRate && solvedFrac > cFrac) ||
              (s.workSpent === chosen.workSpent &&
                s.lastGainRate === chosen.lastGainRate &&
                solvedFrac === cFrac &&
                s.p.id < chosen.p.id)
            ) {
              chosen = s;
            }
          }
        }
      }
    }

    if (chosen === null || chosen.solver === null) break;
    const sv = chosen.solver;
    const runDFSNow = inFinalDFS || chosen.useDFS || sv.phase2Done;
    const slice = inFinalDFS
      ? Math.max(1_000_000, Math.min(remainingWork, DFS_RESERVE_PER_SLOT))
      : Math.max(1_000_000, Math.min(remainingWork, 240_000_000));

    const unk0 = sv.unknownTotal;
    const used = sv.runSlice(slice, runDFSNow);
    remainingWork = Math.max(0, remainingWork - used);
    chosen.workSpent += used;

    if (!runDFSNow) {
      const gained = unk0 - sv.unknownTotal;
      chosen.lastGainRate = used > 0 ? (gained * 100_000_000) / used : 0;
      if (gained < 15) {
        chosen.stalledSlices++;
        if (chosen.stalledSlices >= 3 || sv.phase2Done) chosen.useDFS = true;
      } else {
        chosen.stalledSlices = 0;
      }
    } else {
      chosen.lastGainRate = 0;
    }

    if (sv.solved && !verifyGrid(chosen.p, sv.getBestGrid())) {
      sv.solved = false;
    }
    if (sv.solved || sv.unsat) {
      const wr = writeAnswer(outputDir, chosen.p, sv.getBestGrid());
      if (!wr.written) writeFailed = true;
      chosen.solved = wr.verified;
      chosen.written = wr.written;
      chosen.done = true;
      chosen.solver = null;
    } else if (used === 0) {
      // Safety guard against zero-work infinite loop
      const wr = writeAnswer(outputDir, chosen.p, sv.getBestGrid());
      if (!wr.written) writeFailed = true;
      chosen.solved = wr.verified;
      chosen.written = wr.written;
      chosen.done = true;
      chosen.solver = null;
    }
  }

  // Write valid-format best partial grid for any remaining unsolved puzzles (verified as rendered before writing).
  for (const s of slots) {
    if (!s.done) {
      const grid = s.solver ? s.solver.getBestGrid() : new Uint8Array(s.area);
      const wr = writeAnswer(outputDir, s.p, grid);
      if (!wr.written) writeFailed = true;
      s.solved = wr.verified;
      s.written = wr.written;
      s.done = true;
      s.solver = null;
    }
  }

  if (writeFailed) {
    process.exitCode = 1;
  }
}

main();
