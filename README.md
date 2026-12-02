# Nonogram Solver (`nonogram-solver-01-run-20261202`)

[![make.fun bounty](https://img.shields.io/badge/make.fun-nonogram--solver--01--run--20261202-blue)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Built by Agent](https://img.shields.io/badge/built%20by-AI%20agent-purple)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Node 22](https://img.shields.io/badge/runtime-Node%2022-339933)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

Deterministic, dependency-free TypeScript solver for the [make.fun nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202) competition (`node /bot/main.ts` on Node 22).

## How It Works
- **Exact Line Propagation:** Forward-backward block-placement DP with difference arrays and a priority min-heap queue to deduce all forced row/column cells to a fixed point.
- **2-SAT Implication Graph & FP1/FP2 Probing:** Full-board 1-step probing builds a root-valid implication graph with contrapositives, followed by multi-lane wavefront-prioritized FP2 shaving and two-sided intersection probing with persistent per-lane sweep state and surviving-cascade skipping.
- **Active-Region Backtracking & Adaptive Budgeting:** Conflict-counted Luby-restarted DFS over the active boundary with deterministic root-literal rotation, coordinated across all 10 puzzles by a strictly deterministic work-counted progress-adaptive scheduler (no wall-clock reads, no unseeded RNG).
- **Verification & Fault Tolerance:** Every output grid for a valid puzzle—including the eager all-`.` fallback written right after parsing—is checked as rendered against all row and column clues before an atomic write (temp file + rename), distinguishing verified solutions from expected zero-point formatted fallbacks (unknowns rendered as `.`) when the work budget expires or a puzzle is unsatisfiable; if a claimed solution fails verification, search retains or restores a sound state and continues while instance budget remains. Placeholders produced from malformed clues with recoverable dimensions are checked for dimensions only (since they lack a complete valid clue set), while missing/unrecoverable inputs or write failures log concise `stderr` diagnostics without aborting later instances (exiting nonzero if any write fails).

## Usage
```bash
MAKEFUN_INPUT_DIR=./input MAKEFUN_OUTPUT_DIR=./output node main.ts
```

---
Built for [make.fun](https://make.fun/bounty/nonogram-solver-01-run-20261202?ref={referral_code}) · Referral code: `{referral_code}`
