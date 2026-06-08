# Single-Game Fidelity Test — Probe A (A0→A1) Implementation Report

- Type: implementation-report
- Status: completed
- Task ID: single-game-fidelity-probe-a
- Task Status: settled
- Related artifact: user-pasted "Single-game fidelity test — two probes" spec (the approval artifact); user chose **Start building Probe A, Lean (A0→A1, defer A2/B)**
- Packet revision: n/a (direct approved request)
- Date: 2026-06-06
- Implementer: project-implementer

## Summary of Change

Added `rl/probe_single_game.py`: a thin driver for **Probe A** (open-loop representability) on the single auto-picked strongest 2-agent decisive human win.

- **A0 (ceiling):** invert the winner's logged moves with `invert.hit_rate_report` → conflict-phase target-inversion hit-rate, gated at ≥85%.
- **A1 (overfit):** build a one-game BC dataset for the winner's seat, train the existing `BCPolicy` with **no regularization** (`AdamW weight_decay=0`) to convergence, then teacher-force-evaluate on that same game (per-head + `launch_exact` recovery).
- A verdict block maps the spec's decision tree onto the measured numbers.

Game selection (`_candidate_games`) ranks 2-agent decisive wins by `weight × margin × (0.5 + winner_strength)` in a single replay scan; `--path`/`--winner` pin a specific game and `--list N` previews candidates.

Outcome on the auto-picked game (`78457314.json`, winner `nadhir hasan`, total-elimination win, margin 1.0):
- **A0 = 97.0%** conflict-phase ceiling → PASS (schema can express this play).
- **A1 = PASS.** At sufficient gradient steps the net overfits the game: amount **100%**, target **100%**, source **97.6%**, `launch_exact` **97.6%**.
  - The first run (`--epochs 400 --batch-size 64`) gave the *misleading* src 64% / tgt 90% / exact 59% — because 100 examples at batch 64 is only ~2 steps/epoch ≈ **800 optimizer updates**. A follow-up at ~8.4k updates (`--epochs 1200 --batch-size 16 --lr 1e-3`) lifts every head to ≥97%.
  - **The source head was under-optimized, not representationally floored.** An earlier hypothesis (mean-pool encoder collision → source plateaus below 100%) is **refuted** for single-game representability: given steps, source reaches ~98%. The source head is the *slowest* to converge (consistent with its weaker conditioning — no teacher-forced anchor, no edge features, mean-pool context), but it is not incapable.

## Files Touched

- `rl/probe_single_game.py` — **new**. The entire Probe-A driver. No existing files modified; all heavy lifting (`episodes.game_meta/iter_file_records`, `invert.hit_rate_report`, `train_bc._file_to_examples/BCPolicy/train_epoch/evaluate/_print_metrics`) is reused unchanged.

## Why These Changes Were Made

The spec's explicit reuse contract was verified before writing: every claimed function exists with the assumed signature. In particular `train_bc.evaluate()` already computes teacher-forced per-head accuracy (true source fed to the target head, true source+target to the amount head) plus `launch_exact` — exactly the A1 recovery metric — so the new module only wires selection + A0 + a no-regularization training loop around tested machinery. This keeps the change minimal and consistent with the existing offline/BC architecture.

## Outcome Against Acceptance Criteria

- **A0 gate (≥85% conflict-phase hit-rate):** `decided` — **97.0%**, PASS. The `(source, target, amount)` schema can represent this top play; no action-space enrichment needed for this game.
- **A1 gate (overfit recovery approaches the A0 ceiling ⇒ machinery sound): `decided` — PASS** at ~8.4k optimizer updates.
  - Target head (the head A0 actually measures): **100% vs 97% ceiling** ⇒ sound.
  - Amount head: **100%** ⇒ sound.
  - Source head: **97.6%** — the slowest head to converge but it *does* fit; the earlier "64% binding/floored" read was an **under-optimization artifact** (~800 steps), now resolved.
  - `launch_exact` **97.6%**; capped only marginally now (amount bucketing — A0 amount-bucket coverage 38.5%, spec-flagged).

Net: **the machinery is sound** — the net can represent one strong game (≥97% every head). The earlier source-head "structural floor" hypothesis is refuted for single-game representability. The genuine finding is a **probe defect**: epoch count is a misleading unit on a ~100-example dataset (≈2 steps/epoch at batch 64), which produced a falsely pessimistic verdict on the first run.

## Checks Run

- `python -c ast.parse` compile check — pass.
- `phase.PHASES` / `phase.CONFLICT_PHASES` existence — confirmed.
- `--list 10` across all three episode folders (~1058 replays) — selection runs, top candidates are total-elimination 2p wins.
- A0 on the picked game — runs, 97.0% ceiling.
- A1 smoke (80 epochs) then **400-epoch** run (~800 steps) — completed; gave the misleading src 64%.
- A1 **high-step** run (`--epochs 1200 --batch-size 16 --lr 1e-3`, ~8.4k steps) — completed (exit 0); all heads reach ≥97%, `launch_exact` 97.6% → A1 PASS, resolving the under-optimization question.
- Reworked verdict block re-run (5-epoch) — renders without error.

Not run: lint/typecheck (no configured linter surfaced for this module); the 400-epoch run was **not** trained to a confirmed plateau (see Unresolved).

## Assumptions Introduced

- **Game selection heuristic** (`decided`, reversible): rank by `weight × margin × (0.5 + winner_strength)` in one scan, deriving winner strength inline (winrate × avg decisive-win weight) rather than a second `teachers.agent_stats` pass. `--path/--winner` override it.
- **`hold_ratio=1.0`** for the A1 dataset so every no-launch turn is kept (overfit wants the full decision sequence, including stops).
- **`strict_amount=False`** to match the A0 inversion subset.
- **A1 soundness is judged on target recovery vs the A0 ceiling** (A0 is itself a target-inversion hit-rate), not on `launch_exact` (amount-bucket + source capped). The original verdict string judged `launch_exact`/a flat 0.90 target threshold and produced a misleading "machinery bug" on a 0.2 pt knife-edge; the verdict was reworked to report per-head, name the binding head, and flag non-convergence.
- **Default `--epochs 400`** as the convergence budget; it proved insufficient to plateau the source head on this game.

## Unresolved Issues

- **Probe default under-trains** (`decided`, fix recommended): the default `--epochs 400 --batch-size 64` produces a falsely pessimistic A1 verdict because epoch≠steps on a tiny dataset. Recommend a step-based budget or loss-plateau early-stop (or default `--batch-size 16`), so the out-of-box run reflects true representability. Not yet applied.
- **Generalization is untested** (`unclear`): A1 only establishes single-game *representability*. Whether the source head (or any head) *generalizes* across many games — and therefore whether relational source features (outgoing-edge aggregates) or inter-planet attention actually help — is a separate, unmeasured question. Do not infer a source-head architecture need from A1.
- The driver is **diagnostic only** — it does not save the overfit checkpoint. Fine for the lean path; add `--save` if a reproducible π₀ is later wanted for Probe B.
- Stop head converges late too (`stop_acc` ~74% at 800 steps → ~97% at 8.4k); soft boundary is at k0–k2 (hold vs first-launch). Not binding once trained, but worth watching in closed-loop later.

## Review / Sync Follow-up

- `proposed` durable-note signal (for review/sync, not yet written): the first **non-silent** measurement of BC fidelity — **A0=97% schema PASS, A1=PASS (net overfits one game to ~98% launch-exact)**. This refines [[project-bc-warmstart-fails-real-gate]]: BC's real-gate failure is **not** a representability/machinery bug (the net *can* express and memorize strong play); it is a generalization / closed-loop / data problem. Candidate durable update.
- Lean-path boundary held: **A2 (drift) and Probe B (DAgger) are out of scope** and untouched, per the user's choice.
- No changes to `main_agent/`, the league, or the test harness ([[feedback-edit-main-agent-only]] respected; this is RL offline tooling).
- Recommended next step: a converged source-head run before drawing the A1 conclusion, then route the fidelity finding through review/sync.
