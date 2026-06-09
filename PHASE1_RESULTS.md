# Orbit Wars — Heuristic improvement campaign: results & decisions

Companion to `DIAGNOSIS_AND_PLAN.md`. Records what was actually run, measured, and decided.
All A/B uses `test_agent.py` (paired seeds, both sides). **Primary metric = ship-Δ at turns
100/200/350 + accumulated advantage; win% secondary.** Tuning opponent = `old_top_agent.py` (weak
floor); **held-out judge = `new_agent.py` (strong; never tuned against).**

> **Bottom line:** the verification loop is fully working again, but the diagnosis's "easy" heuristic
> constant-tweaks do **not** produce a verified improvement against the strong held-out `new_agent` at
> honest sample sizes — `main_agent` is already well-tuned. Per owner decision, the RL/PPO track is
> **parked**; `main_agent` ships as-is. The behaviorally-neutral tuning infrastructure added here lets
> future experiments A/B cleanly.

---

## Phase 0 — verification loop unblocked ✅
- **Env**: `pip install kaggle_environments` — the current PyPI build **ships the `orbit_wars` env**
  (the earlier "not in PyPI" concern was outdated). `make("orbit_wars")`, the env symbols, and
  `import main_agent.agent` all work.
- **Console crash**: `test_agent.py` prints box-drawing chars that crash on the cp1254 (Turkish)
  Windows console. Run with **`PYTHONUTF8=1`** (invocation flag; no code change).
- Games close in ~120–280 turns; 0 stalls. Gate met.

## A/B methodology fix (important)
`ORBIT_WARS_CONSTANT_OVERRIDES` is **also read by `old_top_agent.py`** (it bundles its own copy of the
override logic), so setting it leaks the override into the baseline opponent and silently contaminates
every A/B (and crashes old_top on any constant it doesn't know). **Fix:** added a **main-only**
`MAIN_AGENT_CONSTANT_OVERRIDES` var read only by `main_agent/constants.py`, so constants can be A/B'd
without touching the opponent. *(The first, contaminated screen made `TARGET_CHECK_LIMIT=6` look good
only because old_top got the same change — see below.)*

## Baselines (current `main_agent`)
| Opponent | n | win% | ship-Δ t200 | t350 | acc adv |
|---|---|---|---|---|---|
| old_top_agent | 25 | 70% | +890 | +874 | +8374 |
| **new_agent (held-out)** | 50 | **28%** | −586 | −511 | −354 |

`new_agent` beats `main_agent` ~72% — it is the strong bar to beat, not the submission.

## Findings
### ❌ `TARGET_CHECK_LIMIT` 2→6 — REGRESSION (diagnosis H4 was backwards)
Clean A/B (main-only var) vs old_top: **65%→20%**, ship-Δ t200 +484→−2393. Widening each source's
candidate set **fragments** fire; the cap at 2 is a *beneficial focusing constraint*. **Kept at 2.**

### ◑ `COOP_SYNC_TOL` 0→2 (early-only synchronized strikes) — helps weak, NEUTRAL vs strong → NOT shipped as default
Re-enables the "dead" `_synchronized_allocation` path so early multi-source captures arrive same-tick
and **SUM** (0 errors; the earlier crashes were purely old_top choking on the unknown constant).
| Opponent | n | win% | ship-Δ t350 | acc adv | verdict |
|---|---|---|---|---|---|
| old_top | 25 | 70–74% | +780…+1073 | +6968…+11587 | clearly better |
| **new_agent (held-out, paired n=50)** | 50 | **25% vs 28% baseline** | −624 vs −511 | −1799 vs −354 | **neutral-to-worse** |

The exciting "24%→36%" first seen at n=25 was a **lucky half-sample** (seeds 0–24 won 36%, seeds 25–49
only 14% → 25% at n=50). Honest verdict: **helps vs weak/medium opponents, neutral-to-negative vs strong
play.** Per the held-out-judge discipline, **not shipped as default** (kept at 0). Enable situationally
with `MAIN_AGENT_CONSTANT_OVERRIDES={"COOP_SYNC_TOL":2}`.

### ❌ `COOP_SYNC_ALL_STAGES=1` (extend sync to mid/late) — REJECTED (overfits to the weak opponent)
Added a gated flag + staggered fallback (`strike_group.py`). vs old_top **70%→74%**, but vs held-out
new_agent **24%→16%**. Forcing synchronized mid/late strikes telegraphs/over-commits against a strong
reactive opponent — the original "sync early, stagger mid/late" design was right. **Flag default 0 (off).**

### ~ `ATTACK_ROI_FLOOR` 8→3 — marginal/inconclusive
vs old_top: acc +1910→+2143 (tiny). Not shipped.

## Conclusion
- **Heuristic constant-tweaking has hit diminishing returns vs strong play** — exactly as the diagnosis
  and adversarial critique predicted ("`main_agent` is heavily tuned; beating the strongest baseline is a
  different, harder bar"). The documented "bugs" (TARGET_CHECK_LIMIT, COOP_SYNC_TOL) are mostly either
  beneficial focusing constraints or neutral against `new_agent`.
- **Methodological lesson:** the held-out *strong* opponent is the only trustworthy judge — the weak
  baseline inverts the ranking (sync-all "wins more" vs old_top while collapsing vs new_agent), and
  n=25 (±13pp CI) produced a false "+12pp" that vanished at n=50. Use paired ship-Δ + adequate n.
- **Decision (owner):** **park the RL/PPO track**; ship `main_agent` as-is. RL remains the only path the
  diagnosis identifies that could exceed the heuristic ceiling, but it is high-effort/high-risk and the
  immediate ask is to document and move on.

## Shipped changes (behaviorally neutral by default)
- `main_agent/constants.py`: added `MAIN_AGENT_CONSTANT_OVERRIDES` (clean main-only A/B), added a
  default-off `COOP_SYNC_ALL_STAGES` flag, annotated `COOP_SYNC_TOL` with the A/B finding (default 0).
- `main_agent/planning/strike_group.py`: synchronized-strike gate refactored to honor
  `COOP_SYNC_ALL_STAGES` with a staggered fallback. **Identical to original behavior when the flag is off.**
- Docs: `DIAGNOSIS_AND_PLAN.md` (full diagnosis + plan), this file.

## If the RL track is resumed later (unblock recipe)
- BC data needs episode replays. `download_episodes.py` requires `~/.kaggle/kaggle.json` (absent), **but
  the env runs locally**, so BC data can be generated by **local self-play** with no Kaggle account:
  `tools/gen_selfplay.py` produces episode-replay JSONs (teacher = `main_agent` vs `old_top`; `new_agent`
  stays held-out) that feed `rl/train_bc.py --episodes <folder> --agent winning`.
- **First, cheapest probe** (the headline RL bug): retrain BC with **`--stop-pos-weight 0.2–0.5`** and
  confirm greedy decoding fires (`launches/turn > 0`). The default `1.0` collapses the STOP head to
  always-stop under greedy — see `DIAGNOSIS_AND_PLAN.md §2B/R1`. torch CPU is already installed.
