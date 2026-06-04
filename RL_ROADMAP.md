# Orbit Wars — RL Strategic Planner: Feasibility Analysis & Roadmap

> Status: **proposed** (planning artifact, not approved scope). No implementation code.
> Author context: replaces the *strategic planning* layer of `main_agent/` with a learned policy.
> Deterministic systems (geometry, angle solving, fleet speed, collision/sun avoidance, comet/orbit
> prediction, move compilation, pending tracking) stay as-is and remain outside the policy.
> Date: 2026-06-02.

---

## 0. Grounding facts (measured, not assumed)

| Fact | Value | Source / note |
|---|---|---|
| Episode cap | **500 turns** (`episodeSteps=500`) | env config |
| Typical game length | **policy-dependent**: strong play closes by ~175; weak play that can't finish runs to the **499 cap** | user + timed |
| Act timeout | **1 s / turn** (`actTimeout=1`) | env config — submission must respect this |
| Map | **20–40 planets** (5–10 symmetric groups of 4; ≥3 static, ≥1 orbiting) on a fixed **100×100** board, sun (50,50) r10; count / production(1–5) / orbiting split vary per seed | overview |
| Win metric | **most total ships (on planets + in fleets) at turn 500**, or last player standing | overview |
| Symmetry | placements are **mirror/point-reflection** about center: `(x,y),(100−x,y),(x,100−y),(100−x,100−y)` | overview |
| Planet tuple | `[id, owner, x, y, radius, ships, production]` | `state.py` |
| Fleet | owner / x / y / angle / ships / id (+ eta derivable) | `state.py` |
| Action emitted to engine | list of `[source_id, angle, ships]` | `execution.intents_to_moves` |
| **Strategic action (RL boundary)** | list of `Intent(source, target, amount, priority, group_id)` | `planning/types.py` |
| Launch density | **policy-dependent**; strong heuristic ≈ 0.7/turn (median 0, max 7) — mostly *hold* | measured + user |
| Seed space | **up to ~1e9** (≈999 M) — huge; trivial to reserve a held-out eval band | user |
| Rollout speed | **~26 ms/env-step (both agents) ≈ 13 ms/agent-turn**, ~**0.13 self-play games/s/core** (~478 games/hr/core) | timed on i5-1135G7 |
| Dev hardware | **4 physical / 8 logical cores, ~7–8 GB usable RAM on idle, no GPU**; can run **24/7** for long stretches | `nproc`/`free` + user |
| Stated training target | external **16 GB T4** (Kaggle/Colab) | user |
| Benchmarks present | `main_agent` (current), `new_agent.py` (strong; beats `main_agent` ~76%), `old_top_agent.py` (weak "costume") | memory + repo |
| Coordination engine | `planning/strike_group.py` — 286-line hand-coded combinatorial sync/staggered-capture search | repo |

**The RL boundary is already clean.** `agent(obs)` → `plan_assignments(...)` → `[Intent]` → `intents_to_moves(...)`.
A learned policy replaces `plan_assignments`; everything downstream (`aim_angle`, buffering, staging,
`pending`) stays deterministic. This is the single most important feasibility asset — the hard physics is
already abstracted, and the strategic action is *already* `(source, target, amount)`.

**Combat & turn-order mechanics (why concentration *is* the skill).** Each turn resolves
expire → spawn → **launch → production → movement → rotation/sweep → combat**. At a contested planet, arriving
fleets group by owner; **same-owner ships arriving the same tick SUM**; the **largest attacker fights the
second-largest (difference survives)**, then the survivor hits the garrison (ownership flips if it exceeds
the garrison); **exact ties annihilate both**. Design consequences:
- **Synchronized same-owner waves add; staggered waves are ground down** one at a time against a garrison
  that **regenerates by `production` between arrivals** — the mechanical reason concentration beats
  fragmentation, and why `arrival_spread` / same-tick reachable mass are first-class features.
- **Arriving the same tick as an *enemy* attacker burns your ships fighting them first** (largest−second),
  before the garrison — a target where enemy-ETA ≈ your-ETA is a trap; expose enemy-inbound ETA next to yours.
- **You still produce the turn you launch** (production after launch), and **orbiting planets/comets sweep
  fleets into combat after movement** — both reasons ETA is iterative and best handed over as a feature.

---

## 1. FEASIBILITY VERDICT (the gate)

**Verdict: conditionally optimistic — worth doing — but only with a re-framed goal and two near-mandatory enablers.**

### Why this is a good method–problem fit (green lights)
1. **The documented core weakness is exactly what RL is good at.** Every memory note converges on one
   thing: *force concentration / synchronized multi-source strikes / closing games* (`strike_group.py` is
   brittle; coop arrivals stagger; we fragment vs 60–120-ship enemy waves). Emergent coordination to win
   local capture races is a textbook self-play outcome and is painful to hand-code.
2. **Clean, pre-factored boundary.** No need to learn geometry/legality — just intents. Massive scope cut.
3. **Rich features already computed** (`TacticalView`: inbound waves, threat/ETA, exposure, security,
   required garrison, danger zones, capture cost). The policy can consume these instead of learning
   perception from raw coordinates — large sample-efficiency win.
4. **Strong teachers exist** (`new_agent`, `main_agent`) → behavior cloning warm-start is available, which
   is the difference between "weeks of cold-start exploration" and "start from a competent policy."
5. **Sparse, structured action space** (mostly *hold*, occasionally 1–7 launches) → short autoregressive
   sequences, easy masking.
6. **Plumbing exists** (kaggle env integration, PPO loop scaffold, trajectory buffer, reward fn, replay
   tooling, plot tooling, test harness). Week 1 is *adapt*, not *build from zero*.

### Why it is not a slam dunk (red/yellow lights)
1. **Rollout throughput is the binding constraint.** ~0.08–0.13 games/s/core; **episode length is
   policy-dependent — a weak (early-training) policy can't close and drags games to the 499 cap**, so the
   *slowest* games happen exactly when the policy is worst. Compute path is **laptop 24/7 (4 cores,
   ~7–8 GB) + Kaggle T4 bursts**; on the T4 **the GPU sits idle for rollout** (tiny model; CPU env/feature
   work dominates) — it only helps BC and batched updates. Mitigations: horizon-capped curriculum (short
   games regardless of policy quality) + BC warm-start (skip the slow weak-policy phase) + faster feature
   path. See §5.
2. **The bar is high.** `main_agent` is heavily tuned; `new_agent` already beats it ~76%. "Beat the current
   agent by far" is achievable; "beat the *strongest* baseline by far" is a different, harder bar.
3. **A simpler prior RL attempt was abandoned** (parked in `failed_ml_rl/`). It only re-ranked the
   heuristic's top-5 candidates — **you bailed on PPO because the heuristic it rode on wasn't good enough**,
   i.e. the learned decision had almost no leverage (win rate ~22%→18%, flat entropy, ~0 policy loss: the
   advantages carried no information). Two root causes, both addressed here: **(a) no leverage** → full
   strategic-surface replacement; **(b) the training signal couldn't credit small decisions** → the
   potential-based / win-probability / strong-critic recipe in the starred section below. Full replacement
   *raises* the stakes on (b), which is why the signal design is the centerpiece of this plan.

### Realistic outcome in ~2 weeks (honest projection)
- **Likely:** a policy that (a) matches a strong heuristic via BC, then (b) **beats `main_agent` by a clear
  margin** after modest self-play + a concentration/closing curriculum, and (c) **demonstrably concentrates
  force** better than the hand-coded coop on short/mid horizons.
- **Stretch (probably > 2 weeks on this hardware):** **beating `new_agent`** decisively at full 500-turn
  games. Reachable later with more rollout compute and league maturity, not a reliable 2-week result.
- **Three enablers that move this from "coin-flip" to "likely":**
  - **(E1) The right training signal — the make-or-break.** You've correctly identified credit assignment
    as the crux. See the starred section **"The central problem"** below for the full recipe
    (potential-based shaping with a **win-probability potential** + a strong shared-encoder critic +
    full-episode GAE + decision-level credit). This is the difference between "converges" and "never
    converges," and it is the heart of this plan.
  - **(E2) Behavior-cloning warm-start** from a strong heuristic. At this throughput you cannot afford
    cold-start exploration.
  - **(E3) A faster headless / batched feature path.** `TacticalView` recomputes an
    `O(my_planets × enemy_fleets × 60 ticks)` collision projection every turn; vectorizing/caching it (and
    skipping HTML/replay overhead in training) plausibly yields **3–10× throughput**, which directly
    multiplies the achievable step budget.

**Gate decision: PASS. Goal (§14.3): build the most capable model achievable — "is it as good?" — judged by
emergent strategy you can *watch* it execute (force concentration, synchronized strikes, closing) that the
heuristic couldn't be hand-coded for, *and* by win rate vs baselines. Those behaviors surface earliest on
short/mid horizons + concentration-sensitive positions, so they're the leading indicators. E1–E3 (signal
design, BC warm-start, faster features) are first-class items, not polish.**

> If your hard requirement is "beat `new_agent` by far within 2 weeks on free Kaggle/Colab only," I would
> rate that **unlikely** and recommend either extending the timeline or securing a multi-vCPU rollout box.
> See Open Questions (§14).

---

## 2. Recommended stack at a glance

| Dimension | Recommendation |
|---|---|
| **Formulation** | Replace `plan_assignments`. Policy emits a per-turn **autoregressive set of intents** `(source → target → amount)` terminated by **STOP**. Geometry/compilation stay deterministic. |
| **Action space** | Factorized heads: `STOP-vs-continue` → `source` pointer → `target` pointer (cond. on source) → `amount` bucket. Re-mask after each launch. Cap ~8 launches/turn. Multi-source concentration is *emergent* (same target chosen from multiple sources in one turn). |
| **Observation** | Permutation-invariant entity tokens (planets + fleets + global summary token), perspective-normalized, with `TacticalView`-derived features as token features + pairwise (source,target) edge features (ETA, capture_need). Raw entities included so the policy isn't chained to the heuristic's lens. |
| **Model** | Small **entity transformer (2–3 layers, d=64–128)** or GNN encoder + **pointer-network** decoder + value head. ~0.1–2 M params. Sized by CPU rollout speed + sample budget, **not** by T4 memory. |
| **Training** | **BC warm-start → PPO** (GAE-λ) self-play + horizon curriculum. PPO over V-trace/IMPALA (scale doesn't justify async distributed). Shared perspective-normalized policy; all seats generate trajectories. |
| **Reward** | Terminal **±1** dominant; **potential-based shaping** with **Φ = calibrated P(win\|s)** (policy-invariant ⇒ no strategy dilution; dense ⇒ every decision credited) + strong critic + full-episode GAE. **See the starred "central problem" section.** |
| **Self-play** | League / PFSP: ~40–50% mirror+recent, ~30–40% historical checkpoints, ~10–20% scripted (curriculum/regression). Elo tracking. Prioritize opponents that recently beat the learner. |
| **Curriculum** | ~40 → 80 → 120 → 180 → full-cap turns (matched to real game lengths — strong games close ~150–200, not 500), weighted to the decisive window, **shorter horizons kept mixed**; plus **mid-game snapshot starts** for closing/defense/comeback (needs engine reset-from-state). 2p first, 4p later. |
| **Eval** | Held-out seed band; **`new_agent` reserved as untouched benchmark**; report Wilson CIs on paired seeds; metrics beyond win rate (§9). |
| **Compute** | Rollouts on as many vCPUs as available; BC + PPO updates on the T4. **Get a multi-vCPU CPU box if at all possible** — it's the real lever. |

---

## ★ The central problem (READ FIRST): per-decision credit without diluting strategy

**The failure you're describing:** terminal-only reward + 500-turn horizon + opponent variance ⇒ the
advantage signal for any single launch is buried under the variance of everything that happens afterward.
Gradients average to ~noise; the policy never converges. (This matches the prior run: policy-loss ≈ 0, flat
entropy — the advantages carried no information.) But naive dense rewards (a point per captured planet, per
ship gained) *do* converge — to the wrong thing: locally greedy play that wins skirmishes and loses games.
So the real question is exactly as you framed it: **densify the signal to the decision level without
changing what "good" means.** There is a clean theoretical answer plus engineering levers that make it work.

### Lever 1 (the principle): potential-based shaping — densify without distorting
Replace any hand-weighted dense reward with a **potential difference**: `F(s,a,s') = γ·Φ(s') − Φ(s)`, added
to the sparse terminal ±1. Ng et al.'s result: **for any Φ, potential-based shaping does not change the
optimal policy or the ranking of policies** — it only changes *when* reward is delivered in time. That is
"preserve small-decision information without diluting the overarching strategy," as a theorem, not a hope.
- The prior attempt used **raw position-delta** (`prod·8 + planets·4 + ships·0.15`, differenced). That is a
  *non-potential* dense reward — **not** policy-invariant; it actively biases toward ship-hoarding / greedy
  capture. Converting the *same* quantity into a **potential** (use the position score as Φ, reward its
  γ-discounted change) keeps the densification but removes the strategic distortion. This single change is
  likely a big part of why it never converged to anything good.

### Lever 2 (the best Φ): make the potential a win-probability estimate
The ideal potential is the true value: `Φ(s) ≈ P(win | s)`. Then each turn's shaping reward is `γ·ΔP(win)`
— **every small decision is credited by exactly how much it moved your chance of winning.** That cannot
dilute strategy (it *is* strategy) and it is dense (every turn). Recipe:
- Fit a **calibrated position → P(win)** model from outcomes of cheap heuristic self-play games (label =
  final result; thousands are nearly free to generate). Features = the position summary you already compute
  (prod/ship/planet shares, advantage, threat, exposure).
- Use it as Φ for shaping **and** as the **horizon-end / truncation value** (§9). Refine it online as the
  policy shifts the state distribution.
- **This is the single highest-leverage idea in this document for your specific concern.**

### Lever 3 (the machine): a strong critic + full-episode GAE — not a 15-step window
The critic converts a noisy terminal return into a clean per-decision advantage
`A(s,a) = "better than expected from here?"`. The prior critic was a ~500-param MLP on 14 inputs with a
**15-turn truncated return** — too weak to be a useful baseline, and 15 turns is *shorter than many fleet
ETAs* (`COOP_MAX_ETA=15`; 4p battles to 35), so a launch often never saw its own capture payoff inside its
return. Fixes:
- Critic **shares the entity encoder** (rich state), trained hard (more critic epochs, **value
  normalization / PopArt** for the wide value range).
- **GAE(λ)** over the **whole episode** with value bootstrap at truncation — not a fixed short window. λ is
  the exact knob trading bias vs variance in long-horizon credit assignment.
- **Warm-start the critic** on BC-policy returns before/with actor updates, so advantages are meaningful
  from step one.

### Lever 4 (granularity): credit decisions, not no-op turns
~70%+ of turns are *hold*. If every turn is a step, the few real decisions (launches) are diluted among
hundreds of no-ops. Assign advantage at **decision granularity** — each launch is an action with its own
advantage; holds are compact/low-weight. Ensure a launch's return spans **at least its fleet ETA** so its
capture payoff is attributed to it (condition the horizon on ETA, or just use full-episode GAE, which
handles this for free).

### Lever 5 (structure): curriculum + snapshots make credit *local*
Don't ask the policy to assign credit across 500 turns until it's good at 40. Short horizons put the
outcome signal close to each decision (tractable credit), then extend. **Snapshot starts** (a saved
position + a short rollout scored by the win-prob proxy) give crisp, local "what should I do *from here*"
credit — ideal for the hard cases (closing, defense, comebacks). This also doubles as throughput control
(§5: weak early policies otherwise drag every game to 499 turns).

### Lever 6 (variance reduction): kill the opponent noise
Much of the outcome variance is *which opponent / which side*. Use **antithetic/paired seeds** (same map,
swap sides; difference out the seed luck), opponent-aware value baselines, and average a state's value over
a few opponents. Less variance in the return ⇒ the small-decision signal survives.

### The recipe, in one line
**terminal ±1** (dominant, unbiased anchor) **+** potential-based shaping with **Φ = calibrated P(win|s)**
(dense, policy-invariant) **+** strong shared-encoder critic with **full-episode GAE(λ)** and value
normalization (clean per-decision advantages) **+** **decision-level** credit with ETA-aware horizons **+**
**horizon curriculum & snapshot starts** (local credit early) **+** **paired-seed** variance reduction.
It preserves per-decision information *because the potential is dense*, and avoids diluting strategy
*because the potential is policy-invariant and equals win probability*.

---

## ★ Credit-assignment core (implementable spec)

Turns the conceptual "central problem" into concrete reward/critic/advantage machinery.

### 1. MDP step & action
- **One MDP step = one game turn.** The action is the **whole autoregressive launch-set**
  (src₁→tgt₁→amt₁, …, STOP); its log-prob is the **sum of sub-token log-probs**:
  `log π(a_t|s_t) = Σ_i[log π(srcᵢ)+log π(tgtᵢ|srcᵢ)+log π(amtᵢ|·)] + log π(STOP)`.
- **One advantage `A_t` per turn trains every sub-token** of that action (standard for factored actions).
  Sub-launches are *not* separate MDP steps — the in-between states aren't real env states.

### 2. Reward = terminal + potential-based shaping (PBRS)
```
r_t      = r_t^env + ( γ·Φ(s_{t+1}) − Φ(s_t) )      # optimal policy unchanged for ANY Φ (Ng et al.)
r_t^env  = 0 on non-terminal turns; +1 / −1 / 0 (win/loss/draw) at the true terminal
Φ(s) ∈ [−1,1]  centered so Φ(terminal) ≈ r^env       # i.e. Φ = 2·P̂(win|s) − 1
```
- **Why it answers your concern:** with `Φ ≈ 2P(win)−1`, the per-turn reward `γΦ(s')−Φ(s) ≈ ΔP(win)` — **each
  turn is credited by how much it moved win probability.** Quiet holds → `Φ(s')≈Φ(s)` → ≈0 reward (no
  diluting gradient); a turn whose inbound fleet lands a capture → `Φ` jumps → reward spike. Dense **and**
  policy-invariant.
- **Bonus (fixes a prior pathology):** PBRS with centered Φ keeps **value targets ≈ O(1)** over the full
  500-turn horizon (the shaped return telescopes back to ≈ the terminal ±1). The prior run's targets swung in
  the tens with `value_loss≈70–100`; gone for free.

### 3. The potential Φ — two forms, in order
- **Φ₀ analytic (day 1):** `proj_p = Σ_{planets}(ships + production·turns_remaining) + Σ_{fleets} ships`
  (the win metric extrapolated); `Φ₀ = 2·proj_me/(proj_me + Σ proj_enemies) − 1`. Grounded, immediately
  usable, better than the old hand-weighted blend.
- **Φ_win learned (high-leverage):** calibrated `P̂(win | position-features)` fit from final outcomes of
  (heuristic→policy) self-play — logistic/GBT (the `failed_ml_rl` LightGBM precedent) or a small MLP;
  calibrate (isotonic/Platt). Refresh periodically as the state distribution shifts, but keep it a
  **separate, slowly-updated target — don't use the live critic as its own Φ** (circular/unstable).

### 4. The critic V(s)
- **Shares the actor's entity encoder**; value head on the pooled CLS token. (The prior ~500-param,
  14-input critic was the weak link.)
- **Warm-start:** regress `V` to MC shaped returns from **BC self-play** before/with actor RL → advantages
  meaningful at step 0 (stops the BC-init collapsing on noise).
- PopArt / running-std as insurance (PBRS already keeps targets O(1)); more critic epochs / higher critic-lr
  than the actor.
- **Crucial:** the critic **sees the fleet tokens**, so it prices *in-flight* fleets — a good launch's value
  shows up **immediately** (`V` rises the moment the inbound-capturing fleet is in the state), not delayed to
  arrival. **This is what collapses the long-delay credit problem** — the t+k capture payoff becomes credit
  at launch turn t.

### 5. Advantage = full-episode GAE(λ) (not a 15-step window)
```
δ_t        = r_t + γ·V(s_{t+1}) − V(s_t)
A_t        = Σ_{l≥0} (γλ)^l · δ_{t+l}        # over the WHOLE episode/horizon segment
V_target_t = A_t + V(s_t)                    # λ-return
```
- **True terminal:** `V(s_T)=0`. **Truncation (horizon cap N):** bootstrap with `V(s_N)` (or `Φ(s_N)` while
  the critic warms) — **never treat truncation as a loss.**
- γ ≈ **0.997**, λ ≈ **0.95** to start; Φ carries the long horizon, so you don't need γ→1. The prior's
  15-turn window was **shorter than many fleet ETAs** (`COOP_MAX_ETA=15`, 4p battles to 35) so launches never
  saw their payoff — full-episode GAE removes that. Normalize advantages per batch.

### 6. Variance reduction (so the small-decision signal survives the noise)
- **Antithetic/paired seeds:** shared-policy self-play already pairs both seats on the *same* map — train
  both; the map's luck cancels across the pair.
- **4× mirror-symmetry augmentation** (reflect state + action angles): cheap data ×4 + symmetry-consistent V.
- **Holds:** keep all turns and rely on `A_t≈0` on quiet holds (auto-zero gradient); subsample STOP-only
  turns only if compute forces it (slightly biases V).

### 7. PPO objective
Clipped surrogate with the §1 factored log-prob, §5 GAE advantage, `MSE(V, λ-return)` (value-clipped),
per-head entropy bonus (annealed), grad-clip. Shared encoder, separate actor/critic heads.

### 8. 4-player variant (same machinery)
Terminal = **rank-based** (`+1` for 1st, graded), rewarding *own* standing only (**anti-kingmaking**);
`Φ = 2·P̂(finish-1st|s) − 1`. Same PBRS + shared perspective-normalized critic + GAE; each seat contributes
trajectories.

### 9. Build-and-verify order (gate each before stacking — where the prior attempt died)
1. **Φ quality:** `Φ₀` ranks the eventual winner in heuristic games (AUC > ~0.6 mid-game); `Φ_win` beats it
   on held-out logloss/AUC and is **calibrated**. *(Shares the offline-ablation data.)*
2. **Critic regresses returns:** fit `V` to MC shaped returns from BC self-play; **explained variance
   `EV = 1 − Var(return−V)/Var(return)` > ~0.5**. If the critic can't predict returns, RL cannot work.
3. **Advantages non-degenerate:** on BC trajectories `A_t` is *not* ≈0 everywhere and ranks consequential
   turns sensibly. **The prior `policy_loss≈0` was degenerate advantages — this is THE gate.**
4. **Tiny overfit:** PPO on one seed drives win-rate→~100%, entropy↓.
5. Scale to the curriculum only after 1–4 pass.

### 10. Diagnostics every update (credit-assignment health)
- **Critic explained variance** (#1 metric; ≤0 ⇒ advantages are noise).
- **Advantage mean/|abs|/std** (collapsed-to-0 ⇒ no signal — the prior failure).
- **Φ calibration** (reliability) + **shaped-reward/turn distribution** (peaky on consequential turns, ~0 holds).
- **KL / entropy / policy_loss** (policy_loss ≠ 0; KL in target).
- **Credit localization:** `corr( launch-turn ΔV , that fleet eventually capturing ) > 0`.
- **Value-target scale** stays O(1) (PBRS invariant; flag blow-ups).

---

## ★ Offline harness: Φ-fitting + feature ablation (Phase-0 de-risk)

**Why first:** pure supervised, GPU-light, no rollout/RL instability — and it yields two things the rest of
the plan needs: the calibrated **`P̂(win|s)`** model (the shaping potential Φ + truncation value =
**credit-core gate #1**) *and* **feature-importance numbers** (which features to include, which expensive
ones earn their compute). Reuses existing scaffolding (the `generate_tuning_dataset.py` data-gen pattern; the
`failed_ml_rl` LightGBM training + per-phase feature presets).

### Data generation — prefer top-agent competition logs (format confirmed)
- **Primary source: published top-agent episode replays.** Verified `78409562.json`: each step has, per agent,
  the full `observation` (planets/fleets/comets/initial_planets/angular_velocity) **and** `action`
  (`[[from_planet, angle, ships], …]`), plus top-level `configuration.seed` and final `rewards` (`[1,−1]`). So
  **(state, action, outcome) is all present — and from *strong* play**, which grounds Φ near the true value and
  covers well-played closing/concentration (the heuristic's weak spots). `episode_parser.py` already decodes
  this format (accessors, ship/planet totals, `_outcome_label`) → reuse it.
- Per game × turn × seat record: features **re-derived programmatically** (`GameState`/`TacticalView` from the
  logged obs), the agent's **action**, the final **outcome** `y∈{1 win,0 loss}` (halve draws).
- **Coverage blend:** top-vs-top games under-cover the flailing positions early RL visits → mix in a little
  `main_agent`/random self-play for low-position coverage (Φ also refreshes online; BC gaps are handled by RL).
- **Group-split by game** + held-out band; recent `module_version` logs only.
- **Decisiveness weighting (headline signal-quality fix; `rl/offline/decisiveness.py`).** Per game, a weight in
  `[0.1, 1]`: a game that **ends early by elimination** (incl. a rare ~250-turn breakthrough) → weight ≈ 1; a
  **drag/exploit game** (runs to the ~cap with a thin final ship-share margin) → weight ≈ floor, scaled by the
  winner's final dominance. Length is **not** penalized; outcome *decisiveness* is. Every offline record carries
  this weight → `sample_weight` in the Φ_win / BC fits and the **gate metric is the decisive-weighted held-out
  AUC**. This keeps the credit core from over-crediting drag-favorable positions a dragger farms. (Confirmed at
  scale: mean game weight ≈ 0.95, min ≈ 0.25 — the drag games are the low-weight cluster.) `teachers.py` likewise
  ranks the BC teacher by `win_rate × avg_decisiveness_of_wins` (with an `exclude` list for known exploiters),
  not raw win-rate.
- **Phase is state-derived, not turn-bucketed (`rl/offline/phase.py`).** The old early/mid/late = turn<100/<350
  split was a `main_agent` leftover and is **wrong here**: good games end ~150–200 turns, so a turn≥350 "late"
  bucket is near-empty. Slice by *state* instead — `expand` (≥30% of the map still neutral), then by advantage
  band on projected-final-ship share: `defend` ≤0.42, `contest`, `press` ≥0.58, `finish` ≥0.70. The inversion
  gate is "hit-rate in the **conflict** phases (non-expand) ≥85%"; importance/AUC reported per state-phase. The
  *model* keeps continuous inputs (turn_norm + shares + `neutral_frac`) and bins phase itself.
- *(Rules check: confirm the competition permits using public replays — usually yes for published episodes.)*

### Two supervised targets (fixed-vector / GBT-friendly — aggregate the variable set)
1. **`P̂(win | s)` — state-level (→ Φ).** Features = **aggregate** position summary (Φ family:
   projected-final-ship share & totals, prod/ship/planet shares, counts, turn, + aggregated threat/exposure/
   inbound: `Σ required_garrison`, `Σ future_gap`, #threatened, mean exposure, `Σ inbound_enemy`…). Target =
   outcome; calibrate (isotonic). **This fitted model is the RL core's Φ.**
2. **BC action recovery — decision-level (→ per-candidate/edge importance).** Row = one `(source,target)`
   candidate with its **descriptive** features (ETA, `capture_need`, target ships/prod, target inbound,
   **`future_gap`**, distance, `crosses_sun`, source avail/security) + global context. Target = did the *top
   agent* fire it / which target chosen. The logged action is raw `[from, angle, ships]` → recover the target
   by **forward-simulating the fleet** (speed from ships) through the deterministic collision/orbit predictor
   (the planet it hits); **log the inversion hit-rate** — it audits whether `(source,target,amount)` is
   expressive enough to imitate top play (low ⇒ add an intercept/aim-at-position action). With top-agent data
   the circularity worry is gone, but still drop Tier-4 verdicts. Metric: top-1 target recovery + logloss.
   *(Probe only — the real policy BC comes in Phase 2 with the set/transformer net.)*

### Models & baselines
LightGBM (matches precedent; native importance) ± small-MLP cross-check; isotonic calibration. Floors:
**Φ₀ analytic** (projected-ship share → sigmoid) and "most-ships-now."

### Ablation protocol
- Define **feature families** mapping to the RL obs groups. For each: **leave-one-group-out** (drop, refit,
  Δmetric), **leave-one-group-in** (family + minimal base), and **permutation importance** on the full model.
- **By game phase** (**state-derived**: expand / defend / contest / press / finish — see `phase.py`, **not**
  turn buckets) — importance shifts; lopsided (`finish`) P(win) is trivially easy, so **the value is the
  `contest`/`press` numbers** — report them separately. Metrics are decisiveness-weighted (above).
- **Expensive-family check:** explicitly confirm the `O(P·F·60)` families (inbound, threat, `future_gap`)
  earn their throughput cost; if a family is cheap-importance, drop or approximate it.

### Outputs
- Serialized calibrated **`P̂(win)` = Φ_win** for the RL core (gate #1 cleared here).
- **Feature-importance report → the final Phase-1 obs feature list** (include/drop/aux, with numbers).
- **Φ₀ vs Φ_win by phase**; calibration (reliability) plot.

### Pitfalls baked in
group-split-by-game · state-phase (not turn-bucket) metrics · decisiveness-weighted training+gate · BC
circularity (exclude verdicts) · class balance · top-1 tie-breaking (rows are positives-first → jitter ties so a
constant-within-group predictor scores at chance, not 100%) · **aggregation gap** (fixed-vector findings are a
strong *prior*; the transformer captures set structure these GBTs can't — confirm key calls with an RL feature
ablation later).

### Success gates (= credit-core gate #1)
`Φ_win` decisiveness-weighted held-out **AUC > ~0.6 in the `contest`/`press` phases**, **beats Φ₀**, and is
**calibrated**; descriptive-only BC top-1 target recovery well above chance. **Cheap red flag, surfaced now:** if descriptive features can't predict
P(win) or recover good actions, learn it *before* any RL spend. **Effort ~1–2 days.**

---

## 3. Problem framing (detailed)

- **Policy decides:** target prioritization; which sources launch; how many ships; what to defend vs
  abandon; expand vs attack vs reinforce; *when to concentrate multiple sources on one target*; when to
  hold; how to close. (= the whole `Intent` set per turn.)
- **Outside the policy (deterministic):** `aim_angle` / angle solving, fleet-speed model, collision &
  sun avoidance, comet/orbit prediction, `intents_to_moves` compilation, `pending` accounting, and the
  `TacticalView` feature computation (perception). **Decision:** keep `buffered_send` sizing deterministic
  initially (one fewer thing to learn); optionally promote send-size to a learned head later.
- **Emission shape:** **high-level intents compiled into moves**, emitted **autoregressively** (0..K launches
  per turn). Not one-move-per-turn (500 turns × multi-source needs >1 launch/turn). Not raw `[id, angle,
  ships]` (angle is deterministic — don't make the policy learn it).
- **"Hold / do nothing":** a first-class **STOP** action in the autoregressive head (sample STOP → end this
  turn's launches). Combined with masking when no affordable/legal launch exists. Given the heuristic holds
  ~70% of turns, STOP must be cheap and well-calibrated, not penalized into oblivion.
- **2p vs 4p:** **stage them.** Start 2p (the documented pain — fragmentation, closing — shows up in 1v1,
  and credit assignment is simpler). Add 4p later with its own reward and curriculum. One shared,
  perspective-normalized policy serves both.
- **Biggest delayed-reward / credit-assignment difficulties:** (a) a launch now pays off in ETA turns;
  (b) concentration only pays when waves *combine* to win a race; (c) early expansion compounds over the
  whole game; (d) closing is terminal-only. Mitigations: potential-based dense shaping, GAE, horizon
  curriculum, snapshot starts, a position→win-prob value proxy.
- **Hardest strategic things to learn here:** synchronized multi-source timing; *when to abandon* a planet;
  *closing won games* (don't stall when ahead) — these are precisely `main_agent`'s documented failures, so
  they're both the prize and the risk.

---

## 4. Action space (detailed)

- **`(source, target, amount)` + STOP: yes.** Coop `group_id` should be **emergent**, not a hardcoded head —
  the policy expresses concentration by selecting the *same target from multiple sources* within one turn's
  autoregressive sequence. `priority` is inferable from target ownership (neutral→expand, enemy→attack, own→
  reinforce); no separate head needed initially.
- **Amount:** start **discrete buckets**, not continuous. Recommended set per (source,target): `{exact
  capture_need, capture_need×buffer, 25%, 50%, 75%, all-but-reserve}`. Including the deterministic
  `capture_need` value as an option gives the policy a "do it right" lever for free. Continuous/predicted
  scalar is a later refinement once buckets work.
- **Masking (rebuilt each autoregressive step):**
  - source: spare ships `> reserve` and not already over-committed this turn;
  - target: a legal `aim_angle` exists (cheap precheck), not already fully covered by inbound+planned;
  - amount: ≤ available after prior same-turn commitments;
  - STOP: always legal.
  Decrement source availability after each launch so duplicate/over-commitment is structurally impossible.
- **Autoregressive, yes.** Emit launches one at a time, re-mask, until STOP or cap (**≈8**, heuristic max was
  7). Keeps sequences short → cheap.
- **Heads:** STOP/continue, source-pointer, target-pointer (conditioned on chosen source embedding + edge
  features), amount-bucket.
- **Multi-source attacks without hardcoded strike groups (DECIDED — emergent):** drop `strike_group`; the
  autoregressive set + capture-only reward + the concentration features (reachable mass within k, arrival
  spread) teach concentration directly. No coop-group head/staging. Deterministic *geometry* compilation
  (`aim_angle`) stays — only the coordination *selection/timing logic* is removed. **Dependency:** emergence
  is *purchased* with that reward + those features; without them the policy fragments like the heuristic.
- **Avoid scattering:** small per-launch cost; entropy annealing; potential-based reward (scatter that
  doesn't capture yields no potential gain); optionally a concentration bonus on contested captures.
- **Relay / staging:** represent as launching toward a friendly forward planet (`target = own planet =
  reinforce`). Keep relay emergent (target pool includes own planets) rather than a separate mechanism at
  first.

---

## 5. Observation & feature design + throughput math

### Features
- **Entities:** all planets, all in-flight fleets, a global summary token, comets as planet hazard flags.
- **Per-planet:** owner (perspective one-hot: me / ally / enemy-slots / neutral), position (normalized +
  sun-relative polar), radius, ships (log/÷ref), production, is_orbiting, angular velocity, dist-to-sun, and
  `TacticalView` features (inbound_friendly, inbound_enemy, inbound_enemy_pressure, threat level/eta,
  required_garrison, future_gap, exposure, security, target_security, combat_readiness, in_my_danger_zone),
  plus reserve & available for own planets.
- **Per-fleet:** owner, ships, position, heading, ETA to nearest/contested planet, distance.
- **Global:** turn & remaining (÷500), stage, num_players, prod_share, ship_share, planet_share,
  available_ratio, advantage, my/enemy totals, garrison_stress, threatened-fraction, angular_velocity,
  comet presence. (Posture can be *given* or left for the policy to infer — prefer giving it early, ablate
  later.)
- **Edge / candidate features** (per source,target): ETA, `capture_need`, ROI, crosses-sun flag,
  closing_threat. High signal for the pointer step. **Flag overdependence risk** — see mitigations.
- **Variable counts (dynamic map):** planet count, productions, and orbiting/static split vary **every
  seed** ⇒ set-based, permutation-invariant tokens + attention/GNN with masking; **no fixed planet slots**
  (pad to a generous max with a mask, or use fully dynamic attention). Cap fleets at ~128 with a mask. This
  is a core requirement, not a nicety — the policy must generalize across map sizes/compositions.
- **Normalization:** perspective (rotate ownership so "me"=slot 0; order enemies by strength for 4p
  generalization); positions by map size & relative to sun; ships by reference/log; production by max.
- **History/memory:** state is ~Markov (full board in obs), so start **feedforward**. A small GRU core can
  help infer fleet intent / momentum — add only if needed.
- **Pending / previous actions:** own in-flight fleets are already in `fleets`; additionally decrement source
  availability for this-turn commitments and feed the partial-sequence context into the autoregressive
  decoder.

### Overdependence-on-heuristic-features mitigation
Include **raw entities alongside** derived features; **ablate** derived/candidate features in a later phase
to confirm the policy learned strategy, not just "trust the heuristic's ROI." This is a direct response to
the project memory's warning about over-reliance on heuristic-derived metrics.

### Feature catalog & qualities (your domain knowledge is the biggest sample-efficiency lever)

**Governing principle: descriptive vs prescriptive.**
- *Descriptive* features = facts about the state the net can't cheaply re-derive (ETAs under orbital motion,
  inbound wave sizes/timing, capture cost). **Safe and high-value** — they offload perception so scarce
  samples buy *strategy*, not geometry. At your step budget these are plausibly the difference between
  converging and not.
- *Prescriptive* features = the heuristic's verdicts (`score_target`, `target_roi`, `SourceRole`, posture
  mode, strike-group decisions). **A useful crutch for BC / early bootstrap, but they bake in the
  heuristic's abstraction — including its blind spots on exactly what you want RL to fix (concentration,
  closing).** Keep them in a separable group and ablate later; better, use them as *auxiliary targets*, not
  inputs.

| Tier | Feature group (grounded in code) | Desc/Presc | Signal | Cost | Generalizes? | Impact |
|---|---|---|---|---|---|---|
| **1 — base + state aggregates** | raw planet/fleet/global (owner, x/y, radius, ships, production, angle, turn, angular_velocity) **+ game-state aggregates** (planet counts by owner, prod & ship totals + shares, available ships, in-flight fleet ships, turns-remaining), perspective- & scale-normalized | Desc | med | cheap | yes (if normalized) | necessary baseline — **traces already log most of these** |
| **2 — the multiplier** | per-(src,tgt) **ETA matrix** (`intercept_travel_turns`), **inbound waves** (`inbound_friendly/enemy`, `inbound_enemy_pressure`), **capture cost** (`capture_need`, `race_adjusted_garrison`), `threat` (level,eta), `required_garrison`, **`future_gap` (gap,eta — the reinforcement signal)** | Desc | **high** | **expensive** (O(P·F·60), O(P²)) | yes | **largest sample-eff. gain; likely decisive** |
| **3 — positioning** | `exposure`, `security`/`target_security`, `exposure_danger_zone`, `in_my_danger_zone`, `combat_readiness`, `prospective_retention_need` | Desc-ish (opinionated kernels) | med-high | med | yes | strong for defense / footholds / abandon |
| **4 — verdicts** | `score_target`/`biased_score`, `target_roi`, `SourceRole`, posture mode, `game_stage`, blended `advantage`, `available_ratio`, weakest/strongest enemy | **Presc** | high (heuristic-aligned) | cheap–med | yes | **arbitrary hand-tuned constants bake in a *fixed* valuation RL is meant to improve → default OUT**; optional removable speed-crutch; **prefer as auxiliary target**. (shares/counts are *not* here — they're Tier-1.) |

**Your traces already log the safe set — and double as a dataset.** `trace.txt` per turn emits the state
aggregates (`prod_share`, `ship_share`, my/enemy/neutral counts, per-source `avail`, per-target
`target_ships`/`target_prod`, `capture`/`need`, `eta`, `orbiting`) *next to* the calculated verdicts to keep
out by default (`score`, role bias `+5.0`, `advantage`, posture, role). Bonus: the per-candidate lines
(`[#src->tgt]: FIRE/skip … avail= score= need= target_ships=`) are already **(state, candidate, decision)**
records → with `extract_trace.py` / `episode_parser.py` / `tools/trace_metrics.py` they become the BC +
offline-ablation dataset almost for free. **Caveat:** re-derive features *programmatically* in the env
wrapper for training (call `GameState`/`TacticalView`); parse the text trace only for inventory, labels, and
debugging — never in the rollout hot loop. Also: "available ships" is mildly calculated (`ships − reserve`,
and `reserve` uses heuristic logic) — prefer giving **raw `ships` + this-turn committed** and let the policy
learn the reserve, with `available` as an optional convenience.

**Curate for the problem (give descriptive ingredients, not the heuristic's failing verdict):**
- *Force concentration / fragmentation:* per-target `capture_need` + **reachable friendly mass within k
  turns** + **arrival-time spread** (max−min ETA across candidate sources) + the (src,tgt) ETA. Makes "can I
  land a synchronized winning wave" legible **without** baking in `strike_group`'s logic (the failing part).
- *Coop sync:* ETA spread + garrison **regen between my waves** (`production × gap`) + standing garrison.
- *Closing won games:* turns-to-eliminate-weakest at current tempo, **advantage trend** (Δ over last k),
  `useful_turns` vs ETA-to-finish.
- *Reinforcement (ally under attack):* **`future_gap` (gap, eta)** is the designated signal — *how much* an
  ally will be short and *when* — netted of inbound friendly help, so it reads as residual need. Pair `eta`
  against the reinforcing source's ETA (can help arrive in time?). Hard to learn from raw fleet coords under
  orbital motion → expose directly; it's one of the costly projections, so vectorize it (E3).
- *Abandon vs hold:* defendability ratio = planet value (`production × useful_turns`) ÷ (`required_garrison`
  + reinforcement-ETA cost), with `future_gap.eta` setting the deadline.
- *Behind / comeback:* advantage trend, where the contestable front is, exposure concentration.

**Two clean ways to use domain knowledge without capping the ceiling:**
1. **Descriptive inputs** (Tiers 1–3).
2. **Auxiliary prediction heads / potential** — predict `capture_need`, who-wins-a-contested-planet, and
   **Φ = P(win|s)** as side outputs. Shapes the representation toward strategic structure and strengthens
   the critic *without* biasing the action distribution toward the heuristic. Prefer this over prescriptive
   inputs.

**Measure, don't guess "how much" (cheap, before spending RL compute):** you have the data (heuristic
self-play) and the precedent (the `failed_ml_rl` LightGBM tooling). Fit (a) the BC policy and (b) the P(win)
model with **feature-group ablations**; rank groups by **Δ top-k action accuracy** and **Δ logloss** plus
permutation importance. That yields a concrete importance ordering and shows which expensive Tier-2 features
actually earn their throughput cost — answer "how much" with numbers, then carry only the earners into RL.

**Throughput caveat:** the highest-value features (Tier 2) are the *expensive* ones (the `TacticalView`
collision projection + ETA matrix). Since rollout is the bottleneck, compute them **once per turn,
vectorized and shared** across all source/target queries (the code already builds `TacticalView` once/turn)
and cache the ETA matrix — this is the E3 enabler.

### Throughput math (why this is the crux)
- Measured ~**13–26 ms/env-step** (dominated by env + `TacticalView`; NN forward is sub-ms). **Episode
  length is policy-dependent:** a strong policy closes by ~175 turns (~4–6 s/game/core); a weak early policy
  runs to the **499 cap (~13 s/game/core)** — cold self-play is *slowest when the policy is worst*.
- **Curriculum doubles as throughput control.** A 40-turn horizon cap = ~40 steps/game (~1 s/core)
  regardless of policy quality ⇒ ~**14 k games/hr on 4 cores**; full 500-turn self-play is the expensive
  regime (~1–2 k games/hr) reserved for late phases.
- **Compute path (confirmed):** **laptop 24/7** (4 physical cores, **~7–8 GB usable on idle** ⇒ ~4 parallel
  envs) **+ Kaggle T4 bursts** for BC and batched PPO updates. No dedicated multi-vCPU cloud box assumed.
- **Realistic 2-week budget:** with a horizon-capped curriculum running continuously + BC warm-start,
  ~**100–300 M agent-steps** is plausible (capped games are cheap; self-play yields ×2 trajectories);
  full-500 self-play alone would be far less. **Thin for cold-start; workable with BC + curriculum.**
- **Therefore:** (1) keep the model small; (2) **BC warm-start is near-mandatory**; (3) **speeding up
  `TacticalView`/the headless step is the highest-ROI infra task** (every 2× = 2× more policy improvement);
  (4) **lean on horizon-capped curriculum** for both credit assignment *and* wall-clock.

---

## ★ Observation tensor layout (Phase-0 concrete spec)

Set-based + masked (dynamic map ⇒ no fixed slots). Everything **perspective-normalized** to the acting
player and **scale-normalized by per-game adaptive references** so it transfers across map sizes/economies.

### Shapes
```
planets      : float[P_max, Dp]      planet_mask : bool[P_max]
fleets       : float[F_max, Df]      fleet_mask  : bool[F_max]
global       : float[Dg]
edges        : float[S_max, P_max, De]   (my-source × target; lazy ok)
# action masks (rebuilt each autoregressive step):
source_mask  : bool[P_max]   target_mask : bool[P_max]   amount_mask : bool[n_buckets]   # STOP always valid
```
- `P_max` ≈ **56** (**20–40 base planets** + comet headroom: groups of 4 spawn at steps 50/150/250/350/450
  and expire, so a handful are live at once). `F_max` ~128. `S_max` = max my planets. Pad with `mask=False`.

### Normalizers (fixed board ⇒ fixed geometry/economy scale; only planet *count* is dynamic)
- **Board is always 100×100, sun (50,50) r10** — positions use a **fixed** scale, not adaptive: sun-relative
  `((x−50)/50, (y−50)/50)` plus polar `r/70.7` (corner distance), `sinθ, cosθ`. (Origin top-left, y grows
  *down*; `angle 0 = +x`, `π/2 = +y`.)
- `ships_log = log1p(ships)/log(1000)` — **1000 matches the engine's `get_fleet_speed` reference**.
- `prod_norm = production / 5` — **production is an integer 1–5** (comets = 1); fixed range.
  `radius = 1 + ln(production)` is **redundant with production → drop the radius channel**.
- turns: ETAs `/50` (clip 50); game position `/500`; `angular_velocity → (av−0.025)/0.025` (range 0.025–0.05).

### Planet token channels `Dp` (~30; descriptive only)
| Group | Channels | Tier | Scope |
|---|---|---|---|
| Identity (perspective) | `is_me, is_neutral, is_enemy`, `enemy_rank_norm` (4p, by owner strength), `owner_strength_share` | 1 | all |
| Geometry | `(x−50)/50, (y−50)/50, r/70.7, sinθ, cosθ, is_orbiting, orbital_motion(=av if orbiting)` | 1 | all |
| Economy | `ships_log, prod_norm` | 1 | all |
| Relational | `dist_my_nearest/70.7, dist_enemy_nearest/70.7, target_security`∈[0,1] | 1/3 | all |
| Inbound | `inbound_friendly, inbound_enemy, inbound_enemy_pressure` (norm) | 2 | all |
| Defense (else 0) | `threat_level, threat_eta, required_garrison, `**`future_gap, future_gap_eta`**`, exposure, exposure_danger_zone, combat_readiness` | 2/3 | my only |
| Threat-on-enemy | `in_my_danger_zone` | 2 | enemy only |
| Concentration | `reachable_friendly_mass_within_k, min_arrival_eta, arrival_spread` (norm) | 2 | all |
| Comet | `is_comet, comet_turns_to_expire_norm` | 1 | all |

### Fleet token channels `Df` (~12)
`is_mine, is_enemy, enemy_rank_norm` · `ships_log, fleet_speed_norm(=speed/6)` · `r/R_max, sinθ, cosθ` ·
`heading_sin, heading_cos` · `dist_to_my_nearest/70.7` · `from_planet_id` (as a ref, not raw int) · *(optional, expensive)* `eta_to_impact_norm,
impact_is_mine`. Fleet tokens are deliberately **raw** so the net can reason about *individual* waves
(concentration/timing), with per-planet `inbound_*` carrying the aggregate.

### Global vector `Dg` (~18; Tier-4 verdicts excluded by default)
`turn/500, turns_remaining/500, is_four_player` · `prod_share, ship_share, planet_share` ·
`my_ships_log, my_inflight_log, enemy_ships_log, enemy_inflight_log` ·
`my_count_norm, enemy_count_norm, neutral_count_norm` · `angular_velocity_norm` ·
`num_active_comets_norm, turns_to_next_comet_spawn_norm` (← `COMET_SPAWN_STEPS` is public) ·
`strongest_enemy_share, weakest_enemy_share` (4p). **Not here:** `advantage`, `posture`, `score` (Tier 4).

### Edge channels `De` (my-source `s` × target `t`) — drives the target pointer + concentration
`eta_norm` (`intercept_travel_turns`) · `capture_need_norm`(@eta) · `distance_norm` · `crosses_sun` ·
`available_at_s_norm` · `capturable_now`(=`avail_s ≥ capture_need`) · `eta_vs_future_gap`(if `t` is mine:
does help land before `future_gap.eta`). This is the **costly** tensor (iterative intercept) → compute
once/turn, cache, vectorize (E3).

### Action masks (rebuilt each autoregressive step)
- `source_mask`: my planet with spare `ships − (this-turn committed) > 0`.
- `target_mask` (given chosen `s`): legal `aim_angle` exists (cheap precheck) **and** not already fully
  covered (`inbound_friendly + planned ≥ capture_need`) **and** affordable.
- `amount_mask`: buckets `{exact capture_need, ×buffer, 25%, 50%, 75%, all-but-reserve}` that are ≤ available.
- **STOP** always valid; decrement `s` availability after each launch, re-mask, until STOP or cap `K≈8`.

### Perspective / 2p↔4p generalization + symmetry
Recompute identity channels vs the acting player; **order enemies by owner strength** (`enemy_rank`) and
expose their strength shares, so **2p is just the degenerate 1-enemy case of 4p** — one policy, both modes.
**Symmetry is mirror/point-reflection** about center — `(x,y),(100−x,y),(x,100−y),(100−x,100−y)` — *not* free
rotation. Use it two ways: (1) **perspective canonicalization** — in 2p the opponent sits at the 180° point
reflection `(100−x,100−y)`, so map "me" to a canonical seat; (2) **4× data augmentation** — emit each
transition as its mirrored variants with correspondingly reflected actions (angles), a clean
sample-budget multiplier given scarce rollouts.

### Feeds the decoder (ties to §4/§6)
Encoder (transformer/GNN over planet+fleet tokens + a global/CLS token, masked) → embeddings.
**Source head**: pointer over planet embeddings (masked) + STOP logit. **Target head**: query =
chosen-source embedding ⊕ `edge(s,·)` → pointer over planets (target-masked). **Amount head**:
MLP(src ⊕ tgt ⊕ `edge(s,t)`) → bucket logits (masked). **Value + auxiliary heads** (`P(win)`, predicted
`capture_need`, who-wins) from the pooled CLS — auxiliaries are where Tier-4 knowledge goes, *not* the input.

---

## 6. Model architecture (detailed)

- **Encoder:** shared entity transformer (2–3 self-attention layers, d_model 64–128, few heads) over
  planet+fleet+global tokens with type embeddings; OR a GNN over the planet graph. Permutation-invariant,
  masked.
- **Relational ETA/capture encoding:** inject pairwise (planet,planet) ETA / capture_need / distance as
  **attention bias** or as explicit **source–target pair embeddings** consumed by the target pointer head.
- **Decoder:** autoregressive pointer net — pick source token, then target token (query = source embedding +
  edge features), then amount bucket; STOP token competes at each step.
- **Ownership identity:** perspective-normalized **relative slots** (me, ally, enemies ordered by strength),
  so 2p and 4p share representation and the policy generalizes across seat counts.
- **Value head:** pooled global token → scalar. For long horizons use **GAE(λ)** + value bootstrap at
  truncation; optionally pretrain/calibrate a **position→win-probability** evaluator from full-game outcomes
  to serve as the horizon-end target.
- **Shared policy for all players:** yes; both/all seats generate trajectories (2× data in 2p, 4× in 4p).
- **Size for the T4:** small — the T4 (16 GB) could hold 100M+ params; the real limits are (a) tiny obs and
  (b) CPU rollout speed (a bigger model slows the bottleneck and the scarce sample budget). Use the GPU for
  **BC supervised training** and **batched PPO updates**; expect it **idle during rollout**.
- **Sample efficiency without overfitting handcrafted metrics:** small model, BC warm-start, raw+derived
  features with later ablation, weight decay / dropout, modest shaping.

---

## 7. Training regime (detailed)

- **Method:** **BC → PPO** (clipped, GAE-λ). PPO is the pragmatic, stable choice and matches existing
  plumbing. IMPALA/V-trace only if you later go async-distributed across many machines — not justified at
  this scale.
- **BC warm-start without overfitting to the teacher — preferred teacher = *top-agent competition logs***
  (strong, external; keeps `main_agent`/`new_agent` as clean held-out evals), `main_agent` as fallback —
  treat BC as **initialization, not a leash.** (1) **Early-stop** BC at a competent prior and keep it **high-entropy** (soft/temperature target)
  so RL has room to move; (2) **no persistent KL-to-BC / distillation anchor** (or anneal to 0 fast) — the
  point is to *leave* `main_agent`; (3) **de-anchor via population self-play + league, not vs-`main_agent`
  RL** (RL-ing mainly against `main_agent` overfits to exploiting it and is fragile vs others) — `main_agent`
  is the BC seed + a small regression slice only; (4) **diversify BC data** (`main_agent` vs varied opponents
  + perturbed/snapshot states) so the prior isn't a narrow tube; (5) a **strong RL signal** (the win-prob
  potential + good critic) is what actually lets RL escape the BC basin — a weak signal collapses back to a
  clone; (6) **measure generality** on a *diverse* held-out set (`new_agent`, `old_top`, league, mirror) —
  the overfit tell is "beats `main_agent` but stagnates/regresses vs everyone else."
- **Long-episode / complex-action tradeoffs:** long horizon → GAE + value bootstrap + potential shaping +
  horizon curriculum; complex action → factorized heads + masking + autoregressive emission.
- **Parallel envs:** = available vCPUs (4–8 on a kernel; 16–32 on a cloud box). This is the throughput
  ceiling.
- **CPU vs GPU split:** env step + feature build + small-model inference on **CPU workers**; BC training and
  PPO gradient steps (batched) on **GPU**.
- **Rollout/batch/update org:** synchronous PPO — N vectorized workers collect a fixed step budget → batch on
  GPU → K PPO epochs → broadcast weights. Keep it simple before considering async.
- **Multiple RL seats per match:** yes (shared policy), for trajectory yield.
- **Variable length / truncation:** pad+mask; **bootstrap value at horizon end** (truncation ≠ loss).
- **Checkpoints:** every ~5–10 min wall and on eval improvement; retain a versioned league.
- **Catastrophic-forgetting detection:** periodic eval vs a **fixed** suite (`main_agent`, `old_top`,
  BC-anchor, old self) — regression vs older checkpoints = forgetting.
- **Collapse / degeneracy detection:** monitor entropy, STOP-rate, launches/turn, target spread, win rate vs
  fixed bots; alarm on STOP→100% (no-op), all-in rush, scatter, or perpetual defense.

---

## 8. Self-play & opponent population (detailed)

- **Population-based, not just-vs-heuristic.** Pure vs-heuristic overfits to one opponent; pure mirror cycles.
- **Pool:** current policy (mirror), recent checkpoints, historical checkpoints, a few **exploiters**
  (policies trained to beat the current main), and **scripted bots** (`old_top` = floor, `main_agent` =
  medium) for curriculum + regression anchoring.
- **Mix (starting point):** ~40–50% mirror/recent, ~30–40% historical, ~10–20% scripted. Tune by Elo health.
- **Sampling:** **PFSP** — prioritize opponents that recently beat the learner (hard-opponent mining) blended
  with uniform coverage so old skills aren't forgotten.
- **Rating:** maintain **Elo** over league + scripted anchors to measure real progress and detect cycling.
- **Avoid cycling:** keep historical checkpoints in the pool, use PFSP, spawn periodic exploiters.
- **Heuristic exclusion (the key tension):** **reserve `new_agent` (strongest) as an untouched held-out
  benchmark.** Allow `main_agent`/`old_top` into **BC warm-start** + a **small** scripted slice of the pool
  (curriculum/regression). **Risk of never training against any heuristic:** the policy may overfit to
  self-play idiosyncrasies and underperform vs the real competition distribution; mitigate by keeping
  scripted bots in the pool and evaluating on the held-out heuristic frequently. Purist exclusion is
  defensible but throws away the strongest curriculum signal at a throughput you can't afford to waste — see
  **Open Question §14.1 / §14.6**.

---

## 9. Curriculum & horizon scheduling (detailed)

> **Horizons are recalibrated to real game lengths.** Strong games close ~150–200 turns (the full 500 cap is a
> dragger artifact, not the target), so the curriculum tops out near typical length, not 500. Horizon-capping is
> still just turn-based rollout length; the *numbers* below match reality. Phase is tracked by state, not turn
> (`phase.py`).
- **~10-turn smoke:** yes — pipeline validation + "capture the obvious nearby neutral."
- **~40-turn:** opening expansion + early concentration; fast iteration loop.
- **Grow to 80 → 120 → 180 → full-cap** as the policy stabilizes at each stage; **keep shorter horizons mixed
  in** (sample a horizon per episode from a distribution that shifts longer over time, weighted to the decisive
  window) to preserve openings and keep iteration cheap.
- **Truncated episodes:** bootstrap value at horizon end; horizon-end position scored by a **position→win-prob
  proxy** (calibrated from full-game outcomes) rather than treating truncation as a draw/loss.
- **Avoid teaching short-horizon greed:** mix long horizons + potential-based shaping (policy-invariant, so
  it doesn't induce myopia) + evaluate on full-game win rate, never on shaped return.
- **Mid-game snapshot training:** yes — start episodes from saved states (self-play, heuristic play, and
  *losing/ahead-but-not-closed* positions) to drill **closing, defense, comeback**. **Feasible** (§14.5):
  the engine is state-in/state-out, so snapshot the full `env.state` (+ hidden `env.info["seed"]` for future
  comet spawns) and restore — or, zero-risk, branch a *live* same-session env at turn N with the learner in
  control. Truncation (play 0→N, cap there) is the trivial complement and needs no engine change.
- **2p vs 4p:** separate curricula — master 2p, then introduce 4p with ranking/survival reward and its own
  snapshots.

---

## 10. Reward & signal design (detailed)

- **Terminal:** **+1 win / −1 loss** (2p) — dominant. Win = **most total ships (on planets + in fleets) at
  turn 500**, or last player standing — so the terminal objective is literally a *ship-count* comparison.
- **Dominance vs shaping:** terminal dominates; shaping is small and **potential-based** so it guides early
  learning without changing the optimal policy, then matters less as the value fn improves.
- **Intermediate shaping = potential-based** (see the starred "central problem" section for the full
  rationale): **preferred `Φ(s) = calibrated P(win | s)`**, with a **grounded analytic fallback
  `Φ = projected-final-ships share` = Σ_me(ships + production × turns_remaining) ÷ Σ_all(…)**. That proxy
  *is* the terminal metric (total ships at turn 500) extrapolated at current production — far better than the
  prior hand-weighted blend (`prod·8 + planets·4 + ships·0.15`), which actually *under*-weighted the ships
  the game scores on. Reward = γΦ(s′) − Φ(s); capture events, lost planets, wasted ships, overcommitment, and
  fleet-value-in-flight all fall out of the potential **automatically** — no hand-weighted bonuses (those
  invite gaming).
- **Avoid metric gaming:** potential-based shaping is provably policy-invariant; keep weights modest; judge
  on win rate; **ablate shaping** in late phases.
- **Truncated-horizon reward:** value bootstrap + terminal position-potential / win-prob proxy.
- **Phase differences:** emerge from the potential (early = production/territory dominates; late = enemy
  elimination/closing dominates) + terminal; no separate phase reward needed initially.
- **Sacrificing low-value planets:** **not rewarded directly** — a sacrifice that improves net position
  (lose 1-prod, take 4-prod) is already net-positive under the potential. Correct emergent treatment.
- **Failed / impossible / invalid actions:** **mask them out** — don't teach legality via penalty. The
  existing `[exec] DROPPED ...` trace is a ready-made detector; any drop-by-illegality in training = a
  **masking bug to fix**, with at most a tiny penalty as a backstop.
- **Action efficiency / entropy:** small per-launch cost (anti-scatter) + annealed entropy bonus
  (exploration).
- **4p reward:** **rank-based** (e.g., +1 first, graded for 2nd…last) and/or survival + final margin;
  encourage eliminating the weakest (the heuristic already biases to `weakest_enemy`); **anti-kingmaking** —
  reward own final standing, not damage dealt to a specific rival, so the policy doesn't learn to hand a
  third party the win.

---

## 11. Evaluation plan (detailed)

- **Fixed seed suites:** reserve a seed band (e.g., eval seeds ≥ 1e6) **never** used in training; 200 seeds
  for quick checks, 600–1000 for headline comparisons.
- **Held-out benchmark:** **`new_agent` (untouched)** as the headline. Also report vs `main_agent` (the
  target), `old_top` (floor), BC-anchor, and league checkpoints.
- **Metrics beyond win rate:** prod share @ turn 40/100; ship efficiency (ships spent / planet captured);
  capture efficiency (captures / launches); defense success (threatened planets held); **finishing**
  (% of winning positions converted, turns-to-win when ahead); **comeback** (% wins from behind); avg game
  length; launches/turn; **concentration** (avg simultaneous arriving ships per contested capture);
  4p avg rank.
- **Confidence:** **Wilson** intervals; **paired seeds** with side-swap to cut variance.
- **Games needed:** ~600–1000 for ±3–4% at 95% near 50%; 200 for fast iteration.
- **Regression across checkpoints:** eval every checkpoint vs the fixed suite; track Elo + win-rate vs
  anchors; flag drops beyond CI.
- **Per-horizon eval (10/40/100/200/500):** yes — position-quality eval at each horizon (full win/loss only
  at 500).
- **Qualitative replay:** the env emits **HTML replays** (seen in `/tmp/orbit_wars_*.html`); reuse
  `view_game.py` / `analyze_replay.py` / `episode_parser.py` to inspect openings, losses, closing, and
  concentration each phase.
- **Reward-exploitation tells:** shaped return rising while win rate is flat/falling; degenerate action
  distributions; production "farming" without engaging; stalling to turn 500 while ahead-on-points but not
  closing.

---

## 12. Data & pipeline components (detailed)

- **Env wrapper:** Gym-style wrapper over the kaggle env exposing `(features, action_mask)` and accepting
  structured actions → `Intent`s → `intents_to_moves`; supports **vectorization** (N workers) and
  **reset-from-snapshot**.
- **Logging (per step):** features, masks, action, log-prob, value, reward, metadata (seed, opponent, side,
  turn).
- **Replay format:** keep the native kaggle JSON/HTML replay for human review + a compact per-turn **JSONL**
  for training diagnostics.
- **Per-episode metrics:** outcome, length, opponent, side, final position, captures, ships spent.
- **Per-turn metrics:** launches, STOP rate, targets hit, ships sent, masked-action counts, value, reward
  components.
- **Failed/masked diagnostics:** counters + sampled examples; **assert no illegal action reaches the env**
  (the `DROPPED` trace already enumerates drop reasons — wire it into metrics).
- **Snapshot storage:** serialized env states + provenance (source game, turn, who was ahead). Depends on
  reset-from-state support (§14.5).
- **Opponent pool:** versioned checkpoint dir + metadata (Elo, train step, win rates); pruning policy.
- **Eval-seed isolation:** distinct train/eval seed bands enforced in code.
- **Dashboards (extend `tools/plot_training.py`):** win rate vs anchors, Elo, entropy, KL, value loss,
  explained variance, action-type distribution, launches/turn, **rollout games/hr**, reward components.
- **Automate before serious training:** env-wrapper tests, mask-correctness tests, BC eval, the §13 sanity
  suite, eval harness, throughput benchmark, dashboards.
- **Manually inspect via replays:** openings, losses, closing, concentration, defensive decisions.

---

## 13. Debugging & sanity checklist (must pass before serious training)

- [ ] Random **masked** policy completes full games with **zero** illegal actions (any `DROPPED`-by-illegality = mask bug).
- [ ] Policy can **overfit a tiny fixed scenario** to ~100%.
- [ ] Learns to **capture an obvious nearby neutral** (10-turn objective).
- [ ] Learns **not to empty a threatened planet** (defense sanity / reserve respected).
- [ ] Learns a **10-turn and 40-turn** curriculum objective.
- [ ] **Value correlates with outcome** (positive explained variance; value↑ ⇒ win-rate↑).
- [ ] **Masks verified** by unit tests + runtime asserts.
- [ ] **Perspective normalization** verified by a side-swap/mirror test (mirrored state → mirrored action).
- [ ] **Reward scale** keeps value targets tractable (prior code divided rewards by 10 — re-check).
- [ ] **Entropy decays slowly; KL within PPO target.**
- [ ] **Degeneracy monitors** (no-op / all-in / scatter / perpetual-defense) wired and quiet.
- [ ] **Rollout games/hr** measured and ≥ the rate your step budget requires for the time box.

---

## 14. Open questions to decide before implementation

1. **BC warm-start — UPGRADED: seed from *top-agent competition logs* (format confirmed), `main_agent` as
   fallback/coverage; reserve `new_agent` + `main_agent` as clean held-out evals.** Imitating *strong* play
   dissolves the "inherit the weak heuristic" worry, and external logs keep both heuristics as clean
   benchmarks. Still init-only (early-stopped, high-entropy, de-anchor via population — §7). **Dependency:**
   invert `[from,angle,ships]` → `(source,target,amount)` by forward-simulating the fleet; track the hit-rate
   (audits action-schema expressiveness).
2. **Compute (mostly answered):** Kaggle T4 bursts + laptop 24/7 (4 cores, ~7–8 GB). Implication: rollout
   is the ceiling and full-500 self-play is throughput-limited ⇒ the plan leans on horizon-capped curriculum
   + BC. *Remaining decision:* is a cheap multi-vCPU cloud rollout box (even a spot instance) on the table?
   It would be the single biggest accelerant for the `new_agent` stretch goal.
3. **Goal calibration — DECIDED: maximize capability ("is it as good?").** Success = **emergent strategy you
   can *watch* it execute** (force concentration, synchronized strikes, closing) that the heuristic couldn't
   be hand-coded for, **plus** win rate vs baselines. Not bound to a fixed 2-week bar — "do everything
   reasonable to make it capable." Leading indicators surface on short/mid horizons + concentration-sensitive
   positions first.
4. **Coordination — DECIDED: drop `strike_group`; concentration is emergent.** No coop-group head/staging;
   the policy fires the same target from multiple sources within a turn (and times co-arrival across turns).
   *Dependency:* emergence is purchased with capture-only credit + Tier-2 concentration features; geometry
   compilation (`aim_angle`) stays.
5. **Engine reset-from-state — RESOLVED (feasible, needs a small verified harness).** Interpreter is
   state-in/state-out; full state lives in `state[i].observation`; init only runs when `planets` is empty, so
   an injected non-empty state continues directly. **Method:** snapshot full `env.state` + `env.info["seed"]`
   (the only hidden bit — for future comet spawns at `COMET_SPAWN_STEPS`) and restore. **Zero-risk variant:**
   keep a live same-session env paused at turn N and continue with the learner. Acceptance: snapshot→restore→
   step matches the original continuation (determinism test).
6. **Heuristic-derived features:** expose `TacticalView` + candidate ROI/capture_need to the policy
   (accepting overdependence risk + an ablation plan), or restrict to raw entities for purity?
7. **Amount action:** discrete buckets (recommended) vs an exact-`capture_need` option vs continuous/scalar?
8. **Submission constraint:** the final artifact ships as a single-file `submission.py` running inference in
   **< 1 s/turn on Kaggle CPU**, with weights packaged in. Confirm torch is permitted in the submission env
   and the model stays within the time budget (small model ⇒ fine, but verify early).

---

## ★ Phase 0–1 build plan (concrete)

New top-level package **`rl/`** is **self-contained** — the feature/physics layer (state, geometry, analysis,
tactical, execution, pending) is **ported in**, with **no runtime `main_agent` import** (easier Kaggle
bundling, and no shared module-globals that could leak across self-play seats/games). `main_agent` is left
untouched. No new broad deps (`torch`, `lightgbm` already present).

```
rl/
  config.py        # P_max=56, F_max=128, S_max, K=8, amount buckets, γ=.997, λ=.95, horizons, seed bands
  contract.py      # frozen obs channel order, action schema, Intent mapping
  featurize.py     # (gs, view) -> ObsTensors(planets, fleets, global, edges, masks)
  masks.py         # source/target/amount masks; INVARIANT: unmasked ⇒ legal move
  action.py        # structured action <-> [Intent]; compile via main_agent.execution.intents_to_moves
  potential.py     # Φ₀ analytic + load Φ_win (from offline/); shaped_reward(prev,cur,term)
  env.py           # OrbitWarsEnv: reset/step, opponent injection, shaped reward, snapshot save/restore
  vec_env.py       # N worker processes -> batched tensors
  policies/random_masked.py
  logging.py       # per-turn/episode JSONL + credit-assignment diagnostics
  offline/         # Φ-fit + feature-ablation harness (its own section above)
  tests/           # mask, round-trip, perspective, determinism, throughput
```
Self-contained modules: `rl.{state, geometry, analysis, tactical, execution, pending, types, constants,
sources}` (ported from `main_agent`, **equivalence-tested**); engine access via
`kaggle_environments.make("orbit_wars")`. The only place `main_agent` is referenced is the dev-only
`tests/test_port_equivalence.py`.

### Phase 0 — freeze the contracts (≈0.5–1 day)
- **Action schema** (`contract.py`): autoregressive set of `(src, tgt, amt_bucket)` + STOP; bucket→ships
  resolver `{capture_need, ×buffer, 25/50/75%, all-but-reserve}`; `K=8`.
- **Obs schema:** frozen channel order/indices for `planets[P_max,Dp]`, `fleets[F_max,Df]`, `global[Dg]`,
  `edges[S_max,P_max,De]` (from the obs-layout section).
- **Reward/Φ contract** (`potential.py`): `phi(state)->[-1,1]`; `shaped = γ·Φ(s')−Φ(s) (+terminal)`;
  terminal = ship-count comparison.
- **Metrics + seed bands:** per-turn/episode log schema (+ credit-core diagnostics); train seeds `<8e8`,
  eval `≥9e8`, fixed eval lists (200 quick / 1000 headline).
- **DoD:** `featurize` shape-correct on a real `obs`; random `[Intent]` → `intents_to_moves` → engine
  round-trip accepted; schemas reviewed; seed bands committed.

### Phase 1 — env wrapper + masked-random validation (≈2–4 days; starts E3)
- **`OrbitWarsEnv`**: `reset(seed)->(obs,masks)`, `step(action)->(obs,masks,reward,done,info)`; opponent
  injection (scripted or policy snapshot); plays **both seats** with the shared policy (self-play trajectory
  doubling); builds the Φ shaped reward each turn.
- **`vec_env`**: 4–8 worker processes (RAM-bounded).
- **masked-random policy**; **snapshot save/restore + determinism test** (§14.5); **logging + a
  DROPPED-illegality counter** (must read 0); **throughput benchmark** at horizons 10/40/500.
- **E3 start:** profile `TacticalView`; vectorize the `O(P·F·60)` inbound/threat/`future_gap` loops (numpy
  batch over fleets×ticks).
- **Acceptance gates (advance only if ALL green):**
  1. masked-random plays **≥5,000 full games, zero illegal actions** (0 engine rejects, 0 `aim_angle`-None
     emitted, 0 DROPPED-by-illegality).
  2. **perspective test:** featurize on a mirror-symmetric state gives mirror-equal tensors for both seats.
  3. **determinism test:** snapshot→restore→step matches the original continuation.
  4. **throughput:** 40-turn capped games ≥ ~10k/hr on 4 cores (else invest more in E3 before any RL).
- **Decision:** advance to Phase 2 (BC) only with gates 1–4 green **and** the offline harness's `Φ_win` +
  final feature list in hand; else fix masks / featurize / E3.

### Build status (Phase 0–1 complete + self-contained)
- **Phase 0 + Phase 1 implemented and verified.** rl/ is now **self-contained** (feature/physics ported from
  main_agent, **byte-equivalent** per `tests/test_port_equivalence.py`). All tests pass; masked-random played
  300 games post-cutover with **0 illegal** at **~11.7k games/hr (8 cores, horizon 40)**.
- **Self-play state-leak: resolved.** The policy path was already isolated (per-seat `PendingFleets` in
  `reset()`, per-turn `TurnMasker`, stateless featurize). The leak lived in the *opponent* path: `main_agent`
  carries module-globals (`agent._pending`, `objective._objective/_challenger_id/_challenger_streak`,
  `trace._last_posture`) shared across games/seats in one process. Self-containment removes any import of
  those; **benchmark vs `main_agent` by running it as a process-isolated kaggle file-path agent**
  (`env.run([rl_agent, "main.py"])`), never in-process — leak impossible by construction.
- **Two correctness fixes folded in:** `reset()` clears `env.info` so a reused env honors the new seed (the
  interpreter otherwise replays the first game's seed/comets); and PBRS shaping uses `Φ(terminal)=0` so the
  terminal reward isn't double-counted (preserves policy-invariance).

### Parallel track (independent of Phases 0–1)
The **offline Φ-fit + ablation harness** runs concurrently (needs only game data + the feature code) and
delivers `Φ_win` and the importance report that Phase-1 `featurize` freezes. **Sequence:** kick off offline
datagen immediately → finalize `featurize` channels when the importance numbers land → Phase 1 gates → Phase 2.

---

## 15. Staged roadmap (Phase 0 → 8)

For each phase: **Goal · Setup · Success criteria · Eval metrics · Likely failure modes · Advance/revise/abandon decision.**

### Phase 0 — Define the contract (≈0.5 day)
- **Goal:** lock the RL boundary, action schema, observation schema, reward, metrics, and eval seed band.
- **Setup:** write specs (this doc) + freeze interfaces against `plan_assignments`/`intents_to_moves`.
- **Success:** schemas reviewed; eval seeds reserved; throughput target set from §5.
- **Failure modes:** ambiguous action/obs spec; eval seeds leak into training.
- **Decision:** proceed once interfaces are stable.

### Phase 1 — Env wrapper + masked-random validation (≈1–2 days)
- **Goal:** vectorized Gym wrapper; structured action → intents → moves; correct masking.
- **Setup:** wrap kaggle env; implement masks; logging; throughput benchmark; **start E2 (faster feature
  path)**.
- **Success:** masked-random policy plays thousands of full games, **zero illegal actions**; measured
  games/hr meets target.
- **Metrics:** rollout games/hr; masked-action counts (should be 0 illegal); crash rate.
- **Failure modes:** mask bugs (DROPPED actions); throughput too low.
- **Decision:** advance only if illegal-action rate is 0 and throughput ≥ target; else fix masks / invest
  more in E2.

### Phase 2 — BC warm-start + 10-turn smoke (≈1–2 days)
- **Goal:** a policy that imitates a strong heuristic and passes smoke objectives.
- **Setup:** dataset of (obs, intent-set) from `main_agent`/`new_agent` self-play; supervised train on T4;
  10-turn "capture nearby neutral" RL smoke on top.
- **Success:** BC policy **matches the teacher within a few %** on held-out seeds; overfits a tiny scenario;
  captures obvious neutrals.
- **Metrics:** BC top-1/top-k action accuracy; smoke win rate vs `old_top`; value explained variance.
- **Failure modes:** BC underfits (action space too coarse / features wrong); smoke collapses to no-op.
- **Decision:** advance if BC ≈ teacher; else fix action/obs representation (do **not** proceed to PPO on a
  broken representation).

### Phase 3 — 40-turn opening curriculum + PPO online (≈2 days)
- **Goal:** PPO improves the BC policy on openings/expansion + early concentration.
- **Setup:** PPO from BC init; potential-based reward; opponents = BC-anchor + `old_top` + recent self.
- **Success:** **beats `main_agent` on 40-turn position eval**; concentration metric rises; no collapse.
- **Metrics:** prod share @40; capture efficiency; concentration; entropy/KL.
- **Failure modes:** policy drifts off BC and regresses; entropy collapse; reward gaming (farming).
- **Decision:** advance if PPO ≥ BC and trending up; else tune reward/entropy/clip or revert toward BC.

### Phase 4 — 100-turn transition (≈1–2 days)
- **Goal:** carry openings into mid-game without losing tempo.
- **Setup:** horizon 100 mixed with 40; introduce historical-checkpoint opponents + Elo.
- **Success:** beats `main_agent` on 100-turn eval; Elo rising vs league.
- **Metrics:** win rate vs `main_agent`; mid-game prod share; defense success.
- **Failure modes:** mid-game fragmentation re-appears; forgetting openings.
- **Decision:** advance if mid-game holds; else add snapshot drills (Phase 5 tooling early).

### Phase 5 — 200-turn strategic + self-play population + snapshots (≈2–3 days)
- **Goal:** robust mid/late strategy; **closing & defense via snapshot starts**.
- **Setup:** PFSP league; horizon 200 mixed; mid-game snapshot curriculum (needs §14.5); exploiters.
- **Success:** **beats `main_agent` decisively** (≥ ~60–65% on held-out seeds, Wilson CI clears 50%);
  improved finishing & comeback.
- **Metrics:** win rate vs `main_agent` (CI); finishing %; comeback %; Elo; concentration.
- **Failure modes:** strategy cycling; can't close (stalls to horizon); snapshot reset unavailable.
- **Decision:** advance if it clears `main_agent` with CI; else address closing (snapshots/reward) or league
  composition.

### Phase 6 — Full 500-turn (≈2–3 days)
- **Goal:** full-length competence; attempt to close the gap to `new_agent`.
- **Setup:** horizon 500 mixed with shorter; full league; value bootstrap + win-prob proxy at truncation.
- **Success:** **clearly beats `main_agent`** at 500 turns; **measurably narrows the gap to `new_agent`**
  (stretch: ≥ ~50%).
- **Metrics:** win rate vs `main_agent` and `new_agent` (held-out, CI); game length; finishing.
- **Failure modes:** sample budget exhausted before 500-turn credit assignment converges (the §5 risk).
- **Decision:** advance/ship vs `main_agent`; treat `new_agent` parity as continue-or-extend.

### Phase 7 — 4-player + league eval (≈2 days, likely beyond the 2-week core)
- **Goal:** extend to 4p with ranking/survival reward and anti-kingmaking.
- **Setup:** 4-seat self-play (4× trajectories); 4p curriculum + snapshots; perspective relative slots.
- **Success:** positive avg rank vs `main_agent` in 4p; no kingmaking pathologies in replays.
- **Metrics:** avg 4p rank; survival time; head-to-head vs `main_agent` seats.
- **Failure modes:** 2p→4p non-transfer; kingmaking; coalition blind spots.
- **Decision:** advance if 4p rank beats `main_agent`; else add 4p-specific reward/curriculum.

### Phase 8 — Final benchmark + packaging (≈1 day)
- **Goal:** headline numbers vs held-out `new_agent` + historical checkpoints; ship `submission.py`.
- **Setup:** large fixed-seed eval (≥600 games, paired/side-swapped); package weights into single-file
  submission; verify < 1 s/turn (§14.8).
- **Success:** documented win rates with CIs; submission runs within timeout.
- **Metrics:** final win-rate table + CIs across opponents and horizons.
- **Failure modes:** submission too slow / torch unavailable in submit env; eval variance too high.
- **Decision:** ship if it beats `main_agent` with CI and meets the timeout.

---

## 16. Key risks & mitigations

| Risk | Severity | Mitigation |
|---|---|---|
| **CPU rollout bottleneck** (primary) | High | E2 feature speedup; small model; max vCPU parallelism; BC warm-start to cut steps needed; consider cloud CPU box. |
| Sample inefficiency from long horizons | High | Horizon curriculum; GAE + value bootstrap; potential shaping; snapshot starts; position→win-prob proxy. |
| Overfitting to short-horizon greed | Med | Mix long horizons; potential-based (policy-invariant) shaping; judge on win rate. |
| Strategy cycling in self-play | Med | PFSP; keep historical checkpoints; Elo monitoring; exploiters. |
| Degenerate no-op / all-in / scatter | Med | Degeneracy monitors; entropy control; per-launch cost; capture-only reward. |
| Bad action-space design | High | Validate via BC accuracy in Phase 2 before PPO; factorized + masked + autoregressive. |
| Poor reward shaping / gaming | High | Potential-based shaping; evaluate on win rate not shaped return; ablate shaping late. |
| Misleading eval (too few seeds) | Med | ≥600 paired seeds for headlines; Wilson CIs; held-out band. |
| Overdependence on heuristic features | Med | Raw + derived features; ablation phase; don't gate actions on heuristic outputs. |
| 2p→4p non-generalization | Med | Relative-slot perspective; dedicated 4p curriculum; staged. |
| Coordinated multi-source hard to learn | Med | Capture-only reward + concentration metric + (optionally) keep deterministic staging net; snapshot drills on contested captures. |
| Learning *when to abandon* | Med | Potential-based net-position reward makes sacrifice emergent; snapshot drills on losing positions. |
| Closing won games | High | Snapshot starts from ahead-but-open positions; finishing metric in eval; terminal reward dominance. |
| Prior attempt failed (calibration) | — | Full strategic surface (real leverage) + potential reward + BC + concentration curriculum directly address why the re-ranker learned nothing. |
| Submission timeout / torch in submit env | Med | Small model; verify < 1 s/turn early (§14.8); single-file packaging. |
| Engine reset-from-state missing | Med | Scope a state-injection patch early; if infeasible, drop snapshot curriculum and lean on full-game self-play (slower closing learning). |

---

## 17. What I need from you before coding (summary)

Resolved: **§14.1 BC seed** (main_agent, anti-overfit protocol), **§14.3 goal** (maximize capability; success
= emergent watchable strategy + win rate), **§14.4 coordination** (drop `strike_group`, emergent), **§14.5
engine reset** (feasible via state snapshot/restore). Remaining: **§14.2 optional cloud rollout box** (would
accelerate the longer arc), and **§14.6/14.7 feature inputs** — to be finalized by the offline harness's
importance numbers. Everything else has a sensible default here.
