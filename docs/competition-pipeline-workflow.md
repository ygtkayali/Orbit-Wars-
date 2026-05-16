# Data Science Competition Pipeline Workflow

A repeatable, adaptive pipeline for tabular ML competitions. The goal is a system where every iteration either moves the score forward or gives you information about why it didn't. No random walks. No chasing noise.

---

## The Core Loop

```
EDA → Baseline → Hypothesis → Ablation → Gate → Promote → Full Run → Submit → Analyse → repeat
```

Each phase has a clear input, a clear output, and a decision rule that determines what happens next. You do not move to the next phase until the current one is done. You do not skip phases.

---

## Phase 0: EDA and Problem Setup

Do this once at the start. Do not skip it. Do it again whenever you are stuck.

**What to produce:**
- Distribution of the target variable. Is it skewed? Are there degenerate values (e.g. all events in one class at a given horizon)?
- Distribution of each feature. Note outliers, nulls, constant columns, high-cardinality categoricals.
- Correlation matrix. Identify which features are near-duplicates.
- The dominant predictor. Run a single-feature model for each column and rank by metric. This tells you where the signal lives before you touch anything else.
- Sample size assessment. How many rows? How many events vs. censored? How many per CV fold? This determines how much you can trust your validation loop.

**Decision rule:** You do not start feature engineering until you know which single feature is most predictive and approximately how large the improvement ceiling is.

---

## Phase 1: Baseline

Establish the floor before building anything.

**What to build:**
- The simplest defensible model on the raw feature set. For tabular survival problems this is regularised logistic regression per horizon (or Cox PH). For classification it is logistic regression. For regression it is ridge.
- Run full CV. Record brier_excl (or your primary metric), C-index, and any secondary metrics.
- Save the OOF predictions and the test submission.

**What to record:**
- Baseline metric value
- Training set size and CV fold sizes
- Whether the metric is trustworthy at this fold size (see ablation reliability note)

**Decision rule:** This is your anchor. Every subsequent experiment must beat this number to be considered. If nothing beats it after several rounds, the baseline is your submission.

---

## Phase 2: Hypothesis Formation

Before writing any code, write the hypothesis.

**Format:**
```
Hypothesis: [feature or change]
Why it should help: [mechanism — what information does it add that the model doesn't already have?]
What it competes with: [which existing feature or model does it overlap with?]
Expected delta: [rough guess — large / medium / marginal]
Redundancy risk: [high / low — does the current stack already encode this?]
```

Do not implement a hypothesis you cannot explain the mechanism for. "It might help" is not a hypothesis.

**Redundancy check before coding:** Ask — does the current feature set already encode this information in some form? If yes, the correct test is swap, not add.

---

## Phase 3: Ablation Study

Test one hypothesis at a time. Register the candidate in the ablation notebook (not in features.py yet), run the experiments, and read the results.

**Structure of each ablation:**
1. Per-feature test vs baseline anchor — does this feature have any signal at all?
2. Bundle test vs full stack — does this feature add signal on top of what already exists?

**Reading results:**

| Delta | Interpretation |
|---|---|
| < −0.005 | Clear signal. Keep. |
| −0.005 to −0.001 | Marginal. Domain logic decides. |
| −0.001 to +0.001 | Noise at this sample size. Do not use CV alone to decide. |
| > +0.001 | Likely harmful. Drop unless there is a strong domain reason to keep. |

**Override conditions:** If the fold size is under ~200 samples per fold, the noise floor is too high to trust marginal results. In this case, defer to domain logic and external evidence (e.g. top competitor usage) over CV delta.

**What to record after ablation:** decision (keep / drop / investigate), delta_excl_degen, any anomalies (e.g. improves 2 folds, hurts 1).

---

## Phase 4: Promotion Gate

A feature passes this gate before it enters features.py and becomes part of the permanent stack.

**Gate criteria (must satisfy at least one):**
- Clear positive delta in bundle test vs full stack (above noise floor)
- Positive delta in per-feature test AND domain logic strongly supports it AND no current feature encodes the same information
- External validation: a top competitor used it and it appears in their public solution

**Gate failure:** Feature stays in the ablation notebook. Document why it failed. Do not delete it — it may become relevant later if the feature set changes.

**Promotion action:**
1. Add builder function to `features.py`
2. Register in `build_feature_family_registry`
3. Add to `FULL_STACK_FAMILIES` in the full pipeline notebook
4. Run full pipeline and record new metrics

---

## Phase 5: Full Run and Submission

Run after every feature promotion or model change. Never submit from the ablation notebook.

**What to run:**
- All model families on the full feature stack (base_model, coxnet/cox, rsf, gbsa, ensemble)
- Save a named submission file for each model family you might submit
- Record metrics in the experiment log

**Submission decision rules:**
- On small test sets (< 200 rows): prefer the model with the best local CV and the lowest complexity. Do not chase public score.
- If local CV and public score disagree by > 2 points: trust local CV.
- Never submit more than 2-3 variations of the same idea. Each submission on a small test set partially overfits you to the public split.
- Record your reasoning for every submission you make.

**What to save:**
- The submission file with a descriptive name (e.g. `lr_full_stack_v3.csv`)
- The local CV metrics at the time of submission
- The public score after submission
- A one-line note on what changed from the previous submission

---

## Phase 6: Analysis

After each submission, before starting the next iteration:

**Ask:**
- Did public score move in the same direction as local CV? If not, why not?
- Did the change that was supposed to help actually help? If yes, understand the mechanism. If no, understand why it failed.
- Is there a pattern in what is and isn't working? (e.g. all feature engineering is failing → stop and do EDA; all model changes are failing → the ceiling is in the features)
- Am I at the ceiling for this feature set? If LR and Coxnet produce identical results, the relationship is linear and you have captured it. Further model complexity won't help.

**When to go back to EDA:**
- Three consecutive iterations fail to improve
- You have run out of hypothesis ideas
- Local CV is stable but public score is volatile (distribution shift signal)
- You don't understand why the best model works

---

## When Stuck

Stuck means: you don't know what to try next, or everything you try is making things worse.

**Diagnostic sequence:**

1. **Is your validation trustworthy?** Check fold size. If < 150 samples per fold, your CV cannot detect improvements < 0.005. You may not be stuck — you may just have a broken instrument.

2. **Have you saturated the feature set?** Run single-feature importance (LR coefficients or RSF permutation importance). If the top 3 features explain > 90% of the model's predictions, adding more features of the same type won't help. You need a different signal source.

3. **Have you tried the opposite direction?** If you've been adding features, try removing some. If you've been making the model more complex, try making it simpler. If you've been engineering interactions, try raw columns only.

4. **Go back to EDA.** Look at the errors. Which specific cases is the model getting wrong? Is there a pattern (e.g. all mispredicted cases have a specific feature range)? The answer to what to try next is usually in the residuals.

5. **Accept the ceiling.** Some problems have a natural ceiling given the available features. If you have tried all reasonable feature families and the best model is LR with a stable metric, you are probably at the ceiling. Hold the best result and stop.

---

## Code Architecture Principles

The pipeline is designed for plug-and-play experimentation. These rules keep it that way.

**Feature families are the unit of experimentation.** Each family is a named, registered unit with a builder function. The builder takes `(train_sessions, sessions)` and returns a DataFrame. It must:
- Compute everything from the two DataFrames passed to it (no globals, no side effects)
- Compute quantiles and statistics from `train_sessions` only (not `sessions`) to prevent leakage
- Be self-contained — removable without touching other families

**Ablation notebook is the sandbox.** New features live here first. They are registered inline, tested, then either promoted to `features.py` or discarded. The ablation notebook stays runnable top-to-bottom.

**`features.py` is the promoted stack.** Only features that have passed the gate live here. It is the ground truth of what is in production.

**Full pipeline notebook is the comparison and submission stage.** It imports from `features.py` and runs the model comparison. It does not contain feature builder code.

**One change per commit.** When promoting a feature, the commit contains exactly: the addition to `features.py`, the update to `FULL_STACK_FAMILIES`, and the updated experiment log. No bundling unrelated changes.

---

## Dataset-Size Adaptive Rules

The pipeline adapts based on how many training rows you have.

| Training rows | CV strategy | Ablation threshold | Model strategy |
|---|---|---|---|
| < 300 | 3-fold, report all folds | 0.005 minimum delta | Regularised linear first; trees only if linear clearly fails |
| 300–1000 | 5-fold | 0.002 minimum delta | Both linear and tree; compare rigorously |
| 1000–5000 | 5-fold + OOF | 0.001 minimum delta | Trees competitive; ensemble worth trying |
| > 5000 | 5-fold + OOF | 0.0005 minimum delta | Full model family comparison; ensemble usually wins |

For survival problems specifically: if all events occur within the longest horizon (degenerate horizon), exclude that horizon from the primary metric and flag it in the experiment summary.

---

## Iteration Checklist

Before starting each new iteration:

- [ ] I have a written hypothesis with a mechanism
- [ ] I have checked that this hypothesis is not redundant with the current stack
- [ ] I know what delta would convince me to keep vs drop this feature
- [ ] My ablation anchor is the current full stack, not the baseline
- [ ] I am changing one thing at a time

Before each submission:

- [ ] This came from the full pipeline, not the ablation notebook
- [ ] I have recorded the local CV metrics
- [ ] I understand why I expect this to beat the previous submission
- [ ] I have saved the file with a descriptive name
