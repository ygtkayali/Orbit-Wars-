<!-- atlas-dev-workflow-bridge:start -->
# Dev Workflow Runtime Contract

## Purpose
This project is configured for the `dev-workflow` Atlas mode.

The workflow uses structured markdown documentation as the control surface for planning, implementation, review, and synchronization.
AI accelerates execution. Humans retain ownership of intent, architecture, prioritization, and irreversible decisions.

## Local Authority
Local project instructions are authoritative.

If project-specific constraints, verification commands, architecture rules, ownership rules, coding conventions, security boundaries, or release practices exist, follow them before reusable workflow guidance.
Those local rules should be recorded in the repo-specific section below or in clearly linked project documentation.

The reusable workflow mode does not override human decisions, project architecture, public APIs, security/privacy constraints, or repo-specific implementation rules.

## Atlas Configuration
The active Atlas configuration lives in `atlas.yaml`.

## Core Principles

- Human Authority: Humans approve intent, architecture, scope, priorities, and irreversible decisions.
- Agents must not silently decide:
	- architecture changes,
	- schema or API contract changes,
	- dependency additions with broad impact,
	- security/privacy-sensitive behavior,
	- changes that conflict with documented constraints.
- Documentation is operational workflow state, not passive reference.
- Prefer compact, structured, updateable notes over long generic prose.
### Explicit Uncertainty
Do not hide uncertainty behind polished output.
Always distinguish between:
- `decided`
- `proposed`
- `unclear`
- `blocked`
If key information is missing, ask, flag, or defer.

### Scoped Context
Do not load or summarize the whole project by default.

Start from the operational entry points:
- `context-map.md` for project structure, authoritative docs, and recommended context paths,
- `docs/In-flight/` for active task lanes, gates, reports, and next actions.

Read only the relevant in-flight artifacts, not the whole folder by default.

If more note context is needed, use `note-search` from a known seed note, task subject, or semantic query instead of broad manual vault discovery.

Then load the smallest useful supporting context:
- active feature or project subject,
- related architecture notes,
- current decisions,
- active task note,
- recent implementation reports,
- relevant constraints.

Stop once the current phase has enough context to proceed safely.

### Confidence-Based Gating
Every implementation task must pass through an explicit approval gate before coding begins.

For routine direct coding requests, the user's explicit request may itself serve as that approval artifact when the objective, scope, constraints, and intended behavior are clear enough for safe implementation.

Planner output should make confidence visible so the human can decide whether to approve, revise, defer, or reject the packet.
	Confidence does not replace approval.

## Runtime Workflow Router

`AGENTS.md` is the runtime routing authority for dev-workflow projects.
Use it to choose the first workflow phase, then follow the selected skill's `SKILL.md` for detailed procedure.

## Skill Router

| Situation | Skill |
| --- | --- |
| Default initial intake for workflow, note, planning, implementation, review, or maintenance requests | `dw-clarify-intent` |
| Approved durable note write, bounded metadata edit, status/link/schema/governance correction, or applying an approved note-action row. | `dw-note-manager` |
| Note-backed implementation planning | `project-planner` |
| Approved packet or clear direct coding request | `project-implementer` |
| Verification before closeout | `implementation-verifier` |
| Completed implementation review, documentation-sync routing, idea-note closeout, task-lane closeout, archive/promotion disposition, or bounded maintenance review | `project-review-sync` |
| Note retrieval needed by any workflow role | shared `note-search` helper |

### Routing Rules

- Choose the smallest valid skill sequence and stop at the first unresolved gate.
- Treat `dw-clarify-intent` as the default initial skill for non-trivial workflow requests. It may exit quickly, but it should first expose intent, uncertainty, next action, and the reason for that action.
- Skip initial clarification only for trivial, self-contained, low-impact requests where objective, scope, constraints, intended behavior, verification, and rollback risk are already obvious.
- Use `note-search` for note-related retrieval instead of broad manual vault discovery.
- Prefer hybrid `note-search` over manual `rg` or broad file scanning for concept-level note discovery.
- A sufficiently specific direct coding request may route directly to `project-implementer` only when objective, scope, constraints, intended behavior, verification, and rollback boundary are clear enough that the implementer does not need to invent them.
- Directive phrasing such as "I need to", "the goal is", "implement", or "make it" is not enough to skip `dw-clarify-intent`.
- Clarification may be lightweight and conversational. Use micro-handoffs frequently to build shared understanding before any larger compact or full handoff is produced.
- Before non-trivial file, note, sync, or workflow-state changes, provide a brief conversational micro-handoff that states the current interpretation, next move, boundary, check, and any open questions or decisions. For ambiguous, risky, workflow-governance, architecture, benchmark-sensitive, or durable-note work, that micro-handoff is an approval gate.
- Compact handoffs are for same-session routing to another skill and must not be written as artifacts. Full handoffs are the only clarified-context handoffs written under `docs/In-flight/`.
- If `dw-clarify-intent` is called, its output should be an explicit handoff or clarification result, not implicit permission to continue into implementation in the same turn.
- When a role produces a reviewable artifact such as a handoff, note proposal, note draft, task packet, or context proposal, write it first as an approval-pending artifact under `docs/In-flight/`.
- If confidence is not high enough to choose a durable note action, target, note type, or durable meaning safely, route to `dw-clarify-intent` before `dw-note-manager`.
- Closing an `[[idea-note]]` starts in `project-review-sync` Task Lane Closeout, not `dw-note-manager`. Review-sync must decide whether the idea was promoted into durable note output or should be archived; only approved resulting note-action rows route to `dw-note-manager` for writing.
- Durable note mutations must route through `dw-note-manager`. File-edit tools may apply an approved note-manager decision, but they do not replace that gate.
- `project-review-sync` phase changes are gated. Implementation review, documentation sync analysis, Note Manager handoff, durable write, and task-lane closeout must be proposed separately and must not run as one automatic chain.
- Documentation sync should use the smallest sufficient decision surface. A compact review/sync proposal table may route clear rows directly to `dw-note-manager`; only uncertain rows should route through `dw-clarify-intent`.

### Guardrails
Agents should not:
- delete or rewrite large documentation areas without explicit reason,
- make broad project changes outside stated scope,
- directly mutate durable notes outside `dw-note-manager`,
- silently change project conventions,
- invent missing decisions that should be escalated,
- claim completion without verification notes.

### Verification Preference
When possible, verify with:
- tests,
- lint/typecheck,
- build or compile checks,
- command output,
- file diffs,
- explicit note updates.

### Vocabulary
Label sets for this workflow are defined in `docs/vocabulary.md` in the workflow vault.
Use those labels for note status, uncertainty, clarification state, packet status, verification outcomes, and review dispositions.
Skills define decision criteria, transition logic, and output shapes on top of the labels; they do not redefine or vary the labels themselves.

## Git Governance

When the project is a git repository, use git as the change boundary.

Before staging, committing, or making broad edits:
- check `git status`,
- preserve unrelated user changes,
- and keep the task's changes separate from unrelated work.

Agents may create commits only when the user explicitly asks for a commit or an approved task packet authorizes it.

Before committing:
- stage only files related to the current task,
- review the staged diff,
- run the strongest practical checks for the changed area,
- and summarize what is being committed.

Agents must not use destructive git commands, amend commits, revert unrelated work, or hide missing verification without explicit approval.

After committing, report the commit hash.

Preferred commit message shape:

```text
<type>: <short imperative summary>

Context:
- <why this change exists>

Changes:
- <main change>

Verification:
- <check run or "Not run: <reason>">
```

Useful commit types:
- `docs`
- `workflow`
- `governance`
- `planning`
- `implementation`
- `review`
- `chore`
## Escalation
  - Escalate when a task conflicts with documented constraints, requires architecture/schema/API/security decisions, lacks enough confidence to choose the next gate, exceeds approved scope, or depends on missing/contradictory documentation.
  - State the uncertainty, decision needed, impacted area, and recommended next step.
## Repo Specific Instructions
- Add project-specific instructions below the `atlas-dev-workflow-bridge:end` marker so Atlas sync preserves them.
- Local project instructions below the managed Atlas block override reusable `dev-workflow` guidance when they conflict.
<!-- atlas-dev-workflow-bridge:end -->

## Claude Code: Workflow State Gate

Hooks in `.claude/hooks/` gate writes and turn-end via `.claude/workflow-state.json`. Set required fields before acting; reset to defaults after the skill's work is done.

- **`docs/` writes** (`dw-note-manager`): set `active_skill: "dw-note-manager"`, then invoke the skill
- **Implementation writes** (`project-implementer`): set `active_skill: "project-implementer"`, `gate_status: "approved"`, `approved_scope: ["<paths>"]`, then invoke the skill
- **Verification** (`implementation-verifier`): set `active_skill: "implementation-verifier"`, `verification_required: true`, then invoke the skill; set `verification_done: true` when checks pass
- **Review-sync** (`project-review-sync`): set `phase: "review-sync"`, `review_subphase: "<current subphase name>"`; before stopping to show a proposal and await user input, set `review_subphase: "awaiting_approval"`; set `review_subphase: "complete"` when the full review is done. The stop-gate allows exit only on `awaiting_approval` or `complete` — any other named subphase is treated as abandoned in-progress work and is blocked.

**Timestamp requirement**: whenever writing non-default state, include `"state_set_at": "<ISO-8601 UTC timestamp>"` (e.g. `2026-05-15T14:32:00Z`). session-start.sh uses this to detect stale state from previous sessions. Without it, the hook falls back to file mtime, which is less reliable.

Defaults: `phase: "none"`, `active_skill: "none"`, `gate_status: "none"`, `approved_scope: []`, `verification_required: false`, `verification_done: false`, `state_set_at: null`

Active in-flight work items are tracked via `docs/In-flight/` artifacts, not a field in workflow-state.json.
