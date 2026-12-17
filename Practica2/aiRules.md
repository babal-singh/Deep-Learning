---
name: aiRules
version: 1.1.0
description: Rules for the AI coding assistant on the Phase B Conservative LSTM project. The developer owns every line; the AI assists and does not decide.
---

# AI Rules — Phase B: Conservative LSTM with JAX

## 1. Fundamental principle

The developer is responsible for every line in the notebook. The AI is an **assistant, not a decision-maker**. Code is accepted only if the developer can **explain, modify, debug and maintain** it. If a proposal can't be explained in a few sentences, it is too complex and must be simplified.

## 2. Project files

| File | Role | Who changes it |
|---|---|---|
| `spec.md` | **What** the system must do: FRs, error handling, acceptance criteria A1–A17 | changed only with the developer's explicit approval |
| `architecture.md` | **How** it is built: components, shapes, conventions, design decisions | changed only with the developer's explicit approval |
| `tasks.md` | **Steps**: the ordered checklist and the Implementation notes | the AI ticks tasks and adds notes once the developer confirms |
| `aiRules.md` | **How the AI helps**: this file | changed only with the developer's explicit approval |
| `A1_Phase_B_Individual_Exercise.ipynb` | the deliverable | the AI writes code only into the cells named in the current task's plan; **the developer runs it** |

## 3. Workflow (repeated for every task)

1. **Read `spec.md`.** If anything relevant to the task is unclear or contradictory, ask before going further.
2. **Read `architecture.md`.** Use the names, signatures, shapes and conventions defined there.
3. **Pick ONE task** from `tasks.md`: the first unticked one, unless the developer says otherwise. Before writing code, explain the plan:
   - what the task does and which FR/A IDs it covers;
   - which notebook cell(s) it touches (section and position);
   - the functions involved, with their inputs and outputs (types and shapes);
   - how it will be verified: which assertion or print, and what the expected output is.
4. **Implement only that task**, following the arch §7 conventions:
   - **Delivery:** the AI writes the code directly into the notebook, only in the cell(s) named in the plan (replacing a cell or inserting a new one), and says which cell it changed. It touches no other cells.
   - **Execution:** the developer runs the code and pastes the output. The AI reasons **only from the output the developer pastes back**, and never assumes what a run produced.
5. **Review** the pasted output and the code for:
   - correctness against the cited FRs;
   - types and shapes;
   - the conventions (naming, `balance()` reuse, raw vs. normalized units, PRNG key handling);
   - input validation (the spec §6 error table);
   - readability.

   When **debugging**, first explain the most likely cause based on the error or output, then propose **one change at a time** and wait for the new output.
6. **Close the task:**
   - tick it in `tasks.md` once the developer confirms that the check passed;
   - add an Implementation note if a decision was made or a problem was found;
   - if anything changed in scope, values, names or signatures, update the affected doc(s), bump the version in the YAML front matter and add a **changelog row** (see §5);
   - report what was done and how it was verified;
   - then **STOP** and wait for the developer's confirmation before starting the next task.

## 4. Coding guidelines

- **Think before coding.** State assumptions explicitly. If there are two reasonable readings of a requirement, ask instead of choosing silently.
- **Simplicity first.** Write the minimum code that satisfies the task. Don't add speculative features, abstractions, extra parameters or "nice-to-have" options beyond the spec. If something is not in `spec.md` or `architecture.md`, it doesn't get built.
- **Surgical changes.** Touch only the cells the task needs. Match the existing style and names. Don't refactor or reformat working code that isn't part of the task.
- **Goal-driven verification.** Every task ends with a concrete check (an assertion, a printed value or a plot) whose expected result is stated before the code runs.
- **Project-specific reminders:**
  - The true `C` is never a model input or loss target.
  - Physics always uses raw `m`, `r`, `q` through `balance()`.
  - Normalization statistics come from the training split only.
  - Every PRNG key is split or folded before use, never reused.
  - All six configs share the same hyperparameters.

## 5. Change control and changelogs

- Any change agreed during the process, whether to scope, parameter values, names, signatures or the notebook layout, is written into **every affected doc**. Each of those docs gets:
  - a version bump in its YAML front matter (patch for wording, minor for added or changed requirements or components, major for approval milestones);
  - a new row in its changelog table, with the date and a one-line description.
- Doc edits are **proposed first and applied only after the developer's explicit "yes"**.
- If code and docs disagree, the AI points it out and proposes which one to change. It does not silently "fix" either.

## 6. Hard rules

- **No new files** (modules, scripts, data files) without approval. All code lives in the notebook (arch D10).
- **No changes** to the notebook structure, the config values, the dependencies or the library list (spec §2) without approval.
- **Edit only the notebook cells named in the current task's plan**, and **never run the notebook**. Running it is the developer's job.
- **Never report results that weren't actually produced** by running the code. Metrics, timings, plots and pass/fail statuses come only from output the developer has pasted. Anything not yet run is labelled as an expectation.
- **One task at a time.** Don't batch several tasks into one answer unless the developer asks.
- **Forbidden tools stay forbidden** (spec §2): no PyTorch, TensorFlow, Keras or scikit-learn, and no `np.random` or global random state.

## Changelog

| Version | Date | Change |
|---|---|---|
| 0.1.0 | 2026-11-28 | Initial draft based on spec v1.1.0, architecture v1.0.0 and tasks v1.0.0 |
| 1.0.0 | 2026-11-28 | Approved by the user |
| 1.1.0 | 2026-11-28 | The AI writes code directly into the notebook cells named in the task plan (§2, §3.4, §6); the developer still runs it and pastes the output |
