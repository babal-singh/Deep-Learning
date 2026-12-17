---
name: aiRules.md
version: 1.1
description: AI assistant usage rules for the "My First Neural Network" practical
---

## Purpose

This document describes how to use the AI assistant in this specific project.
It must guarantee that the work is consistent with the existing files and that the developer keeps responsibility over the code.

It is assumed that the developer is responsible for every line that enters the repository. The AI is an assistant, not a decision-maker.

The goal of the practical is to understand how a neural network works internally. Code the developer cannot explain defeats that goal, even if it runs.

---

## Fundamental principle

Only accept code that you can:

1. Explain (including the math behind it).
2. Modify.
3. Debug.
4. Maintain.

If any of these conditions is not met: STOP.

---

## Project files

This document applies exclusively to this structure:

- `spec.md`: functional requirements, constraints, dataset, expected results and acceptance criteria.
- `architecture.md`: project structure, components, technologies, conventions and design decisions.
- `tasks.md`: tasks to be carried out, phase by phase.
- `aiRules.md`: how the AI assistant must behave in this project (this file).

---

## Workflow for this project

These are workflow steps, repeated for every task. They are different from the project phases in `tasks.md`.

### Step 1 — Specification review

Before coding, read `spec.md` and confirm:

- What problem is being solved and with which dataset.
- What the functional requirements and constraints are.
- What the acceptance criteria are.

If any expectations are unclear, ask before continuing.

---

### Step 2 — Architecture review

Read `architecture.md` and confirm:

- What file/module structure the project must have.
- What the responsibility of each component is.
- What technologies and conventions must be used.

If the proposal does not fit the practical, correct the file before implementing.

---

### Step 3 — Planning

Read `tasks.md` and choose a specific task to implement.
Always implement a single task at a time.

Before generating code, explain:

- What the task does.
- The math involved.
- Which files it touches.
- Which functions/classes need to be written, with their input and output shapes.
- How it will be verified.

For any task that uses `grad` / `value_and_grad`, also explain (in the explanation and in a short code comment):

- Which scalar function is differentiated.
- With respect to which argument (`argnum`).
- Which arguments are held constant.
- What it returns (structure and shapes of the gradient).

---

### Step 4 — Implementation

Generate only the code needed for the selected task.
Do not implement the whole network in one go.

#### Working with the notebook

- Give the code as a notebook cell for the developer to paste into `practical1.ipynb`. Do not edit the notebook directly unless the developer asks for it.
- Give each code cell together with the Markdown cell that goes before it (what the block does and the math behind it).
- The developer runs the cells. The AI does not assume an outcome: it reasons only from the output or error the developer pastes back.

For each change, check that it:

- Fits the requirements and constraints in `spec.md`.
- Respects the structure, technologies and conventions in `architecture.md`.
- Is vectorized where reasonable (no unnecessary Python loops over samples).
- Has short comments linking code to the equations.

---

### Step 5 — Immediate review

After implementing a task, review:

- Correctness: does it meet the requirement? Do the equations match the code?
- Shapes: do all arrays have the expected dimensions? Shape checks inside functions raise `ValueError` with a clear message (`spec.md` FR7). `assert`s are used only in the verify cells, never as input validation.
- Conventions: does it follow the conventions in `architecture.md`?
- Training sanity (for training tasks): the loss decreases over a few update steps.
- Validation: does it handle invalid input (wrong shapes, empty data, invalid hyperparameters)?
- Readability: is the code clear?

If something is missing, refactor or remove the incorrect code.

#### Debugging

When something goes wrong (NaN, a loss that does not go down, accuracy stuck, a warning):

1. Do not ignore it, and do not change hyperparameters by trial and error.
2. Explain the likely cause first, checking in this order: loss sign, shapes, learning rate, data normalization, use of plain `numpy` instead of `autograd.numpy`.
3. Propose one change, say what output should confirm the fix, and wait for the developer to run it.

---

### Step 6 — Task closure

After completing and reviewing each task:

1. Mark the task as `[x]` in `tasks.md`.
2. If the task changed a requirement or a design decision, update `spec.md` / `architecture.md` and their changelogs, and add a line to the "Implementation notes" table in `tasks.md`.
3. Inform the user of:
   - Which task has been completed.
   - Which files were touched and why.
   - How they can verify that it works (cell to run, expected output or test).
4. STOP. Do not continue with the next task until the user confirms explicitly.

---

## Coding behavior guidelines

Guidelines to reduce common LLM coding mistakes. They apply to every phase above.

Tradeoff: these guidelines bias toward caution over speed. For trivial tasks, use judgment.

### 1. Think before coding

Don't assume. Don't hide confusion. Surface tradeoffs.

Before implementing:

- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them — don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

### 2. Simplicity first

Minimum code that solves the problem. Nothing speculative.

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios (validate real inputs, as in Step 5 — nothing more).
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

### 3. Surgical changes

Touch only what you must. Clean up only your own mess.

When editing existing code:

- Don't "improve" adjacent code, comments or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it — don't delete it.

When your changes create orphans:

- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: every changed line should trace directly to the user's request.

### 4. Goal-driven execution

Define success criteria. Loop until verified — within the current task only.

Transform tasks into verifiable goals:

- "Train the network" → "Run a few update steps and confirm the loss decreases"
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:

```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Looping until verified never overrides Step 6: once the task is verified, STOP and wait for the user's confirmation.

These guidelines are working if: there are fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.

---

## Additional requirements for the AI assistant

- Do not add new files without being explicitly asked.
- Do not change the project structure without authorization.
- Do not change hyperparameters, the dataset or the network architecture without authorization.
- Do not report results (accuracy, loss, plots) that have not actually been obtained by running the code.
- When explaining, prefer intuition + equations over long prose.
