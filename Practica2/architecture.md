---
name: architecture
version: 1.3.0
description: How the Phase B notebook is built. Covers notebook layout, components, data flow, model designs, conventions and design decisions, all traceable to spec.md v1.1.0.
---

# Architecture — Phase B: Conservative LSTM with JAX

## 1. File structure

```
Practica2/
├── A1_Phase_A_Group_Exercise.ipynb      # Phase A handout. Not modified, not part of this work
├── A1_Phase_B_Individual_Exercise.ipynb # THE deliverable: all code, plots, metrics and answers
├── spec.md                              # what the system must do (FRs, acceptance criteria)
├── architecture.md                      # this file: how it is built
├── tasks.md                             # ordered, verifiable implementation steps
└── aiRules.md                           # how the AI assistant works on this project
```

All code lives in the notebook. There are no `.py` modules or extra files.

## 2. Technologies

| Library | Used for | Must **not** be used for |
|---|---|---|
| `jax`, `jax.numpy` | arrays, PRNG keys (`PRNGKey`, `split`, `fold_in`, `permutation`), `jax.lax.scan` (mass roll-forward), `jax.jit`, `jax.value_and_grad` | — |
| `flax.linen` | `nn.LSTMCell`, `nn.RNN`, `nn.Dense`, `nn.softplus`, `nn.Module` / `@nn.compact` | high-level training helpers (`flax.training.*`); the training loop is written by hand |
| `optax` | `optax.adam(LEARNING_RATE)`, `apply_updates` | schedulers, gradient clipping or any extra transform (it would break identical conditions unless applied to all models; not in the spec) |
| `numpy` | converting final results to host arrays for printing and plotting; storing per-epoch losses | **any randomness** (`np.random`), or computations that feed training |
| `matplotlib` | all figures (O2, O3, O5, O6, O7) | — |
| `time` | wall-clock training time (`time.time()`) | — |

## 3. Core design

### 3.1 Shared building blocks

```
xs_norm (B,T,6) ──► LSTMBackbone ──► h (B,T,H)        H = HIDDEN_SIZE = 32
                    nn.RNN(nn.LSTMCell(features=H))
```

`balance(m, r, q) = (m + r) - q` is the **only** place where the known part of the mass balance is computed. It works on raw units, has shape `(B,T)` and is reused by the H and R models, the S physics loss and the physical-error metric. See §7.3 for why it must be one shared function.

### 3.2 The four models

```
B  ConventionalLSTM          S  SoftConstraintLSTM
   xs ─► Backbone ─► h          xs ─► Backbone ─► h ─┬─► Dense(1) ─► z ─► z·y_std + y_mean = m̂
   h ─► Dense(1) ─► z                                 └─► Dense(1) ─► ĉ   (unconstrained, raw units)
   m̂ = z·y_std + y_mean

H  ConservativeLSTM          R  ResidualCorrectionLSTM
   xs ─► Backbone ─► h          xs ─► Backbone ─► h ─┬─► Dense(1) ─► softplus ─► ĉ ≥ 0
   h ─► Dense(1) ─► softplus ─► ĉ                    └─► Dense(1) ─► δ   (unconstrained)
   m̂ = balance(m,r,q) − ĉ       m̂ = balance(m,r,q) − ĉ + δ
```

| Model | `__call__` arguments | Returns (each `(B,T)`, float32) | Key equation |
|---|---|---|---|
| `ConventionalLSTM(hidden_size, y_mean, y_std)` | `xs_norm` | `m_pred` | `m̂ = y_std·Dense(h) + y_mean` |
| `SoftConstraintLSTM(hidden_size, y_mean, y_std)` | `xs_norm` | `m_pred, c_hat` | `m̂ = y_std·Dense_m(h) + y_mean`; `ĉ = Dense_c(h)` |
| `ConservativeLSTM(hidden_size)` | `xs_norm, m_phys, r_phys, q_phys` | `m_pred, c_hat` | `ĉ = softplus(Dense(h))`; `m̂ = balance − ĉ` |
| `ResidualCorrectionLSTM(hidden_size)` | `xs_norm, m_phys, r_phys, q_phys` | `m_pred, c_hat, delta` | `ĉ = softplus(Dense_c(h))`; `δ = Dense_δ(h)`; `m̂ = balance − ĉ + δ` |

B and S use an **output de-normalization** with `y_mean` and `y_std`. These are scalars from `Y_tr`, stored as module fields. They form a fixed affine layer, so it adds no physical structure. See decision D1.

### 3.3 Losses (all in raw mass units²)

| Config | Loss on a batch |
|---|---|
| B | `mean((m̂ − y)²)` |
| S(λ) | `mean((m̂ − y)²) + λ · mean((m̂ − balance(m,r,q) + ĉ)²)` |
| H, R | `mean((m̂ − y)²)` on the reconstructed `m̂` |

### 3.4 Batch format

Every loss and every prediction call receives a `batch` dict. All arrays are float32 and `B` is the batch size:

| Key | Shape | Units |
|---|---|---|
| `"xs"` | `(B,T,6)` | normalized |
| `"y"` | `(B,T)` | raw `m(t+1)` |
| `"m"`, `"r"`, `"q"` | `(B,T)` | raw |

## 4. Data flow

```
PRNGKey(SEED)
   │ split ──► k_data, k_init, k_shuffle
   ▼
generate_data(k_data) ──► X (400,480,6) raw,  Y (400,480),  C (400,480) ──► diagnostics only (O2, O6)
   │
   ▼  split by sequence: [:300] / [300:]
X_tr, Y_tr ─────────────┬──────────────────────────► x_mean, x_std (6,),  y_mean, y_std (scalars)
X_te, Y_te              │
   │                    ▼
   │      norm_x ──► Xn_tr (300,480,6), Xn_te (100,480,6)
   │      raw m,r,q = X_*[..., 0:3]   (kept, never normalized)
   ▼
Xn_tr, raw m,r,q (extras_tr), Y_tr ──► train_model(model, init_params[...], loss_fn, k_shuffle, ...)  ×6 configs
                                │  per epoch: epoch_batches(k_shuffle, epoch, n) → batch dicts (§3.4) → jitted step
                                │  (make_batch builds the full test_batch and the check batches)
                                ▼
                      trained params, losses (300,), train_time
                                │
                                ▼
                      predict(model, params, test batch) ──► m̂, ĉ, δ  (100,480)
                                │
                                ▼
                      compute_metrics ──► MSE, MAE, phys_err ──► O4 table, O5/O6 plots
                                │
run_ablation(ABLATION_SIZES) ───┘ (first n train seqs, same init/shuffle keys, same test set) ──► O7, O8
```

## 5. Notebook layout (sections → tasks.md phases)

| Notebook section | Content added | tasks.md phase |
|---|---|---|
| §0 Environment setup | the existing import cell, plus a **config cell** holding every §3.2 spec parameter and the root key | Phase 0 |
| §1–§3 (intro, background, scenario) | unchanged | — |
| §4 Task 5.1 | `generate_data`, assertion cell (FR1), sanity plot (O2) | Phase 1 |
| §4 Split and normalize | split, `norm_x`, `y_mean`/`y_std`, `make_batch`, assertion cell (FR2) | Phase 2 |
| §5 Task 5.2 | `balance`, `check_shapes`, `LSTMBackbone`, `ConventionalLSTM` | Phase 3 |
| §6 Task 5.3 | `SoftConstraintLSTM`, `ConservativeLSTM`, `ResidualCorrectionLSTM`, model shape/constraint checks (A6, A7) | Phase 3 |
| §7 Task 5.4 | `predict`, `make_train_step` (given), `make_loss`, `train_model`, `CONFIGS`, training of 6 configs, loss plot (O3) | Phase 4 |
| §8 Metrics | `compute_metrics`, metrics table (O4), comparison plots (O5, O6) | Phase 5 |
| §8b Low-data ablation (new heading directly after §8) | `run_ablation`, table (O8), plot (O7) | Phase 6 |
| §8c Error-handling demo (new heading) | one `try/except` per row of the spec's §6 table | Phase 7 |
| §9 Reflection | five markdown answers (O9) | Phase 7 |
| §11 Before you submit | checklist ticked | Phase 8 |

## 6. Components

| Name / signature | Input → output | FRs | Phase |
|---|---|---|---|
| config cell | — → constants `SEED … ABLATION_LAMBDA`, `ROOT_KEY` and the key scheme of §7.4 | §3.2, FR10.1, FR10.2 | 0 |
| `generate_data(key, n_seq=N_SEQ, T=T)` | PRNG key → `X (n,T,6)`, `Y (n,T)`, `C (n,T)` float32 | FR1.1–FR1.8 | 1 |
| `validate_n_train(n_train, n_seq=N_SEQ)` | `int`s → `None` or `ValueError` if `n_train ∉ [1, n_seq − 1]`; a function so the §8c demo can call it with a bad value | spec §6 row 2 | 2 |
| `compute_x_stats(X_train)` | `(n,T,6)` raw → `x_mean, x_std` `(6,)`; `ValueError` if a feature has zero std; a function so the §8c demo can call it with a constant feature | FR2.2, spec §6 row 3 | 2 |
| split cell | `X, Y, C` → `X_tr/X_te`, `Y_tr/Y_te`, `C_tr/C_te` (first `N_TRAIN` / rest), `x_mean`, `x_std`, `y_mean`, `y_std` | FR2.1, FR2.2 | 2 |
| `norm_x(x)` | `(…,6)` raw → `(…,6)` normalized with train `x_mean`, `x_std` | FR2.2, FR2.3 | 2 |
| `make_batch(Xn, X, Y, idx=None)` | arrays (+ optional indices) → batch dict (§3.4) | FR2.4 | 2 |
| `balance(m, r, q)` | `(B,T)`×3 → `(B,T)`, `(m + r) − q` | FR4.2, FR5.3, FR6.3, FR8.1 | 3 |
| `check_shapes(xs, *phys)` | arrays → `None` or `ValueError` | §6 rows 4–5 | 3 |
| `LSTMBackbone(hidden_size)` | `(B,T,6)` → `(B,T,H)` | FR3.1, FR4.1, FR5.1, FR6.1 | 3 |
| `ConventionalLSTM` | see §3.2 | FR3.1 | 3 |
| `SoftConstraintLSTM` | see §3.2 | FR4.1 | 3 |
| `ConservativeLSTM` | see §3.2 | FR5.1–FR5.3 | 3 |
| `ResidualCorrectionLSTM` | see §3.2 | FR6.1–FR6.3 | 3 |
| A6 cell: `model_specs`, `init_params` | `model_specs = {"B"\|"S"\|"H"\|"R": (model, init index, takes raw m,r,q)}`; `init_params[name]` from `fold_in(k_init, i)`. Reused by the training loop and `run_ablation`, so every run of a model class starts from the same parameters | A6, FR4.3, FR9.2 | 3 |
| `predict(model, params, batch)` | → dict `{"m_pred", "c_hat"?, "delta"?}`, each `(B,T)`; hides the different call signatures | FR8, FR9 | 4 |
| `make_loss(model, lam=None)` | → `loss_fn(params, batch) -> scalar`; `lam=None` gives plain MSE, a float gives the S loss; `lam < 0` raises `ValueError` | FR3.2, FR4.2, FR5.4, FR6.4 | 4 |
| `make_train_step(loss_fn, optimizer)` | (given in notebook) → jitted `step(params, opt_state, batch)` | FR7.3 | 4 |
| `epoch_batches(key, epoch, n, batch_size=BATCH_SIZE)` | → list of index arrays for one epoch: permutation from `fold_in(key, epoch)`, sliced keeping the last partial batch; used by `train_model` and tested directly in 4.5 | FR7.1, FR7.2 | 4 |
| `train_model(model, params, loss_fn, key, X_xs, extra_arrays, y, epochs=EPOCHS, batch_size=BATCH_SIZE, label="")` | → `(params, losses: np.ndarray (epochs,), train_time: float)` | FR7.1–FR7.6 | 4 |
| `CONFIGS` | list of `(name, model_class, lam)` for B, S(0.1), S(1.0), S(10.0), H, R | FR4.3, FR8.4 | 4 |
| `CONFIG_COLORS` (O3 cell) | config name → line colour, in `CONFIGS` order; reused by O5, O6 and O7 so each config keeps its colour; S(λ) curves are dashed | O3, O5–O7 | 4 |
| `compute_metrics(m_pred, m, r, q, y)` | `(N,T)`×5 → `(mse, mae, phys_err)` Python floats | FR8.1–FR8.3 | 5 |
| results cell | test predictions for all `CONFIGS` → printed O4 table (plus mean `|δ|` for R) | FR6.5, FR8.4 | 5 |
| plot cells | fixed test index `PLOT_SEQ = 0` → O5, O6 | FR8.5 | 5 |
| `run_ablation(sizes=ABLATION_SIZES)` | → dict `{(model_name, n): {"mse", "phys"}}` | FR9.1–FR9.4 | 6 |

`train_model` keeps the notebook's signature and adds only the keyword `label`, which is used in error messages. The `model` argument is kept for signature compatibility, since `loss_fn` already closes over the model.

## 7. Conventions

### 7.1 Naming
- Raw arrays: `X`, `Y`, `C`, with suffix `_tr` or `_te`. Normalized inputs: `Xn_tr`, `Xn_te`.
- Physical slices: `m_phys`, `r_phys`, `q_phys` inside models; `"m"`, `"r"`, `"q"` in batch dicts.
- Model outputs: `m_pred`, `c_hat`, `delta`.
- Constants are UPPER_CASE and live only in the config cell.
- Config names in tables and plots: `"B"`, `"S(0.1)"`, `"S(1.0)"`, `"S(10.0)"`, `"H"`, `"R"`.

### 7.2 Data formats
- Everything is float32 (spec NFR2). Shapes are `(sequences, T[, features])`, with the feature order `[m, r, q, temp, hour_norm, day_year_norm]`.
- Results are converted to `float(...)` or `np.asarray(...)` only at print/plot time.

### 7.3 Numerical concerns
- **Exact zero physical error for H.** The model computes `m̂ = a − ĉ` and the metric computes `a − m̂`, where `a = balance(m,r,q)`. Floating-point rounding is monotone, so `ĉ ≥ 0` gives `a − ĉ ≤ a` after rounding, and therefore `a − m̂ ≥ 0`. Hence `max(0, −(a − m̂)) = 0.0` exactly. This only holds if `a` is computed **with the same operations in the same order** in the model and in the metric, which is why `balance` is a single shared function.
- **softplus underflow.** In float32, `softplus(z)` rounds to exactly `0.0` for `z ≲ −104`, so the guarantee is `ĉ ≥ 0` (spec FR5.2/FR6.2, v1.1.0). That is all the exact-zero argument above needs.
- **Output scale.** Targets are about 100 in magnitude. Without the de-normalization in B and S, a `Dense` output starting near 0 would need thousands of Adam steps just to reach the right offset. See D1.
- **Mass roll-forward.** It uses `jax.lax.scan` with the carry `m(t) → m(t) + r − q − c`. This is sequential and matches the equation step by step, so FR1.4 holds at float32 rounding level, about 1e-5.

### 7.4 Reproducibility
- `ROOT_KEY = PRNGKey(SEED)` is split once: `k_data, k_init, k_shuffle = split(ROOT_KEY, 3)`. Keys are never reused.
- **Init keys:** `fold_in(k_init, i)`, where `i` is the config's model-class index (B=0, S=1, H=2, R=3). All three S(λ) runs therefore start from the same parameters (FR4.3).
- **Shuffle keys:** `fold_in(k_shuffle, epoch)` gives the epoch's permutation. Every config therefore sees the **same batch order**, which makes the training conditions identical.
- **The ablation reuses the same init and shuffle keys.** Only `n` changes.
- The data key is split inside `generate_data` into one sub-key per random quantity (`d0`, `r`, `q`, `offset`, `noise_T`, `noise_c`, `m0`).

### 7.5 Error handling (spec §6 → component)

| Spec situation | Checked in | Raises |
|---|---|---|
| `N_SEQ ≤ 0` or `T ≤ 1` | `generate_data` (first line) | `ValueError` |
| `N_TRAIN` out of range | `validate_n_train`, called first in the split cell, before slicing | `ValueError` |
| zero feature std | `compute_x_stats`, right after computing `x_std` (called in the split cell) | `ValueError` |
| wrong `xs` rank or feature count | `check_shapes`, called first in every model `__call__` (shapes are static under `jit`, so a Python `if` works) | `ValueError` |
| raw `m`/`r`/`q` shape ≠ `xs[...,0]` | `check_shapes` (H and R) | `ValueError` |
| `λ < 0` | `make_loss` | `ValueError` |
| non-finite epoch loss | `train_model`, after each epoch (`np.isfinite`) | `FloatingPointError` (message includes `label` and epoch) |
| prediction/target shape mismatch | `compute_metrics` | `ValueError` |
| ablation size out of `[1, N_TRAIN]` | `run_ablation`, before any training | `ValueError` |

### 7.6 Code style
- PEP 8. Each function's docstring states its argument/return shapes. Comments explain *why*.
- Functions are pure: no global mutation inside jitted code. Constants are read from the config cell.
- Each cell does one job: definition cells are separate from run/plot cells. Assertion cells follow the definitions they check.

## 8. Design decisions

### 8.1 Configurable values

| Value | Setting | Reason |
|---|---|---|
| `SEED` | 42 | matches the notebook skeleton |
| `N_SEQ`, `T`, `N_TRAIN` | 400, 480, 300 | notebook defaults; 480 h ≈ 20 days covers 20 daily cycles |
| `R_LOW`, `R_HIGH` | 2.0, 4.2 | mean `r − q` ≈ mean `c` ≈ 1.6, so the mass has no drift and stays positive (spec §10.1) |
| `Q_LOW`, `Q_HIGH` | 1.0, 2.0 | notebook defaults |
| `C0`, `ALPHA`, `BETA` | 1.0, 0.05, 1.2 | notebook defaults |
| `TEMP_OFFSET_STD`, `TEMP_NOISE_STD`, `C_NOISE_STD` | 0.5, 0.5, 0.05 | approved (spec §10.2); `c`'s noise is small, so `c` is mostly predictable from the inputs. The offset is 0.5, not 2.0, because it acts as a per-sequence drift on `m` (spec §10.6) |
| `HIDDEN_SIZE`, `LEARNING_RATE`, `EPOCHS`, `BATCH_SIZE` | 32, 1e-2, 300, 32 | notebook's suggested starting values, shared by all configs |
| `LAMBDAS` | (0.1, 1.0, 10.0) | notebook's suggested sweep, covering three orders of magnitude |
| `ABLATION_SIZES` | (25, 50, 100, 200, 300) | from very low data up to the full training split |
| `ABLATION_LAMBDA` | 1.0 | middle of the sweep (spec §10.3) |
| `PLOT_SEQ` | 0 (index into the test split, defined in the config cell) | a fixed index makes O5/O6 reproducible (FR8.5) |

### 8.2 Other decisions

| ID | Decision | Rejected alternatives |
|---|---|---|
| D1 | B and S de-normalize their mass output with the training `y_mean`/`y_std` (a fixed affine layer) | **Raw Dense output:** very slow convergence, an unfair baseline. **Predicting Δm and adding `m(t)`:** a residual connection injects part of the physics into the baseline |
| D2 | One shared `balance()` for the models, the physics loss and the metric | Inline `m + r − q` in each place: a different operation order could break the exact `0.0` for H (§7.3) |
| D3 | `predict()` wrapper giving one output dict for all models | `if`/`else` on the model type in every loss, metric and plot: duplicated and error-prone |
| D4 | One `make_loss(model, lam)` factory | Separate loss functions per model: more code for a one-term difference |
| D5 | The same init key per model class and the same shuffle key for all configs | Independent keys per run: adds noise to the comparison that has nothing to do with the architecture |
| D6 | Mass roll-forward with `lax.scan` | Python loop: slow. `cumsum`: less literal, and rounding differs from the step equation |
| D7 | The partial last batch triggers one extra JIT compile (a second shape); this is accepted | Padding with masks: more code. Dropping it: violates FR7.2 |
| D8 | No regularization on `δ` in R | L2 on `δ`: not in the spec, and it would hide the effect §8 asks us to observe |
| D9 | Ablation subsets are the first `n` training sequences (nested) | A random subset per size: adds variance between sizes |
| D10 | All code in the notebook, no `.py` files | A separate module: the deliverable is the notebook, and `aiRules` forbids new files |

**Runtime (not a requirement).** Measured on a laptop CPU (tasks 4.7, 8.3): one main run takes about 70 s including JIT compilation, the 6 main runs about 7 min, the 20 ablation runs about 11 min (time scales with `n`), and the full notebook about 20 min.

## Changelog

| Version | Date | Change |
|---|---|---|
| 0.1.0 | 2026-11-28 | Initial draft based on spec v1.0.0 |
| 1.0.0 | 2026-11-28 | Approved by the user: D1–D10, `PLOT_SEQ` and the notebook layout. §7.3 updated for spec v1.1.0 (`ĉ ≥ 0`) |
| 1.0.1 | 2026-11-28 | §5 layout: `predict` moved from §8 Metrics (Phase 5) to §7 Task 5.4 (Phase 4), to match §6 and tasks 4.1 |
| 1.1.0 | 2026-11-28 | §8.1: `TEMP_OFFSET_STD` 2.0 → 0.5 (spec v1.2.0, §10.6) |
| 1.2.0 | 2026-11-28 | §6, §7.5: added `validate_n_train` so the §8c demo can trigger the `N_TRAIN` check, approved by the user |
| 1.2.1 | 2026-11-28 | §6, §7.5: added `compute_x_stats` (same reason, zero-std check), approved by the user |
| 1.2.2 | 2026-11-28 | §6: added `epoch_batches` (shuffle + slicing extracted from `train_model` so task 4.5 tests the real batching), approved by the user |
| 1.3.0 | 2026-11-28 | Task 8.5 docs-vs-code sync: §4 data flow (train_model builds its own batches via epoch_batches; make_batch for test/check batches); §6 `run_ablation` key `"phys"`; §6 added A6 `model_specs`/`init_params` and `CONFIG_COLORS`; §8.2 runtime replaced by measured values |
