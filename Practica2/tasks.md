---
name: tasks
version: 1.0.3
description: Ordered, verifiable implementation checklist for the Phase B notebook. Each task cites the spec.md v1.1.0 IDs it satisfies and the architecture.md v1.0.0 components it builds.
---
# Tasks — Phase B: Conservative LSTM with JAX

Rules:

- One task at a time (see `aiRules.md`). Tick a task (`[x]`) only after its check has passed on real output.
- A phase's **Verify** task must pass before the next phase starts.
- Section references (§n) point to notebook sections unless prefixed with `spec` or `arch`.

---

## Phase 0 — Setup

- [X] **0.1** Run the §0 import cell, confirm that the JAX version and devices print, and record the JAX/Flax/Optax versions in the Implementation notes. *(NFR1, A1)*
- [X] **0.2** Add the config cell to §0 with every spec §3.2 parameter plus `PLOT_SEQ` (arch §8.1). *(spec §3.2)*
- [X] **0.3** In the config cell, create `ROOT_KEY = PRNGKey(SEED)` and split it into `k_data, k_init, k_shuffle` (arch §7.4). *(FR10.1)*
- [X] **0.4** Check that no later cell hard-codes a value from spec §3.2: grep the notebook for `400`, `480`, `300`, `32` and `1e-2` outside the config cell. *(spec §3.2)*
- [X] **0.5 Verify:** A1 passes, and the config cell runs on its own from a fresh kernel.

## Phase 1 — Data generation (§4)

- [X] **1.1** In `generate_data`, add the input validation: `n_seq ≤ 0` or `T ≤ 1` raises `ValueError` (spec §6 row 1). *(spec §6)*
- [X] **1.2** Split `key` into one sub-key per random quantity: `d0`, `r`, `q`, `offset`, `noise_T`, `noise_c`, `m0` (arch §7.4). *(FR10.1)*
- [X] **1.3** Build `hour`, `hour_norm`, `day_year` and `day_year_norm` with shape `(n_seq, T)`. *(FR1.5)*
- [X] **1.4** Sample `r ~ U[R_LOW, R_HIGH]` and `q ~ U[Q_LOW, Q_HIGH]` per step. *(FR1.5)*
- [X] **1.5** Build `temp` from the daily sine, the per-sequence offset and the per-step noise. *(spec §3.1)*
- [X] **1.6** Build `hour_profile` and `c = max(0, C0 + ALPHA·(temp − mean(temp)) + BETA·hour_profile + noise_c)`. *(FR1.2, spec §3.1)*
- [X] **1.7** Sample `m(0) = 100 + U[0, 10]` and roll the mass forward with `lax.scan` (arch D6), giving `m (n,T)` and `Y (n,T)`. *(FR1.3, FR1.4, FR1.6)*
- [X] **1.8** Stack `X = [m, r, q, temp, hour_norm, day_year_norm]` as float32 and return `X, Y, C`. Add a docstring with the shapes. *(FR1.1, NFR5)*
- [X] **1.9** Call `generate_data(k_data)` and print the shapes and dtypes. *(O1, FR1.1)*
- [X] **1.10** Assertion cell: FR1.2 (`C ≥ 0`), FR1.3 (`X[:,t+1,0] == Y[:,t]`), FR1.4 (balance ≤ 1e-4), FR1.5 (ranges), FR1.6 (`m(0) ∈ [100,110]`) and FR1.8 (mass > 0). *(A2)*
- [X] **1.11** Sanity check: print the min, mean and max of `C` and of `m`. Confirm that `mean(C)` ≈ 1.6, that `mean(r − q)` ≈ 1.6 and that `m` shows no strong drift. *(spec §10.1)*
- [X] **1.12** Reproducibility check: call `generate_data(k_data)` again and assert that the arrays are bit-identical. *(FR1.7, A3)*
- [X] **1.13** Sanity plot of one sequence: two stacked panels sharing the time axis, `m(t+1)` on top and `r`, `q` and `c` below. *(O2, A4)*
- [X] **1.14 Verify:** A2, A3 and A4 pass.

## Phase 2 — Split and normalization (§4)

- [X] **2.1** Validate `N_TRAIN ∈ [1, N_SEQ−1]`, raising `ValueError` otherwise. *(spec §6 row 2)*
- [X] **2.2** Split `X, Y, C` by sequence into `_tr` (first `N_TRAIN`) and `_te` (the rest). *(FR2.1)*
- [X] **2.3** Compute `x_mean` and `x_std` (shape `(6,)`) from `X_tr` only. Raise `ValueError` if any `x_std == 0`. *(FR2.2, spec §6 row 3)*
- [X] **2.4** Compute the scalars `y_mean` and `y_std` from `Y_tr` only (arch D1). *(FR2.2)*
- [X] **2.5** Define `norm_x` and build `Xn_tr` and `Xn_te`. *(FR2.3)*
- [X] **2.6** Define `make_batch(Xn, X, Y, idx=None)`, which returns the batch dict of arch §3.4 with raw `m`, `r`, `q`. *(FR2.4)*
- [X] **2.7** Assertion cell:
  - the shapes are `(300, …)` and `(100, …)`;
  - the normalized training features have mean within 1e-3 of 0 and std within 1e-3 of 1;
  - raw `m`, `r` and `q` in a batch equal `X[..., 0:3]` exactly. *(FR2.1, FR2.3, FR2.4)*
- [X] **2.8 Verify:** A5 passes.

## Phase 3 — Models (§5, §6)

- [X] **3.1** Define `balance(m, r, q) = (m + r) - q`, with a docstring explaining why it must be the only implementation (arch D2, §7.3). *(FR5.3, FR8.1)*
- [X] **3.2** Define `check_shapes(xs, *phys)`, which raises `ValueError` for a wrong `xs` rank or feature count, or when a physical array's shape differs from `xs[..., 0]`. *(spec §6 rows 4–5)*
- [X] **3.3** Implement `LSTMBackbone`: `nn.RNN(nn.LSTMCell(features=hidden_size))`, `(B,T,6)` → `(B,T,H)`. *(FR3.1)*
- [X] **3.4** Implement `ConventionalLSTM(hidden_size, y_mean, y_std)`: Dense(1), squeeze, de-normalize. *(FR3.1, arch D1)*
- [X] **3.5** Implement `SoftConstraintLSTM(hidden_size, y_mean, y_std)` with two heads, returning `m_pred, c_hat`. *(FR4.1)*
- [X] **3.6** Implement `ConservativeLSTM(hidden_size)`: softplus head, `m_pred = balance − c_hat`. *(FR5.1–FR5.3)*
- [X] **3.7** Implement `ResidualCorrectionLSTM(hidden_size)` with a softplus `c_hat` head and a free `delta` head, `m_pred = balance − c_hat + delta`. *(FR6.1–FR6.3)*
- [X] **3.8** Shape check: initialize each model with `fold_in(k_init, i)` on a 2-sequence batch and assert the output shapes `(2, T)`. *(A6)*
- [X] **3.9** Constraint check on the randomly initialized H and R:
  - `c_hat ≥ 0`;
  - `|m_pred − (balance − c_hat [+ delta])| ≤ 1e-4`. *(FR5.2, FR5.3, FR6.2, FR6.3, A7)*
- [X] **3.10** Edge check: call one model with an input of the wrong rank and one with a physical array of the wrong shape, and confirm that `ValueError` is raised. *(spec §6 rows 4–5)*
- [X] **3.11 Verify:** A6 and A7 pass. A8 partly: no model takes `C` as an argument.

## Phase 4 — Training (§7)

- [X] **4.1** Define `predict(model, params, batch)`, which returns `{"m_pred", "c_hat"?, "delta"?}` for every model type (arch D3). *(FR8)*
- [X] **4.2** Define `make_loss(model, lam=None)`:

  - `lam=None` gives MSE;
  - a float gives the S loss, using `balance`;
  - `lam < 0` raises `ValueError`. *(FR3.2, FR4.2, FR5.4, FR6.4, spec §6 row 6)*
- [X] **4.3** Loss check: on one batch, the S loss with `lam=0` equals the MSE loss for the same params. *(FR4.2)*
- [X] **4.4** Implement `train_model`:

  - per-epoch permutation with `fold_in(k_shuffle, epoch)`;
  - slicing that keeps the last partial batch;
  - the jitted step;
  - per-epoch mean loss;
  - a non-finite check that raises `FloatingPointError` with `label` and the epoch;
  - timing with `block_until_ready`.

  *(FR7.1–FR7.5, spec §6 row 7)*
- [X] **4.5** Batch check: with 50 sequences and `BATCH_SIZE = 32`, one epoch produces batches of sizes `[32, 18]` covering every index exactly once. *(FR7.2)*
- [X] **4.6** Define `CONFIGS` as the 6 entries in the order B, S(0.1), S(1.0), S(10.0), H, R. *(FR4.3, FR8.4)*
- [X] **4.7** Timing probe: train B for 300 epochs on its own and record the wall-clock time in the Implementation notes, to estimate the total runtime (26 runs). *(NFR3)*
- [X] **4.8** Train all 6 configs with identical hyperparameters, storing the params, losses and train time per config. *(FR4.3, FR7, A9)*
- [X] **4.9** Assert that each config has `EPOCHS` finite losses and that `losses[-1] < losses[0]`. *(FR7.4, FR7.6, A9)*
- [X] **4.10** Plot all 6 loss curves on one log-scale y axis, with a legend. *(O3, A10)*
- [X] **4.11 Verify:** A9 and A10 pass.

## Phase 5 — Evaluation (§8)

- [X] **5.1** Implement `compute_metrics(m_pred, m, r, q, y)`, which returns MSE, MAE and the physical error using `balance`. A shape mismatch raises `ValueError`. *(FR8.1, spec §6 row 8)*
- [X] **5.2** Metric check on hand-made inputs: `m_pred = balance(m, r, q) − 1` gives a physical error of `0.0`, and `m_pred = balance(m, r, q) + 1` gives `1.0`. *(FR8.1, FR8.3)*
- [X] **5.3** Predict on the test split for all 6 configs and print the O4 table (MSE, MAE, physical error, train time, plus mean `|δ|` for R). *(FR6.5, FR8.4, O4)*
- [X] **5.4** Assert that H's physical error `== 0.0` and that every physical error is `≥ 0`. *(FR8.2, FR8.3, A11)*
- [X] **5.5** Check the pattern against notebook §8:

  - B > 0;
  - S decreases as λ grows;
  - H = 0;
  - R ≥ 0, and possibly > 0.

  Note any deviation in the Implementation notes. *(§8 expected pattern)*
- [X] **5.6** O5 plot: the true `m(t+1)` against all 6 `m̂` on test sequence `PLOT_SEQ`. *(O5, FR8.5)*
- [X] **5.7** O6 plot: the true `C` against `ĉ` for S(×3), H and R on the same sequence. *(O6, FR8.5)*
- [X] **5.8 Verify:** A11 and A12 pass.

## Phase 6 — Low-data ablation (§8b)

- [X] **6.1** Add the §8b markdown heading and a short explanation of the experiment. *(NFR5, NFR6)*
- [X] **6.2** In `run_ablation`, validate every size against `[1, N_TRAIN]` **before** training anything, raising `ValueError`. *(spec §6 row 9)*
- [X] **6.3** Implement the loop: for each `n`, take the first `n` training sequences, keep the normalization stats from the full split, and train B, S(`ABLATION_LAMBDA`), H and R with the same init and shuffle keys. *(FR9.1–FR9.3, arch D9)*
- [X] **6.4** Evaluate every run on the full test split and store the MSE and physical error. *(FR9.2)*
- [X] **6.5** Print the O8 table (model × size). *(O8)*
- [X] **6.6** Plot O7: test MSE against `n` on a log x axis, with 4 lines. *(O7)*
- [X] **6.7** Assert that 20 runs completed and that H's physical error is `0.0` at every size. Check that the `n = 300` results match the main-run results for the same models. *(FR9.4)*
- [X] **6.8 Verify:** A13 passes.

## Phase 7 — Error-handling demo and reflection (§8c, §9)

- [X] **7.1** Add the §8c heading, with one `try/except` per row of the spec §6 table that prints the caught exception type and message. *(spec §6, A15)*
- [X] **7.2** Answer reflection Q1 (why a conventional LSTM violates the law), citing B's physical error in O4. *(O9)*
- [X] **7.3** Answer Q2 (soft vs. hard constraint and the λ trade-off), citing the S rows against H in O4. *(O9)*
- [X] **7.4** Answer Q3 (inductive bias), citing O7 and O8. *(O9)*
- [X] **7.5** Answer Q4 (other application domains, with at least one outside hydrology). *(O9)*
- [X] **7.6** Answer Q5 (causality as a constraint, and what hard enforcement would mean). *(O9)*
- [X] **7.7 Verify:** A15 and A16 pass.

## Phase 8 — Final review

- [X] **8.1** Remove dead code: unused stubs, commented-out experiments and leftover `raise NotImplementedError`. *(NFR5)*
- [X] **8.2** A8: search the notebook for `C_tr`, `C_te` and `C[` and confirm that every use is diagnostic (plots O2/O6 or prints). *(A8)*
- [X] **8.3** Clean full run: Restart & Run All from a fresh kernel, with no errors. Save the printed O4 and O8. *(NFR4)*
- [X] **8.5** Docs vs. code: check that the names, signatures, shapes, values and section mapping in `spec.md` and `architecture.md` match the notebook. Update any doc that differs, with a changelog row. *(A17)*
- [X] **8.6** Tick the notebook §11 checklist.
- [x] **8.7 Verify:** go through A1–A17 one by one and record pass/fail with evidence (the cell or output) in the Implementation notes.

---

## Implementation notes

| Task | Note                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ---- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1.10 | FR1.8 failed with `TEMP_OFFSET_STD = 2.0`: 7/400 sequences reached `m ≤ 0` (min −36.4); corr(seq mean temp, drift) = −0.945. The per-sequence offset acts as a drift through `ALPHA`. Changed to 0.5 (spec v1.2.0 §10.6). The 1.5 temperature check was run with 2.0.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| 4.7  | Timing probe: B, 300 epochs on the 300 training sequences, 69.2 s including JIT; loss 101.686 → 0.059. Estimate for all 26 runs: ≤ ~30 min (6 main runs ≈ 7 min).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| 4.10 | O3: after ~epoch 150, B and all S(λ) curves show spikes (up to ~10×) that recover; H and R stay smooth at the noise floor (0.0025 = C_NOISE_STD²). Likely Adam at lr 1e-2 being too aggressive for models that output the ~100-sized mass directly. B's final loss (0.059) is taken during a spike, ~10× its level around epoch 260. Not changed: spec fixes identical hyperparameters and arch §2 rules out schedulers/clipping. Relevant to reading O4 and to reflection Q1/Q3.                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| 5.5  | Deviations from notebook §8. (1) B's physical error is exactly 0.0, not > 0: its min implied consumption on the test set is +0.125. B's max overshoot (0.674) exceeds the smallest true C (0.421) but never at the same step; true consumption stays ≥ ~0.4, far from 0, so B's errors (MAE 0.23) rarely approach a violation. (2) S's physical error is not monotone in λ (1.09e-05, 1.51e-06, 4.05e-06): it comes from only 1–2 of 48,000 test steps, so the ordering is noise. H = 0.0 exactly and R = 0.0, as expected. The mass error still separates the models: B's MSE (0.0735) is ~29× H's (0.0025). R's mean \|δ\| = 0.817: only ĉ − δ is identifiable. O5 (5.6) shows the mechanism behind (1): B's error on test sequence 0 is biased negative (≈ −0.2, with daily dips to −0.5), so B under-predicts the mass and implies more consumption, never less. H and R errors are centred on 0 (±0.15). |
| 5.7  | O6 and the mean \|ĉ − C\| on the test set: H 0.0402 (equal to its mass MAE, so all of H's error is consumption error), S(0.1) 0.0637, S(1.0) 0.0546, S(10.0) 0.0704 (not monotone in λ; λ=1 best; λ=10 also had the largest training spikes in O3), R 0.8179 ≈ mean \|δ\| 0.8168. R's ĉ is flattened and too low (≈0.45–1.2 vs C ≈0.6–2.7): δ ≈ ĉ − C is negative on average and absorbs part of the daily cycle, so R predicts mass as well as H but its ĉ is not a usable estimate of consumption.                                                                                                                                                                                                                                                                                                                                                                                                      |
| 6.5  | O8 (20 runs, ~11 min). Test MSE n=25→300: B 0.509→0.074, S(1.0) 0.556→0.016, H 0.0041→0.0025, R 0.0038→0.0025. At n=25 H is ~124× better than B. Physical error: B and S fall from ~5e-03 (n=25) to ~0 (n=300); H and R are 0.0 at every size. The n=300 column matches O4 exactly. Anomaly: B is worse at n=300 (0.0735) than at n=200 (0.0203) because the n=300 parameters were taken during the final-epoch spike seen in O3 (see 4.10); an instability effect, not "more data hurts".                                                                                                                                                                                                                                                                                                                                                                                                                           |
| 7.7  | A15 passes (7.1: all 9 spec §6 situations raise the expected exception). A16 passes under spec v1.3.0: Q1, Q2, Q3 and Q5 cite O4–O8; Q4 is conceptual and exempt (criterion revised by the developer). |
| 8.3  | Clean run (Restart & Run All, saved): execution counts 1–37 without gaps, no error outputs, all 13 "passed" lines. Reference O4 (MSE / MAE / phys): B 0.073511 / 0.22621 / 0.000e+00; S(0.1) 0.006243 / 0.05440 / 1.093e-05; S(1.0) 0.015703 / 0.09848 / 1.507e-06; S(10.0) 0.015647 / 0.08156 / 4.050e-06; H 0.002532 / 0.04016 / 0.000e+00; R 0.002516 / 0.04002 / 0.000e+00; R mean \|δ\| 0.816798. Reference O8 test MSE n=25…300: B 0.508820 0.352937 0.072587 0.020289 0.073511; S(1.0) 0.555898 0.339559 0.067538 0.022627 0.015703; H 0.004108 0.003205 0.002711 0.002569 0.002532; R 0.003847 0.002936 0.002829 0.002552 0.002516. O8 phys: B 4.878e-03 2.541e-03 1.241e-03 5.877e-05 0; S(1.0) 4.837e-03 1.717e-03 3.938e-04 6.522e-05 1.507e-06; H and R 0 at every n.                                                                                                                                       |
| 8.7  | A1–A17 all pass (spec v1.3.0). A1 §0 prints JAX 0.12.1 and CpuDevice; A2 FR1 assertions (1.10); A3 FR1.7 bit-identical (1.12); A4 O2 (1.13); A5 FR2 assertions (2.7); A6 (3.8); A7 (3.9); A8 signatures without C (3.11) and every use of C diagnostic (8.2); A9 (4.9); A10 O3 (4.10); A11 O4 + A11 cell (5.3, 5.4); A12 O5/O6 on PLOT_SEQ=0 (5.6, 5.7); A13 20 runs, H 0.0 at every n, n=300 = O4 (6.5–6.7); A14 the clean run (8.3) reproduced the earlier session's O4/O8 to every printed digit in a separate execution; A15 §8c demo (7.1); A16 Q1–Q3, Q5 cite O4–O8, Q4 exempt (7.7); A17 docs synced (8.5: arch v1.3.0; spec v1.3.0). |

## Changelog

| Version | Date       | Change                                                                                       |
| ------- | ---------- | -------------------------------------------------------------------------------------------- |
| 0.1.0   | 2026-11-28 | Initial draft based on spec v1.1.0 and architecture v1.0.0                                   |
| 1.0.0   | 2026-11-28 | Approved by the user                                                                         |
| 1.0.1   | 2026-11-28 | Removed an empty checklist item between 5.4 and 5.5                                          |
| 1.0.2   | 2026-11-28 | 1.13: O2 drawn as two stacked panels instead of a second y-axis (spec v1.2.1)                |
| 1.0.3   | 2026-11-28 | Removed task 8.4 (second clean run) at the developer's request; later task numbers unchanged |
