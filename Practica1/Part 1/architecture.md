# Project architecture

## File structure

```
training-log-viewer/
├── spec.md            # What the system must do
├── architecture.md    # How it is organized
├── tasks.md           # Pending tasks
├── reglesIA.md        # AI responsibility rules
├── test-data/         # Test CSV files (created in Phase 5)
│   ├── good.csv
│   ├── overfitting.csv
│   ├── underfitting.csv
│   ├── divergence.csv
│   ├── plateau.csv
│   ├── percent_acc.csv
│   ├── extra_columns.csv
│   ├── missing_column.csv
│   ├── non_numeric.csv
│   ├── bad_epoch.csv
│   └── empty.csv
└── html/              # Application directory
    ├── index.html     # Main page
    ├── styles.css     # Visual styles
    ├── data.js        # Bundled sample training logs
    └── app.js         # Application logic
```

## Data flow

```
data.js (SAMPLE_LOGS) ──────────────────────────────┐
                                                     ├─► data (validated array) ─► renderAll(data)
CSV file ─► FileReader ─► parseCSV ─► validateLog ───┘                               ├─ renderTable
                                          │                                          ├─ renderCharts
                                          └─► error ─► clearView + showError         ├─ renderSummary
                                                                                     └─ renderAnomalies
```

## Data model

A training log is an **array of epoch objects**, one per data row, in file order:

```js
[
  { epoch: 1, train_loss: 2.302, val_loss: 2.298, train_acc: 0.112, val_acc: 0.108 },
  { epoch: 2, train_loss: 1.845, val_loss: 1.902, train_acc: 0.341, val_acc: 0.322 },
  // ...
]
```

- Keys are named exactly like the CSV columns. Extra CSV columns are dropped.
- `epoch` is an integer ≥ 0, strictly increasing.
- `train_loss` and `val_loss` are numbers ≥ 0 and may be `NaN` or `Infinity`.
- `train_acc` and `val_acc` are always fractions in [0, 1]: logs written in percent are divided by 100 during validation.

Both `SAMPLE_LOGS` (in `data.js`) and the `data` returned by `validateLog` use this model.

## Responsibility of each application file

### `index.html`

Page structure, in this order:

- page title,
- controls: CSV file selector (`accept=".csv"`) and a label showing the current source ("Sample data" or the file name),
- status area for loading and error messages,
- summary panel,
- anomaly panel,
- chart area with two `<canvas>` elements (loss, accuracy),
- data table.

Scripts are loaded at the end of `<body>`, in this order: Chart.js (CDN), `data.js`, `app.js`.

### `styles.css`

- Readable typography, consistent spacing.
- Differentiated colors for sections.
- Severity colors for anomaly messages: error (red), warning (amber), info (blue), ok (green).
- Table with highlighted headers; scrolls vertically for long logs.
- Responsive layout: charts side by side on wide screens, stacked on narrow ones.

### `data.js`

- Defines `SAMPLE_LOGS`, an object of sample logs already in the internal data model.
  - `SAMPLE_LOGS.default`: healthy run (~15 epochs) that triggers no anomaly.
  - Phase 4 adds `overfitting`, `underfitting`, `divergence` and `plateau` samples to test each rule.
- Defines `ACTIVE_SAMPLE` (default `"default"`): the sample shown at startup. Changing it is how anomaly rules are tested before CSV loading exists.

### `app.js`

Organized in sections, top to bottom:

1. **Configuration** — threshold constants from `spec.md` (`GAP_WARN`, `DIVERGE_FACTOR`, ...).
2. **Parsing** — `parseCSV(text)` → `{ header, rows }` (arrays of strings).
3. **Validation** — `validateLog(parsed)` → `{ ok: true, data }` or `{ ok: false, error }`.
4. **Statistics** — `computeSummary(data)`, `slope(xs, ys)` and small helpers.
5. **Anomalies** — `detectDivergence`, `detectOverfitting`, `detectUnderfitting`, `detectPlateau`, combined by `detectAnomalies(data)` → `[{ type, severity, message }]`.
6. **Rendering** — `renderTable`, `renderCharts`, `renderSummary`, `renderAnomalies`, `renderAll`, `showError`, `showLoading`, `clearView`.
7. **Entry point** — on `DOMContentLoaded`, render `SAMPLE_LOGS[ACTIVE_SAMPLE]` and attach the file input handler.

Sections 2–5 are **pure functions** (no DOM access), so they can be tested from the browser console.

## Libraries

- **Vanilla JavaScript** for file reading, parsing and DOM manipulation.
- **Chart.js** (version 4.x) for the line charts, loaded from a CDN:

  ```html
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4" crossorigin="anonymous"></script>
  ```

  `crossorigin="anonymous"` requests the library without cookies. Without it, Edge logs "Tracking Prevention" warnings in the console.

## Design decisions

- No backend: everything runs in the browser.
- The page must work when opened as `file://`. That is why the sample data lives in a JS file instead of being fetched (browsers block `fetch` of local files under `file://`).
- No frameworks (React, Vue, ...): plain JavaScript, easy to follow for beginners.
- The CSV is parsed manually, without external libraries. Quoted fields are not supported.
- Logic is separated from rendering: parsing, validation, statistics and anomaly detection never touch the DOM.
- Validation returns a result object instead of throwing; the file handler also has a `try/catch` as a safety net with a generic error message.
- Validation stops at the first error; an invalid file never partially renders.
- Chart instances are kept in variables and destroyed before redrawing (Chart.js fails with "Canvas is already in use" otherwise).
- Non-finite values are converted to `null` in chart datasets so Chart.js draws a gap instead of breaking the axis scale.
- Thresholds are named constants documented in `spec.md`; no magic numbers in the rules.