# URL Feature Extractor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let `python demo.py --url "<any URL>"` score, band and explain any URL by computing the 23 `url_engineered` features from the URL string.

**Architecture:** A new row-wise module `src/url_extractor.py` reproduces the PhiUSIIL URL features (reverse-engineered, checked against the raw dataset) plus the project's three engineered features (reused from `src.features._url_features`). `TLDLegitimateProb` comes from a per-TLD lookup built from the raw dataset (a fixed value from the dataset authors, not fitted by us). A script `verify_url_extractor.py` writes per-feature match rates to `reports/url_extractor_match.csv`. `demo.py` falls back to the extractor for URLs that are not held-out test rows and labels those results.

**Tech Stack:** Python 3.12+, pandas, stdlib `urllib.parse`, `unittest` (project test runner), existing `src` modules. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-18-url-extractor-design.md`

## Global Constraints

- No retraining; no change to models, `main.py`, `reports/results.csv` or other published results.
- Feature names and order exactly as `saved_models/manifest.json["feature_sets"]["url_engineered"]`.
- Match target: >= 99 % of cleaned rows per feature (exact for integer features, `abs diff <= 1e-3` for float features).
- Every out-of-dataset demo result prints: `outside the dataset: score reflects the training data's URL format`.
- Do not edit other members' files (`src/data.py`, `src/features.py`, `src/evaluate.py`, model files). Import from them only.
- Fixed seeds and paths from `src.config`; no hard-coded paths.
- Tests: `.venv/Scripts/python.exe -m unittest discover -s tests -t .`

## Review Focus

1. URL typed without a scheme (`github.com/user/repo`) -> extracted like `https://`-less dataset rows, no crash.
2. Unseen TLD (`example.zzz`) -> documented fallback value, no KeyError.
3. Raw IP host (`http://192.168.0.1/login`) -> `IsDomainIP = 1`, TLD handled.
4. Leading/trailing whitespace or uppercase input -> same features as the stripped string (case kept as dataset does).
5. A URL that is a dataset *training* row -> scored via extractor and labelled, not refused and not shown as held-out.

---

### Task 1: Reverse-engineer feature definitions (spike, evidence only)

**Files:**
- Create: `docs/superpowers/specs/2026-12-18-url-extractor-findings.md`

- [ ] **Step 1:** For each of the 20 PhiUSIIL features, write candidate formulas in a scratch script (outside the repo) and measure match rate on `data.load_clean_data()`. Start with: `URLLength` (len minus trailing-slash / scheme quirks), `DomainLength` (netloc length), `NoOfSubDomain`, `TLDLength`, `CharContinuationRate` (longest runs of alpha, digit, special over length), `URLCharProb` (mean of per-character probabilities; derive the char table by least squares if needed), obfuscation counts (`%xx`), special-char counts.
- [ ] **Step 2:** Record in the findings file, per feature: final formula in one line, match rate, and the mismatch pattern for anything under 99 %.
- [ ] **Step 3:** Commit the findings file only.

### Task 2: `src/url_extractor.py`

**Files:**
- Create: `src/url_extractor.py`
- Test: `tests/test_url_extractor.py`

**Interfaces:**
- Consumes: `src.features._url_features(url) -> (depth, longest, fields, encoded)`, `src.features.ENGINEERED_FEATURES`.
- Produces:
  - `build_tld_table(df: pd.DataFrame) -> dict[str, float]` (TLD -> TLDLegitimateProb from raw rows)
  - `UNSEEN_TLD_PROB: float` (fallback; minimum value in the table, stated in the docstring)
  - `extract(url: str, tld_table: dict[str, float]) -> dict[str, float]` (keys = the 23 feature names)
  - `extract_frame(urls: Iterable[str], tld_table, columns: list[str]) -> pd.DataFrame` (columns in manifest order)

- [ ] **Step 1: Write failing tests** using rows copied from the dataset as fixtures (URL + expected feature values) for: one bare homepage (`https://www.uni-mainz.de`, `URLLength` 23, `DomainLength` 16, `CharContinuationRate` 0.666667, `URLCharProb` 0.050207), one phishing URL with digits/path, one with `%xx`, one IP host; plus the Review Focus cases 1–4 (`test_no_scheme`, `test_unseen_tld_uses_fallback`, `test_ip_host`, `test_whitespace_stripped`); plus `test_extract_frame_column_order`.
- [ ] **Step 2:** Run `... -m unittest tests.test_url_extractor -v`; expected FAIL (module missing).
- [ ] **Step 3:** Implement the formulas from the Task 1 findings. Row-wise only (no cross-row stats except the TLD table passed in).
- [ ] **Step 4:** Run the tests; expected PASS. Run the full suite; expected all pass.
- [ ] **Step 5:** Commit `src/url_extractor.py tests/test_url_extractor.py`.

### Task 3: Match-rate verification script

**Files:**
- Create: `verify_url_extractor.py`
- Output: `reports/url_extractor_match.csv` (columns `feature, kind, match_rate, max_abs_diff, n_rows`)

**Interfaces:**
- Consumes: Task 2 `build_tld_table`, `extract_frame`; `data.load_clean_data()`; `features.add_features()`.
- Produces: `match_report(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame`.

- [ ] **Step 1: Write failing test** `tests/test_url_extractor.py::test_match_report_perfect_on_fixtures`: on a 5-row fixture frame whose feature values come from `extract_frame`, every `match_rate == 1.0`.
- [ ] **Step 2:** Run; expected FAIL.
- [ ] **Step 3:** Implement `match_report` + `__main__` (full clean data, write CSV, print table, exit code 1 if any feature < 0.99).
- [ ] **Step 4:** Run the test (PASS), then `.venv/Scripts/python.exe verify_url_extractor.py`; expected every feature >= 0.99. If not, go back to Task 1/2 for that feature and record the residual in the findings file.
- [ ] **Step 5:** Commit the script, test and CSV.

### Task 4: `demo.py --url` for any URL

**Files:**
- Modify: `demo.py` (`main`, new `show_extracted`, module docstring, `--url` help)
- Test: `tests/test_url_extractor.py` (demo helper test)

**Interfaces:**
- Consumes: Task 2 `build_tld_table`, `extract_frame`; existing `explain.explain_one`, `risk.risk_score`.
- Produces: `score_any_url(url, df, test_idx, cols, forest_model, calibrated, tld_table) -> tuple[float, str]` returning (score, source) with source in `{"held-out", "training", "outside"}`.

- [ ] **Step 1: Write failing tests** for `score_any_url` with a small fitted dummy forest: held-out URL -> `"held-out"` (uses dataset row); training-row URL -> `"training"`; new URL -> `"outside"`.
- [ ] **Step 2:** Run; expected FAIL.
- [ ] **Step 3:** Implement. Held-out URLs keep current output. Others: extract features, score, SHAP, print `true label: unknown` (or the dataset label for training rows, plus `used for training`), and the exact constraint line `outside the dataset: score reflects the training data's URL format`.
- [ ] **Step 4:** Run tests (PASS) and the full suite. Then run the demo on: `https://github.com/user/repo`, `google.com`, `http://192.168.0.1/login`, `http://paypal-secure-login.xyz/verify?id=1`, and one held-out URL. Paste real output in the PR.
- [ ] **Step 5:** Commit `demo.py` and tests.

### Task 5: Docs

**Files:**
- Modify: `docs/final_analysis.md` (section 5 Limitations, section 6 Future work point 2)

- [ ] **Step 1:** Replace "The demo scores only held-out dataset URLs" with the extractor status and the match rates from `reports/url_extractor_match.csv`; keep the collection-bias warning. Mark future-work item 2 done.
- [ ] **Step 2:** Commit. README section updates are a shared-file change: list the needed edit in the PR description for group agreement instead of editing it.
