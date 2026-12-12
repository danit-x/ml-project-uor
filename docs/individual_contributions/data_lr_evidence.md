# Evidence record: Data preparation and Logistic Regression

**Member:** Madushanka D.M.C (EC5203, Group 42, URLSentra)
**Scope:** dataset inspection, cleaning, target conversion, URL grouping and train/test split, Logistic Regression (LR)
**Verified:** 2026-12-02 on `main` at commit `1f4c710` (working tree as described in section 12); re-run 2026-12-11
after merging `main` at `0bbfcb7`, whose full `main.py` rerun (`8e2a4bb`, 2026-12-05) changed only four LR values
in the stored reports, all below the fifth decimal (section 8)

Every value below was recomputed by a read-only script. Re-run it from the repository root:

```bash
python docs/individual_contributions/verify_data_lr_evidence.py   # about 7 min; fits no model
```

The script writes [`data_lr_evidence.json`](data_lr_evidence.json). It reads `data/raw/PhiUSIIL_Phishing_URL_Dataset.csv`,
`saved_models/logistic_regression_url_engineered.joblib` and the stored CSVs in `reports/`. It refits nothing and
modifies no dataset, model or report. Numbers labelled **historical** come from the superseded protocol of
2026-11-17 (random split, ungrouped CV, 50 original features) and are not official results.

Status labels used below:

- **Verified:** recomputed on 2026-12-02 from data, saved model or stored reports.
- **Historical:** earlier protocol, kept for context only.
- **Interpretation:** a reading of verified numbers, not a tested causal claim.
- **Future work:** not run.

---

## 1. Dataset inspection (verified)

Source: `src/data.py: load_raw()` (`pandas.read_csv(config.RAW_FILE)`), `duplicate_url_report()`; notebook 01 sections 2–3.

| Item | Value |
|---|---|
| Rows × columns | 235,795 × 56 |
| Column types | 41 int64, 10 float64, 5 text (`FILENAME`, `URL`, `Domain`, `TLD`, `Title`) |
| Numeric columns | 51 = 50 original features + `label` |
| Feature groups (`src/features.py`) | 22 URL features, 28 page-content features |
| Missing values (all columns) | 0 (target: 0) |
| Raw label convention (UCI) | 0 = phishing, 1 = legitimate (`config.PHISHING_LABEL = 0`) |
| Raw label counts | phishing (0): 100,945; legitimate (1): 134,850 |
| Fully identical rows | 0 |
| Rows whose URL appeared earlier | 425 |

**The 425 repeated URLs (verified):**

| Property | Value |
|---|---|
| Repeated URL strings | 425; each appears exactly twice |
| Pairs whose two labels disagree | 0 |
| Pairs whose feature values differ | 425 (all); at least 4 features differ in every pair |
| Pairs where `URLLength` differs | 425 |
| Most often differing features | `URLLength` 425, `LetterRatioInURL` 424, `SpacialCharRatioInURL` 407, `NoOfOtherSpecialCharsInURL` 289, `DegitRatioInURL` 250 |
| Raw labels of the 850 repeated rows | all 0 (phishing) |

The two rows of a pair share the URL string and the label, but they are **not identical records**. Their feature values
differ, so they are not exact duplicates.

## 2. Cleaning (verified)

Source: `src/data.py: clean()` → `check_target()`; notebook 01 section 3.

Execution order inside `clean()`:

1. `drop_duplicates()` removes fully identical rows (0 in PhiUSIIL).
2. `dropna(subset=["label"])` removes rows with a missing target (0 in PhiUSIIL).
3. `drop_duplicates(subset=["URL"], keep="first")` removes repeated URLs, keeping the first remaining one in file order.
4. `check_target()` raises `ValueError` unless every label is 0 or 1.
5. `reset_index(drop=True)`.

| Item | Value |
|---|---|
| Rows before → after | 235,795 → 235,370 (425 removed) |
| Output equals "first occurrence of each URL" | yes (`df.equals(raw[~raw.URL.duplicated()].reset_index(drop=True))`) |
| Input DataFrame unchanged | yes (`raw.equals(copy)` after `clean()`) |
| Index after cleaning | 0 … 235,369 |
| Raw labels after cleaning | only {0, 1}; 0 missing; phishing 100,520, legitimate 134,850 |
| Raw labels changed by `clean()` | no; conversion happens only in `get_target()` |

**Invalid-label handling** (`check_target()`, tested in `tests/test_data_preprocessing.py`):

- Missing labels raise `ValueError`.
- 2 and -1 raise `ValueError`.
- The string `"1"` raises `ValueError`, because it is not equal to 1.
- Float 0.0/1.0 is accepted.

`get_target()` on its own does not validate: it maps any value other than 0 to legitimate. This is why `clean()` must
run `check_target()` first.

**Edge case, corrected on 2026-12-02 and covered by unit tests:**

- **Situation:** the first copy of a repeated URL has a missing label and a later copy has a valid label.
- **Behaviour:** missing-label rows are removed (step 2) before repeated URLs (step 3), so the labelled copy is kept. A labelled first copy is still the one kept, and a URL whose copies are all unlabelled is removed.
- **Before the correction:** the two steps ran in the opposite order, so the unlabelled first copy displaced the labelled one and the URL disappeared.
- **Impact on official results:** none, because PhiUSIIL has 0 missing values. The re-run of `verify_data_lr_evidence.py` after the correction gave the same counts, split and LR results.

## 3. Target conversion (verified)

Source: `src/data.py: get_target()`, called separately from `clean()` (by `split()`, `split_index()`, `main.py`).

| Raw label | Target | Rows (cleaned) |
|---|---|---|
| 0 (phishing) | 1 | 100,520 |
| 1 (legitimate) | 0 | 134,850 |

Phishing is the positive class for precision, recall, F1 and ROC-AUC.

## 4. URL grouping and train/test split (verified)

Source: `src/data.py: url_group_key()`, `url_group_keys()`, `group_ids()`, `conflicting_label_groups()`,
`split_index()`, `split()`; notebook 01 section 4b.

**Normalisation (`url_group_key`, used only for grouping):**

- Remove a leading `http://` or `https://` in any letter case.
- Lower-case the hostname.
- Remove one leading `www.` from the hostname.
- Remove trailing `/` from the path.
- Kept exactly as written: user info, port, path case, query (case and content), fragment.

**Split (`split_index`):**

- The test set is the first fold of `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`.
- Rows are returned in a seeded order.
- The result is memoised on a content hash of (URL, target) in `_SPLIT_CACHE`.
- `split()` returns the same rows for any `feature_cols`.

| Item | Value |
|---|---|
| Cleaned rows | 235,370 |
| URL groups | 231,779 |
| Groups with more than one row | 3,287 (6,878 rows; largest group 4 rows) |
| Conflicting-label groups | 43 (86 rows), kept unchanged as label noise |
| Training / test rows | 188,297 / 47,073 (test share 0.2000) |
| Phishing share, train / test | 0.4271 / 0.4271 |
| URL groups present in both train and test | 0 |
| Conflicting-label groups split across train/test | 0 |

Per-class counts, derived from the test confusion matrix (section 8): test phishing 20,104 and legitimate 26,969.
Subtracting from the cleaned totals gives training phishing 80,416 and legitimate 107,881.

**Historical near-duplicate report (verified 2026-12-02 against the final grouping):**

Source: `data.near_duplicate_url_pairs()`. This uses a broader reporting key (the whole URL lower-cased, trailing `/` stripped) and is not the split key.

| Item | Value |
|---|---|
| Near-duplicate pairs (historical report) | 1,165 (1 with conflicting labels; 0 differ by case; all differ by trailing slashes) |
| Pairs sharing the final `url_group_key` | 1,159 |
| Pairs with different group keys | 6. All six differ only in slashes inside a query or fragment, which the group key preserves |
| Pairs crossing the actual split | 0 of 1,165. The six exceptions lie four wholly in train and two wholly in test |

For the 1,159 pairs that share a key, staying on one side is guaranteed by the grouping. For the six exceptions it is
an outcome of the seeded split, **not a guarantee**. Historical context: under the old random split, 392 of the 1,165
pairs crossed train/test (notebook 01, 2026-11-17).

## 5. `URLSimilarityIndex` (group decision)

**Decision (group, 2026-11-19, confirmed 2026-11-24):** dropped from every feature set (`features.EXCLUDED_FEATURES`).

| Evidence | Protocol | Value |
|---|---|---|
| Single-feature ROC-AUC (direction-free) | **Verified**, grouped training rows, no fitting | 0.9961, rank 1 of 50 (next: `LineOfCode` 0.9902, `NoOfExternalRef` 0.9880) |
| Share with value 100: legitimate / phishing | **Verified**, grouped training rows | 100 % / 0.78 % |
| Tuned LR CV F1 with → without it | **Historical**, ungrouped, 50/49 original features | 0.99991 → 0.99965 |
| Tuned LR CV ROC-AUC with → without it | **Historical** | 1.00000 → 0.99998 |

No grouped with/without model comparison is stored in `reports/`, so none is claimed.

## 6. Logistic Regression configuration (verified)

Source: `src/models/logreg.py: build()`, `_pipeline()`, `BEST_C`, `BEST_L1_RATIO`, `BEST_SOLVER`, `MAX_ITER`.

The pipeline is `StandardScaler → LogisticRegression`. `build()` and the saved model match exactly:

| Parameter | Value |
|---|---|
| Feature set | `url_engineered`, 23 features (20 URL features + 3 engineered); no `URLSimilarityIndex`, no `IsHTTPS`, no page features |
| Penalty | L2 (`l1_ratio = 0.0`; with scikit-learn 1.9.1 `penalty` is deprecated and `l1_ratio` defines the penalty) |
| Solver | `lbfgs` |
| C | 1000 |
| max_iter | 1000 (saved model converged in 95 iterations) |
| random_state | 42 |
| class_weight | None |
| tol | 1e-4 (default) |

**No scaler leakage.** The saved scaler's `mean_` equals the mean of the 188,297 training rows, and differs from
the mean of all rows. In CV the scaler is part of the pipeline, so it is refitted on each fold's fitting rows.

**Legacy settings (documented, not changed):**

- `SOLVER = "liblinear"` is only the default argument of `_pipeline()`. `build()` always passes `BEST_SOLVER`.
- `SEARCH_SPACE`, `PARAM_GRID` and `tune()` belong to the stopped full grid. The frozen values come from `grouped_search()` + `select_one_se()` over `FOLLOWUP_SPACE`.

## 7. Hyperparameter tuning (verified)

Source: `reports/tuning/lr_followup_search.csv`, `lr_followup_folds.csv`. Functions: `logreg.grouped_search()`, `_fit_fold()`, `select_one_se()`.

**Protocol:**

- Data: the full training split.
- CV: the shared grouped 5-fold CV (`evaluate.cv_folds`).
- Features: `url_engineered`.
- Search: L2/lbfgs only, C ∈ {0.001, 0.01, 0.1, 1, 3, 10, 30, 100, 300, 1000}.
- Fits: 50 in total, **50 converged**. A fit counts as converged when it raises no `ConvergenceWarning` and n_iter < 1000. The maximum observed was 223, at C = 3.

**Rule, fixed before the run:**

- best = the highest mean F1 among valid candidates;
- SE = the sample standard deviation of the best candidate's fold F1 values ÷ √5;
- chosen = the smallest C with mean F1 ≥ best − SE.

| C | 0.001 | 0.01 | 0.1 | 1 | 3 | 10 | 30 | 100 | 300 | **1000** |
|---|---|---|---|---|---|---|---|---|---|---|
| Mean CV F1 | 0.82610 | 0.83472 | 0.85482 | 0.96997 | 0.99137 | 0.99520 | 0.99625 | 0.99647 | 0.99658 | **0.99674** |

| C = 1000 (tuning record) | Value |
|---|---|
| Mean F1 (population std) | 0.99674 (0.00026) |
| SE / one-SE threshold | 0.000128 / 0.996611 |
| Precision / Recall / ROC-AUC / Accuracy | 0.99975 / 0.99375 / 0.99860 / 0.99722 |
| Runner-up | C = 300, F1 0.996575, below the threshold by 0.000035 |

**Limitations of the search:**

- C = 1000 is the **upper edge** of the searched range.
- L1 was not completed: liblinear did not converge at C = 0.1 in the stopped full grid. Its log is kept at `reports/tuning/lr_full_run_INCOMPLETE_2026-11-24.log`.

## 8. Official results (verified)

**Official grouped CV.** Source: `reports/cv_results.csv`, identical to the `cv_*` columns of `reports/official_comparison.csv`. It was written by `main.py` with `FeatureSetSelector` refitted inside each fold.

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0.99722 ± 0.00022 | 0.99971 ± 0.00019 | 0.99378 ± 0.00047 | 0.99674 ± 0.00026 | 0.99857 ± 0.00029 |

**Final held-out test.** Source: `reports/results.csv`, `url_engineered`, protocol "official". The same values were
recomputed on 2026-12-02 from the saved model on the 47,073 test rows.

*Re-run 2026-12-11 (`main` at `0bbfcb7`).* The 2026-12-05 `main.py` rerun regenerated the report CSVs. For LR
`url_engineered` it changed only test ROC-AUC 0.9985192908 → 0.9985193258, test Brier 0.0021895018 → 0.0021903905,
CV ROC-AUC mean 0.9985749208 → 0.9985749173 and CV ROC-AUC std 0.000292597 → 0.000292593 (float noise in the refit).
Confusion counts, accuracy, precision, recall and F1 are unchanged. The local saved model (2026-11-24, not in git)
still gives the earlier ROC-AUC and Brier exactly; both versions round to the values below.

| Accuracy | Precision | Recall | F1 | ROC-AUC | Brier |
|---|---|---|---|---|---|
| 0.99766 | 0.99990 | 0.99463 | 0.99726 | 0.99852 | 0.00219 |

| Actual \ Predicted | Legitimate | Phishing |
|---|---|---|
| Legitimate | TN 26,967 | FP 2 |
| Phishing | FN 108 | TP 19,996 |

**Tuning CV vs official CV.** Both runs give accuracy 0.99722 and F1 0.99674. They differ in the other metrics:

| Metric | Tuning | Official |
|---|---|---|
| Precision | 0.99975 | 0.99971 |
| Recall | 0.99375 | 0.99378 |
| ROC-AUC | 0.99860 | 0.99857 |

Per fold, the tuning record is compared with the 100 % fits in `reports/learning_curves_folds.csv`, which use the
official pipeline:

| Fold | F1 tuning | F1 official pipeline | AUC tuning | AUC official pipeline |
|---|---|---|---|---|
| 0 | 0.9969131 | 0.9969131 | 0.9987295 | 0.9987302 |
| 1 | 0.9969760 | 0.9969760 | 0.9989657 | 0.9989657 |
| 2 | 0.9968206 | 0.9968206 | 0.9981450 | 0.9981450 |
| 3 | 0.9967254 | 0.9967254 | 0.9983441 | 0.9983441 |
| 4 | 0.9962563 | 0.9962570 | 0.9988012 | 0.9986893 |

**What is established:**

- The folds and the columns are the same: F1 agrees in folds 0–3, and ROC-AUC agrees in folds 1–3.
- The difference comes almost entirely from fold 4. Fold 0 has an extremely small ROC-AUC difference (0.9987295 vs 0.9987302), while the other reported differences are concentrated in fold 4, where the two fitted models differ slightly.

**What is not established:**

- The two code paths differ in input type. Tuning fits a NumPy array of the fixed 23 columns in joblib worker processes; the official pipeline fits a DataFrame through the per-fold selector.
- Which of these changes the fold-4 solution has not been isolated. That would need a refit, which was not done.
- The selection is unaffected, because only C = 1000 clears the one-SE threshold.

## 9. Coefficients of the saved model (verified)

Source: `saved_models/logistic_regression_url_engineered.joblib`, written by the full `main.py` run of 2026-11-24, `sample = null`.

Standardised coefficient = change in log-odds of phishing per one training standard deviation.
Raw-unit coefficient = standardised ÷ training std. Intercepts: 158.56 (standardised), 220.78 (raw units).

| Rank by \|std. coef\| | Feature | Standardised coef | Raw-unit coef | Train mean | Train std |
|---|---|---|---|---|---|
| 1 | URLLength | −673.372 | −15.837 | 34.527 | 42.518 |
| 2 | NoOfLettersInURL | +650.794 | +22.123 | 19.380 | 29.418 |
| 3 | NoOfDegitsInURL | +288.552 | +22.749 | 1.881 | 12.684 |
| 4 | url_path_depth | +199.965 | +229.673 | 0.250 | 0.871 |
| 5 | NoOfQMarkInURL | +107.277 | +553.778 | 0.029 | 0.194 |
| 6 | url_longest_path_segment | +106.676 | +10.330 | 2.358 | 10.327 |
| 7 | NoOfOtherSpecialCharsInURL | +89.600 | +24.369 | 2.336 | 3.677 |
| 8 | DomainLength | −59.081 | −6.482 | 21.442 | 9.115 |
| 9 | url_query_field_count | +14.710 | +26.453 | 0.060 | 0.556 |
| 10 | NoOfAmpersandInURL | −10.862 | −12.076 | 0.026 | 0.899 |
| 11 | ObfuscationRatio | −6.844 | −1757.222 | 0.000 | 0.004 |
| 12 | HasObfuscation | +4.278 | +95.065 | 0.002 | 0.045 |
| 13 | IsDomainIP | +4.094 | +79.483 | 0.003 | 0.052 |
| 14 | NoOfObfuscatedChar | −3.821 | −1.831 | 0.027 | 2.087 |
| 15 | NoOfEqualsInURL | +2.743 | +2.720 | 0.063 | 1.008 |
| 16 | SpacialCharRatioInURL | −2.607 | −80.514 | 0.063 | 0.032 |
| 17 | LetterRatioInURL | +1.056 | +8.571 | 0.516 | 0.123 |
| 18 | CharContinuationRate | −1.015 | −4.694 | 0.846 | 0.216 |
| 19 | DegitRatioInURL | +0.678 | +9.572 | 0.028 | 0.071 |
| 20 | NoOfSubDomain | +0.500 | +0.834 | 1.163 | 0.600 |
| 21 | URLCharProb | −0.499 | −47.071 | 0.056 | 0.011 |
| 22 | TLDLength | +0.373 | +0.621 | 2.764 | 0.600 |
| 23 | TLDLegitimateProb | −0.095 | −0.376 | 0.260 | 0.252 |

These coefficients describe one fitted model under strong collinearity. They are **not feature importances** and not
causal effects.

## 10. URL-prefix and learning-curve findings

| Finding | Status | Value / source |
|---|---|---|
| corr(`URLLength`, `NoOfLettersInURL`), training rows | Verified | 0.9516. Below the 0.98 redundancy threshold of `features.select_features`, so both are kept |
| `LetterRatioInURL` = letters ÷ `URLLength`, rounded to 3 dp | Verified | holds on 100 % of cleaned rows (tolerance 0.0015) |
| R = `URLLength` − (letters + digits + `=` + `?` + `&` + other special) equals the prefix length (`http(s)://` + optional `www.`) | Verified | 99.739 % of cleaned rows (234,756 / 235,370) |
| R = 12 (`https://www.`) | Verified | 99.997 % of legitimate rows, 2.44 % of phishing rows |
| Held-out legitimate URLs that are bare `https://www.` homepages | Verified | 26,969 / 26,969 |
| False negatives that are bare `https://www.` homepages | Verified | 107 of 108 (`reports/format_controlled.csv`, recomputed from the saved model) |
| Phishing recall on bare homepages | Verified | 102 / 209 ≈ 0.488 |
| Phishing recall on all other held-out URLs | Verified | 19,894 / 19,895 |
| Format rule "not a bare https://www homepage → phishing" | Verified (shared report) | test F1 0.99478; grouped-CV F1 0.99483 (`reports/format_baseline.csv`) |
| Learning-curve fits whose per-fold filter removed `NoOfLettersInURL` | Verified | 5 fits: 25 % folds 1, 2, 3 and 50 % folds 1, 3; LR F1 0.904–0.932 (`reports/learning_curves_folds.csv`) |
| Lowest F1 of every other LR learning-curve fit | Verified | 0.99594 |

**Interpretation.** These are readings of the verified numbers above, not tested causal claims.

- The prefix (scheme and `www.`) is recoverable from the count features even though `IsHTTPS` is excluded.
- The two opposed large coefficients are consistent with the model using the length-minus-letters difference.
- Most errors lie on the collection-format boundary.

## 11. Limitations and future work

**Limitations:**

1. Every legitimate URL is a bare `https://www.` homepage (collection format). URL-only scores near 0.997 therefore mostly reflect the format, not general phishing cues, and the LR only slightly exceeds a fixed format rule.
2. There is no independent external validation. Nothing here shows real-world generalisation.
3. Coefficients are not interpretable one by one under collinearity (r = 0.95 between length and letters, plus derived ratios). They are not stable importances.
4. C = 1000 is at the edge of the searched range, and L1 was not completed.
5. Grouping is by normalised URL, not by domain. Related URLs on the same domain can still fall on both sides; domain-level grouping was deferred.

**Future work (not run; needs approval):**

- An ablation without `NoOfLettersInURL` on the full training split.
- Coefficient stability across folds or bootstrap samples.
- Isolating the fold-4 tuning/official difference.
- Evaluation on an independent dataset.

## 12. Source map and verification status

| Area | Code | Tests | Reports / artefacts |
|---|---|---|---|
| Loading, inspection | `data.load_raw`, `duplicate_url_report`, `near_duplicate_url_pairs` | `tests/test_data_preprocessing.py` | notebook 01 §2–4 |
| Cleaning, target | `data.clean`, `check_target`, `get_target` | `tests/test_data_preprocessing.py` | notebook 01 §3 |
| Grouping, split | `data.url_group_key`, `group_ids`, `conflicting_label_groups`, `split_index`, `split` | `tests/test_data_split.py`, `tests/test_data_preprocessing.py` | notebook 01 §4b |
| LR model, tuning | `logreg.build`, `_pipeline`, `grouped_search`, `_fit_fold`, `select_one_se` | `tests/test_logreg.py`, `tests/test_integration.py`, `tests/test_protocol.py` | `reports/tuning/lr_followup_*` |
| Official results | `main.py`, `src/evaluate.py` (shared) | — | `reports/cv_results.csv`, `official_comparison.csv`, `results.csv`, `format_*.csv` |
| Interpretation | — | — | saved model; notebook 01 §9; `reports/learning_curves_folds.csv` |

Shared results used here come from modules owned by other members: `src/features.py` (feature sets, redundancy
filter, `FeatureSetSelector`; Madushan S.C), `src/evaluate.py` (shared CV folds and metrics; Dharmasiri S.O.R) and
`main.py` (integration run, official comparison, format baseline; Thanthrige D.P).

**Test status on 2026-12-02:**

- The 37 new tests pass.
- The full suite has 2 errors, both caused by an uncommitted edit to `evaluation_curves.py`, which is outside this scope. See the completion report.
