# URLSentra: Individual Contribution Report (Draft)

**Module:** EC5203 Machine Learning, Group 42
**Project:** URLSentra – Explainable Phishing URL Risk Scoring
**Member:** Madushanka D.M.C
**Contribution:** dataset inspection, data cleaning and preprocessing, URL grouping and train–test splitting,
Logistic Regression development, tuning, evaluation and interpretation
**Draft date:** 2 December 2026

> **Status of the numbers.** Every quantitative result in this report was re-verified on 2 December 2026 by
> `docs/individual_contributions/verify_data_lr_evidence.py`. The script fits no model. The full evidence trail, with
> source files and function names, is in `docs/individual_contributions/data_lr_evidence.md`. Results from the
> superseded protocol of 17 November 2026 are marked *historical*. External sources are cited in IEEE numeric
> style and listed under References; they support definitions and methods only. Every measured value rests on the
> repository evidence named in the text.

---

## 1. Dataset Description and Inspection

### 1.1 Source and structure

The project uses the PhiUSIIL Phishing URL dataset, obtained from the UCI Machine Learning Repository (dataset 967)
[1]; the dataset was introduced in [2]. It is distributed as a single CSV file,
so no integration of multiple sources was required. The file contains **235,795 records and 56 columns**:

- five text or identifier columns (`FILENAME`, `URL`, `Domain`, `TLD`, `Title`);
- fifty numeric features (41 integer and 10 floating-point columns in total, including the target);
- the binary target `label`.

The project groups the fifty features into 22 features computed from the URL string and 28 features computed from
the crawled web page.

### 1.2 Target convention

According to the dataset documentation [1], the raw label 0 denotes a **phishing** URL and 1 a **legitimate** URL. The
raw file contains 100,945 phishing and 134,850 legitimate records. Because the project treats phishing as the
positive class, the target is later converted (Section 2.3).

### 1.3 Data quality checks

The inspection (`src/data.py: load_raw()`, `duplicate_url_report()`; notebook 01, Sections 2–3) gave the following
results:

| Check | Result |
|---|---|
| Missing values (all columns) | 0 |
| Fully identical rows | 0 |
| URL strings that occur more than once | 425, each exactly twice |
| Pairs whose labels disagree | 0 |
| Pairs whose feature values differ | 425 (all pairs; at least four features differ in each) |
| Raw class of the repeated records | phishing in all 850 records |

The 425 repeated URLs are therefore **not exact duplicates**. In every pair the URL string and the label are
identical, but feature values are not. `URLLength` differs in all 425 pairs, `LetterRatioInURL` in 424 and
`SpacialCharRatioInURL` in 407. Different values for a deterministic string property such as `URLLength` suggest
that the two records were produced by separate collection or feature-extraction runs. This is an inference; the
dataset documentation does not state it.

## 2. Data Cleaning and Preprocessing

### 2.1 Cleaning procedure

Cleaning is implemented in `src/data.py: clean()`, which returns a new DataFrame and leaves its input unchanged.
The operations run in a fixed order:

1. remove fully identical rows;
2. remove rows with a missing target;
3. remove repeated URL strings, **keeping the first remaining occurrence** in file order;
4. validate the remaining labels with `check_target()`;
5. reset the row index.

`check_target()` raises an error unless every label is exactly 0 or 1. It rejects missing values, out-of-range
values such as 2 or −1, and string labels such as `"1"`. This check is necessary because the later target
conversion would otherwise silently treat any unexpected value as "legitimate".

### 2.2 Justification of the keep-first rule

Keeping a single record per URL prevents the same URL from appearing in both the training and the test set. Such
overlap would inflate test performance. The first occurrence was chosen because the rule is deterministic, so every
group member obtains identical rows. The alternatives were rejected for the following reasons:

- Averaging the two records would create feature values that were never observed.
- Removing both records would discard a correctly labelled URL.
- Keeping both records would allow the pair to be split across the training and test sets.

The choice of the retained record is a convention: there is no evidence that either record is more correct.

### 2.3 Results and target conversion

| Quantity | Value |
|---|---|
| Records before → after cleaning | 235,795 → **235,370** (425 removed) |
| Phishing / legitimate after cleaning | **100,520 / 134,850** |
| Missing target values after cleaning | 0 |

All 425 removed records belong to the phishing class, so the legitimate count is unchanged. `clean()` does not
modify the labels. The conversion is performed separately by `get_target()`, which maps raw 0 (phishing) to 1 and
raw 1 (legitimate) to 0. The verification confirmed this mapping for all 235,370 records. No imputation, encoding or
scaling is applied at this stage. Feature scaling is fitted later inside the model pipeline, on training data only
(Section 4.1).

### 2.4 Identified edge case

Suppose the first record of a repeated URL had a missing label and a later record a valid one. Because rows with a
missing target are removed (step 2) before repeated URLs (step 3), the labelled record is retained. An earlier
version ran these two steps in the opposite order, so the unlabelled record was kept, then removed, and the URL
disappeared from the dataset. The order was corrected on 2 December 2026, and unit tests now cover this case.
PhiUSIIL contains no missing values, so the correction does not change any reported result.

### 2.5 Removal of `URLSimilarityIndex` (group decision)

The group decided to exclude `URLSimilarityIndex` from every feature set. The decision was taken on 19 November 2026
and confirmed on 24 November 2026.

**Historical evidence (ungrouped split, 17 November 2026).** This is the evidence the decision was based on:

- Every legitimate training URL had the value 100.
- Removing the feature changed the tuned Logistic Regression CV F1 only from 0.99991 to 0.99965.

**Descriptive evidence under the final grouped split** (training rows only, no model fitted):

- The feature is still the strongest single predictor, with a direction-free ROC-AUC of 0.9961.
- 100 % of legitimate and 0.78 % of phishing training rows take the value 100.

This behaviour is consistent with a feature computed against the list of legitimate URLs used to build the dataset,
i.e. a proxy for the label rather than a property a deployed detector could rely on. No grouped with/without model
comparison is reported, because none is stored as official evidence.

## 3. URL Grouping and Train–Test Splitting

### 3.1 Motivation

Exact repeats were removed in Section 2, but many URLs remain that differ only in superficial ways, such as the
scheme, a `www.` prefix, hostname capitalisation or a trailing slash. If such variants are placed on both sides of
the split, a model can partly memorise rather than generalise. Under the earlier random split, 392 of 1,165
near-duplicate pairs crossed the train–test boundary (historical).

### 3.2 Normalisation for grouping

`src/data.py: url_group_key()` computes a grouping key without altering the stored URL or any feature. It performs
four steps:

- remove `http://` or `https://` in any letter case;
- lower-case the hostname, which is case-insensitive under RFC 3986 [3, Secs. 3.2.2, 6.2.2.1];
- remove one leading `www.`;
- remove trailing slashes from the path.

The path, query string, fragment, port and user information are kept exactly as written, because path and query
case can identify different resources [3, Sec. 6.2.2.1]. A more aggressive key that also discarded the query string merged unrelated
URLs into groups of up to 45 records, and was therefore rejected. `group_ids()` assigns an integer identifier per
key. `conflicting_label_groups()` reports groups whose records carry different labels; these are retained unchanged
as label noise.

### 3.3 Group-aware stratified split

`split_index()` uses the first fold of `StratifiedGroupKFold` [4] with five folds, shuffling and random seed 42 as the
held-out test set. Five folds correspond to the agreed
test fraction of 0.2. This guarantees that every URL group lies entirely in either the training or the test set,
while keeping the class proportions close. The result depends only on the URLs and labels. It is memoised on a
content hash, so it is identical for every member and every feature set. The same grouping is passed to the training
cross-validation (shared function `evaluate.cv_folds`), so no group is split between CV folds either.

| Quantity | Value |
|---|---|
| Cleaned records | 235,370 |
| URL groups | **231,779** |
| Groups with more than one record | **3,287** (6,878 records; at most 4 per group) |
| Conflicting-label groups | **43** (86 records) |
| Training / test records | **188,297 / 47,073** |
| Phishing proportion, training / test | **0.4271 / 0.4271** |
| URL groups shared between training and test | **0** |

Source: `src/data.py` (`group_ids()`, `split_index()`); evidence record, Section 4.

### 3.4 Consistency with the earlier near-duplicate report

The first report (17 November 2026) used a broader key, lower-casing the whole URL, and found 1,165 near-duplicate
pairs. Re-checked against the final key:

- **1,159 pairs share a group key**, so the grouping keeps them together by construction.
- The remaining **six pairs** differ only in slashes inside a query string or fragment, which the final key
  deliberately preserves.
- None of the 1,165 pairs crosses the actual split: four of the six exceptions lie wholly in the training set and
  two wholly in the test set.

For the six exceptions this is an outcome of the seeded split, not a guarantee of the grouping algorithm.

## 4. Logistic Regression Model Development and Hyperparameter Tuning

### 4.1 Model pipeline

The model (`src/models/logreg.py: build()`) is a pipeline built with scikit-learn 1.9.1 [5], the version pinned in
`requirements.txt`, consisting of `StandardScaler` [6] followed by `LogisticRegression` [7]. Standardisation is
required because the URL features have very different ranges and the L2 penalty is scale-dependent [6]. Because the scaler is a pipeline step, it is refitted on the
fitting rows of every CV fold and on the training set for the final model; it never sees validation or test rows.
This was confirmed on the saved model: its scaler means equal the means of the 188,297 training rows, not those of
the whole dataset.

The model uses the primary feature set `url_engineered`:

- 20 URL-string features and 3 engineered path and query features;
- no `URLSimilarityIndex`, no `IsHTTPS` and no page-content features;
- selected on training rows by the shared redundancy filter of the feature-engineering module.

### 4.2 Tuning protocol

The search used only the training set and the shared grouped five-fold CV. The selection metric was F1 on the
phishing class.

**Validity rule.** A candidate was valid only if it converged in all five folds, meaning it raised no convergence
warning and used fewer than the maximum 1,000 iterations.

**One-standard-error rule** [8, Sec. 7.10, p. 244]. The rule
was fixed before the run:

- the best candidate is the valid candidate with the highest mean F1;
- its standard error is the sample standard deviation of its fold scores divided by √5;
- the selected candidate is the most strongly regularised one (smallest C) whose mean F1 lies within one standard
  error of the best.

The aim is to prefer a simpler model when the difference in performance is within the noise of cross-validation.

### 4.3 Search history

**Full grid (stopped).** The full grid combined L2 with the lbfgs solver and L1 with liblinear. It was stopped after
36 of 45 fits because L1 with C = 0.1 did not converge and the remaining L1 fits did not finish within the time
available. No result of that run was used for selection; its log is retained
(`reports/tuning/lr_full_run_INCOMPLETE_2026-11-24.log`).

**Bounded follow-up (L2/lbfgs only).** A second search ran L2/lbfgs with C between 0.001 and 1,000 over two
pre-registered rounds: 50 fits, **all converged**, with at most 223 iterations.

| C | 0.001 | 0.01 | 0.1 | 1 | 3 | 10 | 30 | 100 | 300 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|
| Mean CV F1 | 0.826 | 0.835 | 0.855 | 0.970 | 0.991 | 0.9952 | 0.9963 | 0.9965 | 0.9966 | **0.99674** |

Source: `reports/tuning/lr_followup_search.csv` and `lr_followup_folds.csv` (`logreg.grouped_search()`,
`select_one_se()`); evidence record, Section 7.

**Selection.** The best candidate was C = 1000 (mean F1 0.99674, standard deviation 0.00026, standard error 0.00013),
giving a threshold of 0.99661. C = 300 (mean F1 0.996575) fell short of the threshold by 0.000035, so **C = 1000** was selected.

**Frozen configuration.** It is written as fixed values into `build()`:

- L2 penalty (`l1_ratio = 0`);
- `lbfgs` solver;
- C = 1000;
- `max_iter = 1000`;
- random seed 42;
- no class weighting.

**Tuning-stage scores at C = 1000:** precision 0.99975, recall 0.99375, ROC-AUC 0.99860.

### 4.4 Remarks on the selected value

**C = 1000 lies at the upper edge of the searched range.** F1 still increased with C, although each step from C = 30
upwards added only about one standard error. The search was stopped there as pre-registered. Weak regularisation is
preferred because the URL features almost separate the two classes (Section 5.3), and a linear model needs large
weights to reproduce that boundary. Sparse (L1) models were not evaluated to completion.

## 5. Logistic Regression Evaluation, Interpretation and Limitations

### 5.1 Official results

The official evaluation was produced by the integrated pipeline (`main.py`), using the shared evaluation functions
of the other members' modules:

- **Grouped cross-validation:** run on the training set, with the feature-set filter refitted inside each fold.
- **Held-out test:** the frozen model was trained once on the full training set and evaluated once on the test set.

| Stage | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Official grouped CV (mean ± std) | 0.99722 ± 0.00022 | 0.99971 ± 0.00019 | 0.99378 ± 0.00047 | 0.99674 ± 0.00026 | 0.99857 ± 0.00029 |
| Held-out test (47,073 URLs) | 0.99766 | 0.99990 | 0.99463 | 0.99726 | 0.99852 |

Source: `reports/cv_results.csv` (grouped CV) and `reports/results.csv` (held-out test, protocol "official");
evidence record, Section 8.

The held-out Brier score is 0.00219. The test confusion matrix (phishing = positive) is:

| Actual \ Predicted | Legitimate | Phishing |
|---|---|---|
| Legitimate | 26,967 | 2 |
| Phishing | 108 | 19,996 |

The model therefore produces very few false alarms (2) and misses 108 phishing URLs.

**Tuning CV versus official CV.** The tuning-stage and official CV figures are separate records and should not be
mixed. They agree in accuracy and F1 but differ slightly in precision, recall and ROC-AUC. A fold-by-fold comparison
shows:

- F1 agrees in folds 0–3 and ROC-AUC agrees in folds 1–3, so both used the same folds and features;
- the difference comes almost entirely from fold 4. Fold 0 has an extremely small ROC-AUC difference (0.9987295 vs
  0.9987302), while the other reported differences are concentrated in fold 4, where the two fitted models differ
  marginally (ROC-AUC 0.99880 versus 0.99869).

The two code paths differ in how the input is supplied. Which difference changes the fold-4 solution has not been
isolated. It does not affect the selection.

### 5.2 Coefficients

The saved model's standardised coefficients give the change in log-odds of phishing per training standard deviation
of each feature. The two largest coefficients have opposite signs and almost equal magnitude:

| Feature | Standardised coefficient |
|---|---|
| `URLLength` | −673.37 |
| `NoOfLettersInURL` | +650.79 |

The two features have a training correlation of **0.9516**. Further down the ranking:

| Feature | Standardised coefficient |
|---|---|
| `NoOfDegitsInURL` | +288.55 |
| `url_path_depth` | +199.97 |
| `NoOfQMarkInURL` | +107.28 |
| `url_longest_path_segment` | +106.68 |

`LetterRatioInURL` is itself the letter count divided by the URL length.

Under such collinearity, individual coefficients are not stable [9] and should not be read as feature importances or as
causal effects. A pair of large, opposed weights indicates that the model relies on a combination of the two
features rather than on either alone. The complete 23-coefficient table, with raw-unit values, is given in the
evidence record (Section 9), computed from `saved_models/logistic_regression_url_engineered.joblib`.

### 5.3 The URL-format effect

Two verified observations explain why a linear model on URL features scores near 0.997.

**The prefix is recoverable.** Subtract the counted character classes from the URL length:

R = `URLLength` − (letters + digits + `=` + `?` + `&` + other special characters)

On **99.739 %** of cleaned records, R equals the length of the URL prefix, i.e. `http://` or `https://` plus an
optional `www.`. R equals 12, the length of `https://www.`, for 99.997 % of legitimate and 2.4 % of phishing records.
Hence the scheme and `www.` information remain recoverable from the primary feature set even though `IsHTTPS` itself
is excluded.

**Every legitimate URL in the dataset is a bare `https://www.<domain>` homepage**, a property of how the dataset was
collected. A fixed rule labelling every other URL as phishing achieves a held-out F1 of 0.99478
(`reports/format_baseline.csv`). The Logistic
Regression exceeds this reference only modestly (0.99726).

The errors are concentrated on this boundary (`reports/format_controlled.csv`, recomputed from the saved model):

- 107 of the 108 false negatives are bare `https://www.` homepages;
- phishing recall on that subset is only 102/209 (about 0.488);
- on all other held-out URLs, 19,894 of 19,895 phishing URLs are detected.

**The model is sensitive to the redundancy filter.** In five learning-curve fits on 25 % or 50 % subsets of the
training folds, the per-fold filter removed `NoOfLettersInURL`. Those fits reached an F1 of only 0.904–0.932,
compared with at least 0.996 for every fit that kept all 23 features (`reports/learning_curves_folds.csv`; evidence
record, Section 10). This is consistent with the length–letters
pair carrying the prefix information, but it was not tested by a controlled experiment.

These findings describe associations within this dataset. They do not establish that URL length or letter count
causes a URL to be phishing.

### 5.4 Limitations

1. **Collection bias.** The near-perfect scores mainly reflect the format of the legitimate URLs in PhiUSIIL rather
   than general phishing characteristics. Removing a single column does not remove this effect.
2. **No external validation.** The model was evaluated only on a held-out portion of the same dataset. No claim of
   real-world generalisation is made.
3. **Coefficient interpretation.** Strong collinearity makes individual coefficients unreliable as explanations.
4. **Tuning range.** The selected C lies at the edge of the searched range, and L1 regularisation was not completed.
5. **Grouping granularity.** URLs are grouped by normalised URL, not by domain, so different pages of the same domain
   can appear on both sides of the split. Domain-level grouping was deferred by the group.

### 5.5 Future work

The following experiments were deliberately **not** run. They require group approval.

- An ablation of `NoOfLettersInURL` on the full training set.
- Coefficient stability across CV folds or bootstrap samples.
- Isolation of the small tuning-versus-official CV difference.
- Evaluation on an independent dataset whose legitimate URLs are not restricted to bare homepages.

### Acknowledgement of shared work

The results in Section 5 depend on modules owned by other members:

- **Madushan S.C** – feature engineering, the redundancy filter and the per-fold feature-set selector
  (`src/features.py`);
- **Dharmasiri S.O.R** – the shared grouped CV folds and evaluation metrics (`src/evaluate.py`);
- **Thanthrige D.P** – the integrated pipeline that produced the official comparison and the format-rule reference
  (`main.py`).

### References

[1] A. Prasad and S. Chandra, "PhiUSIIL Phishing URL (Website)," UCI Machine Learning Repository, Dataset 967, 2024.
[Online]. Available: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset. [Accessed: Dec. 2, 2026].

[2] A. Prasad and S. Chandra, "PhiUSIIL: A diverse security profile empowered phishing URL detection framework based
on similarity index and incremental learning," *Computers & Security*, vol. 136, Art. no. 103545, Jan. 2024,
doi: 10.1016/j.cose.2023.103545.

[3] T. Berners-Lee, R. Fielding, and L. Masinter, "Uniform Resource Identifier (URI): Generic Syntax," RFC 3986
(STD 66), Jan. 2005, doi: 10.17487/RFC3986. [Online]. Available: https://www.rfc-editor.org/rfc/rfc3986.html.

[4] Scikit-learn Developers, "StratifiedGroupKFold," *scikit-learn 1.9.1 documentation*. [Online]. Available:
https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html.
[Accessed: Dec. 2, 2026].

[5] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12,
no. 85, pp. 2825–2830, 2011. [Online]. Available: https://jmlr.org/papers/v12/pedregosa11a.html.

[6] Scikit-learn Developers, "StandardScaler," *scikit-learn 1.9.1 documentation*. [Online]. Available:
https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html. [Accessed: Dec. 2, 2026].

[7] Scikit-learn Developers, "LogisticRegression," *scikit-learn 1.9.1 documentation*. [Online]. Available:
https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html.
[Accessed: Dec. 2, 2026].

[8] T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning: Data Mining, Inference, and
Prediction*, 2nd ed. Springer, 2009, doi: 10.1007/978-0-387-84858-7.

[9] D. A. Belsley, E. Kuh, and R. E. Welsch, *Regression Diagnostics: Identifying Influential Data and Sources of
Collinearity*. Wiley, 1980, doi: 10.1002/0471725153.

### Internal evidence

Measured values in this report are supported only by the following repository files, not by the references above:

- `docs/individual_contributions/data_lr_evidence.md`: evidence record with source files and function names;
- `docs/individual_contributions/verify_data_lr_evidence.py` and its output `data_lr_evidence.json`: re-verification
  of every reported number (no model is fitted);
- `src/data.py`, `src/models/logreg.py` and `notebooks/01_data_logreg.ipynb`: implementation and experiment log;
- `reports/tuning/lr_followup_*`, `reports/cv_results.csv`, `reports/results.csv`, `reports/format_baseline.csv`,
  `reports/format_controlled.csv` and `reports/learning_curves_folds.csv`: stored results.
