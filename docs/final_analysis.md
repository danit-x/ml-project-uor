# Final analysis (proposal 4.14)

Owner: Thanthrige D.P. Numbers come from the committed full-data reports of 2026-12-12 (`reports/*.csv`,
`reports/main_full_run_2026-12-12.log`), produced by `python main.py` after the grouped SVM retune (PR #11) was merged.
The SVM is reported next to the three official models but is not part of the official comparison: its C = 100 was
chosen by grouped training CV in `member4_evaluation.py` (`reports/member4/svm_tuning_summary.csv`), while
`main.py` runs its own grouped CV for LR, DT and RF only.

## 1. Model comparison

Primary feature set `url_engineered` (23 URL-only features), 188,297 training and 47,073 test rows, group-aware
split (`reports/official_comparison.csv`, `reports/results.csv`).

| Model | CV F1 | Test precision | Test recall | Test F1 | ROC-AUC | FP / FN | Brier |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.9967 | 0.9999 | 0.9946 | 0.9973 | 0.9985 | 2 / 108 | 0.0022 |
| Random Forest | 0.9950 | 0.9963 | 0.9938 | 0.9950 | 0.9988 | 75 / 125 | 0.0044 |
| Decision Tree | 0.9905 | 0.9933 | 0.9902 | 0.9917 | 0.9920 | 135 / 197 | 0.0070 |
| SVM (C = 100, supplementary) | 0.9970\* | 0.9996 | 0.9925 | 0.9961 | 0.9983 | 7 / 150 | 0.0029 |
| Format rule (no learning) | 0.9948 | 1.0000 | 0.9896 | 0.9948 | 0.9948 | 0 / 209 | |

- Logistic Regression has the highest test F1 and the fewest false alarms. Random Forest has the highest ROC-AUC
  and serves the risk score, because its probabilities are explainable with exact SHAP values.
- The Decision Tree is the weakest official model and the easiest to inspect.
- After the grouped retune (C 0.1 to 100) the SVM moves from F1 0.9838 to 0.9961, between Logistic Regression and
  Random Forest. Both linear models (LR and SVM) are near the top, which fits section 3: a mostly linear format cue
  separates the classes.

\* SVM CV F1 is the mean over five grouped training folds from `reports/member4/svm_tuning_summary.csv`
(same grouped folds rule, computed by `member4_evaluation.py`, not by `main.py`).

## 2. Effect of feature engineering

| Model | Test F1 `url_base` (20) | Test F1 `url_engineered` (23) |
|---|---|---|
| Logistic Regression | 0.9974 | 0.9973 |
| Random Forest | 0.9949 | 0.9950 |
| Decision Tree | 0.9918 | 0.9917 |
| SVM (supplementary) | 0.9973 | 0.9961 |

The engineered features give no measurable improvement; for the SVM the engineered set is slightly worse. `url_engineered` stays primary because it was chosen as
primary before the results were seen.

## 3. What the scores mean

Every legitimate URL in PhiUSIIL is a bare `https://www.<domain>` homepage; about 1 % of phishing URLs are
(`reports/format_baseline.csv`). The fixed rule "not such a homepage, so phishing" reaches test F1 0.9948.
Random Forest and the Decision Tree do not clearly beat it, and Logistic Regression beats it by 0.0025.

On the 27,178 held-out bare homepages, where the format cue is absent (`reports/format_controlled.csv`):

| Model | Phishing found (of 209) | False alarms (of 26,969) |
|---|---|---|
| Format rule | 0 | 0 |
| Logistic Regression | 102 | 2 |
| Decision Tree | 106 | 135 |
| Random Forest | 104 | 75 |

The models learn some signal beyond the format, but miss about half of these harder cases.

The `extended` set (with `IsHTTPS` and page content) reaches F1 0.999 or higher. We read this as collection bias,
not as a better detector.

## 4. Risk score and explanations

- The served score is the isotonic-calibrated Random Forest, fitted on training rows with grouped folds.
  Test Brier score 0.00372 (`reports/main_full_run_2026-12-12.log`).
- Test rows (`reports/risk_bands.csv`):

| Band | URLs | Share | Phishing rate |
|---|---|---|---|
| Low (< 0.30) | 26,983 | 57.3 % | 0.44 % |
| Medium (0.30 to 0.70) | 121 | 0.3 % | 51.2 % |
| High (0.70 and above) | 19,969 | 42.4 % | 99.77 % |

- 118 phishing URLs are in Low and 45 legitimate URLs are in High. "Low" means low estimated risk, not "safe".
- SHAP ranks URL character composition first (`LetterRatioInURL`, `SpacialCharRatioInURL`,
  `NoOfOtherSpecialCharsInURL`, `DomainLength`; `reports/shap_importance.csv`). These features describe whether a
  URL looks like a bare homepage, which agrees with section 3.

## 5. Limitations

- Collection bias (section 3) is the main limitation. No claim of real-world accuracy is made.
- One dataset from one collection period.
- URLs are grouped by near-duplicate, not by domain, so a domain can appear in both train and test: 3,070 of
  47,073 test rows (6.5 %) share an exact hostname with a training URL (`reports/member4/split_overlap.csv`). The
  group kept this split for the final report (decision of 2026-12-18).
- Random Forest was tuned on a 50,000-row training subset. A later check on the full training split (6 candidates,
  grouped 5-fold CV, `reports/tuning/rf_full_search.csv`) chose the same settings (CV F1 0.99505), so the reported
  forest is unchanged.
- Logistic Regression's `C` = 1000 is at the edge of the searched range.
- The calibrated score is explained by the uncalibrated forest's SHAP values, which is an approximation.
- The dataset's URL features come from the authors' own extractor, which is not published. `src/url_extractor.py`
  reproduces it so `demo.py --url` can score any URL. With each row's own trimming rule its formulas match the
  dataset on 98.6 % to 100 % of rows per feature (`reports/url_extractor_match.csv`). Without that rule (for new
  URLs, where it is unknown) `URLLength` matches 79.4 %. Because of the collection bias above, ordinary legitimate
  links such as `https://github.com/user/repo` or `google.com` score High: those scores describe the training data's
  URL format, not real risk, and the demo labels them so.

## 6. Future work

1. Evaluate the frozen models on an independently collected dataset with legitimate deep links.
2. Retrain with legitimate URLs that are not bare homepages, now that new URLs can be scored (`src/url_extractor.py`).
3. Use domain-grouped splitting.
