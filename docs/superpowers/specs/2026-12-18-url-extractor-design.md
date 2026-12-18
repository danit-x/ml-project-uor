# Design: score any URL in the demo (URL feature extractor)

Date: 2026-12-18. Owner: Thanthrige D.P. Status: approved.

## Intent

`demo.py` can only score held-out PhiUSIIL rows, because some model inputs were computed by the dataset
authors' extractor. For the final evaluation we want a live demo where any typed URL gets a risk score,
band and SHAP explanation.

## Goals

- Compute the 23 `url_engineered` features from a raw URL string, with no page download.
- Measure, per feature, how often our extractor reproduces the dataset's values (target >= 99 % exact or
  within tolerance on all cleaned rows).
- `python demo.py --url "<any URL>"` scores any URL. Held-out dataset URLs keep the current behaviour.

## Non-goals

- No retraining, no change to models, `main.py`, reports or published results.
- No claim of real-world accuracy. Legitimate deep links (for example `https://github.com/user/repo`) will
  likely score high because every legitimate training URL is a bare `https://www.<domain>` homepage.
  Retraining with independent legitimate deep links stays future work.

## Anti-goals

- A demo that silently presents out-of-dataset scores as trustworthy. Every out-of-dataset result carries the
  label "outside the dataset: score reflects the training data's URL format".

## Constraints

- `TLDLegitimateProb` is a fixed per-TLD value in the dataset (695 TLDs, one value each). Use a lookup table
  built from the raw dataset; unseen TLDs fall back to a documented default (builder's call, e.g. the minimum
  observed value).
- `URLCharProb`, `CharContinuationRate`, `URLLength` and the obfuscation/special-character counts follow the
  dataset authors' rules, which are not published exactly; they are reverse-engineered and checked against the
  data.
- The three engineered features (`url_path_depth`, `url_longest_path_segment`, `url_query_field_count`) reuse
  `src.features._url_features` unchanged.

## Approaches

1. **Reverse-engineered extractor + lookup tables (picked).** Reproduce each feature, verify against the
   dataset, ship a match-rate report. Works offline, keeps the trained models.
2. Nearest-neighbour proxy: score a new URL using the features of the most similar dataset URL. Rejected:
   fake explanations, misleading.
3. Retrain on features we can compute exactly, dropping the hard ones. Rejected for now: changes all
   published results right before the final report.

## Left to the builder

- Module layout (`src/url_extractor.py` + `tests/test_url_extractor.py` + verification script).
- Exact tolerance per float feature, unseen-TLD default, URL normalisation details (scheme-less input,
  whitespace).
