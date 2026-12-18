"""Measure how closely src/url_extractor.py reproduces the PhiUSIIL URL features.

    python verify_url_extractor.py

Writes reports/url_extractor_match.csv with, per feature:
- match_rate: the extractor as the demo runs it (last character always dropped);
- match_rate_row_rule: the same formulas with each row's own trimming rule (the dataset
  drops the last character for some batches only), which checks the formula itself.
Integer features must match exactly; float features within FLOAT_TOL.
Exits with status 1 if any feature's match_rate_row_rule is below MIN_MATCH.
"""
import sys

import numpy as np
import pandas as pd

from src import config, data, url_extractor as ux

FLOAT_TOL = 1e-3
MIN_MATCH = 0.98
OUTPUT = config.RESULTS_DIR / "url_extractor_match.csv"


def _agree(mine: pd.Series, theirs: pd.Series) -> np.ndarray:
    if pd.api.types.is_float_dtype(theirs):
        return (mine.astype(float) - theirs.astype(float)).abs().to_numpy() <= FLOAT_TOL
    return (mine.to_numpy() == theirs.to_numpy())


def match_report(df: pd.DataFrame, columns: list, tables: ux.Tables) -> pd.DataFrame:
    """Per-feature agreement between extracted features and the values in df (one row per feature)."""
    urls = df["URL"].astype(str).str.strip()
    as_run = ux.extract_frame(urls, tables, columns).set_axis(df.index)
    if "URLLength" in df:
        untrimmed = (df["URLLength"] == urls.str.len()).to_numpy()
        plain =pd.DataFrame([ux.extract(u, tables, trim=not keep) for u, keep in zip(urls, untrimmed)])
        row_rule = plain[list(columns)].set_axis(df.index)
    else:
        row_rule = as_run
    rows = []
    for col in columns:
        rows.append({
            "feature": col,
            "kind": "float" if pd.api.types.is_float_dtype(df[col]) else "int",
            "match_rate": _agree(as_run[col], df[col]).mean(),
            "match_rate_row_rule": _agree(row_rule[col], df[col]).mean(),
            "max_abs_diff": float((row_rule[col].astype(float) - df[col].astype(float)).abs().max()),
            "n_rows": len(df),
        })
    return pd.DataFrame(rows)


def main() -> int:
    raw = data.load_raw()
    tables = ux.build_tables(raw)
    columns = [c for c in ux.PHIUSIIL_FEATURES if c in raw]
    report = match_report(raw, columns, tables)
    report.to_csv(OUTPUT, index=False)
    print(report.round(4).to_string(index=False))
    print(f"\nwritten {OUTPUT}")
    low = report[report["match_rate_row_rule"] < MIN_MATCH]
    if len(low):
        print(f"below {MIN_MATCH}: {list(low['feature'])}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
