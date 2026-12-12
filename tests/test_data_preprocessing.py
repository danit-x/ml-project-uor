"""Target validation, cleaning, target conversion and the inspection helpers (src/data.py).

Owner: Madushanka D.M.C. URL-group keys, group ids and the grouped split are
tested in test_data_split.py; this file covers what happens before grouping.
"""
import unittest

import numpy as np
import pandas as pd

from src import config, data


def _frame(urls, labels, lengths=None):
    """Tiny raw-style frame: URL, raw label (0 = phishing), one numeric feature."""
    return pd.DataFrame({
        "URL": urls,
        config.TARGET: labels,
        "URLLength": lengths if lengths is not None else [len(u) for u in urls],
    })


class CheckTargetTest(unittest.TestCase):
    def _check(self, labels):
        data.check_target(pd.DataFrame({config.TARGET: labels}))

    def test_valid_labels_pass(self):
        self._check([0, 1, 1, 0])
        self._check([0.0, 1.0])            # float labels (as read_csv gives with NaNs) are valid

    def test_missing_target_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            self._check([0, np.nan, 1])

    def test_out_of_range_labels_rejected(self):
        for bad in ([0, 1, 2], [0, 1, -1]):
            with self.assertRaisesRegex(ValueError, "must contain only"):
                self._check(bad)

    def test_string_label_rejected(self):
        # "1" is not equal to 1, so get_target() would silently call it legitimate.
        with self.assertRaisesRegex(ValueError, "'1'"):
            self._check([0, "1"])


class CleanTest(unittest.TestCase):
    def test_exact_duplicate_rows_removed(self):
        df = _frame(["https://a.com", "https://a.com", "https://b.com"], [0, 0, 1])
        out = data.clean(df)
        self.assertEqual(out["URL"].tolist(), ["https://a.com", "https://b.com"])

    def test_repeated_url_keeps_first_occurrence(self):
        # Same URL and label, different feature value (the PhiUSIIL pattern).
        df = _frame(["https://a.com/x", "https://b.com", "https://a.com/x"], [0, 1, 0], [15, 13, 99])
        out = data.clean(df)
        self.assertEqual(out["URL"].tolist(), ["https://a.com/x", "https://b.com"])
        self.assertEqual(out.loc[out["URL"] == "https://a.com/x", "URLLength"].item(), 15)

    def test_near_duplicates_are_not_removed(self):
        # Different URL strings stay; they are grouped later, not dropped.
        df = _frame(["https://a.com/x", "https://a.com/x/", "http://www.A.com/x"], [0, 0, 0])
        self.assertEqual(len(data.clean(df)), 3)

    def test_missing_target_rows_removed(self):
        df = _frame(["https://a.com", "https://b.com", "https://c.com"], [0, np.nan, 1])
        out = data.clean(df)
        self.assertEqual(out["URL"].tolist(), ["https://a.com", "https://c.com"])
        self.assertFalse(out[config.TARGET].isna().any())

    def test_invalid_label_raises(self):
        for bad in (2, -1, "1"):
            df = _frame(["https://a.com", "https://b.com"], [0, bad])
            with self.assertRaises(ValueError):
                data.clean(df)

    def test_input_not_modified(self):
        # Includes a repeated URL whose first copy is unlabelled (rows 4 and 5).
        df = _frame(["https://a.com", "https://a.com", "https://b.com", "https://c.com",
                     "https://d.com", "https://d.com"],
                    [0, 0, np.nan, 1, np.nan, 1], [13, 14, 13, 13, 13, 14])
        before = df.copy(deep=True)
        data.clean(df)
        pd.testing.assert_frame_equal(df, before)

    def test_raw_labels_unchanged(self):
        # clean() keeps the raw convention (0 = phishing); only get_target() flips it.
        df = _frame(["https://a.com", "https://b.com"], [0, 1])
        self.assertEqual(data.clean(df)[config.TARGET].tolist(), [0, 1])

    def test_index_reset(self):
        # Rows are removed by all three steps: exact duplicate, missing label, repeated URL.
        df = _frame(["https://a.com", "https://a.com", "https://b.com", "https://c.com", "https://b.com"],
                    [0, 0, 1, np.nan, 1], [13, 13, 13, 13, 99])
        df.index = [10, 20, 30, 40, 50]
        out = data.clean(df)
        self.assertTrue(out.index.equals(pd.RangeIndex(2)))
        self.assertEqual(out["URL"].tolist(), ["https://a.com", "https://b.com"])

    def test_repeated_url_with_missing_first_label_keeps_labelled_copy(self):
        """Missing targets are dropped before repeated URLs (decision 2026-12-02).

        So an unlabelled first copy cannot displace a later labelled copy, and
        the URL stays in the data with its valid record.
        """
        df = _frame(["https://a.com/x", "https://a.com/x", "https://b.com"], [np.nan, 0, 1], [15, 99, 13])
        out = data.clean(df)
        self.assertEqual(out["URL"].tolist(), ["https://a.com/x", "https://b.com"])
        kept = out.loc[out["URL"] == "https://a.com/x"]
        self.assertEqual((kept[config.TARGET].item(), kept["URLLength"].item()), (0, 99))

    def test_repeated_url_with_valid_first_label_keeps_first_copy(self):
        # A later copy (unlabelled or labelled) never replaces a labelled first copy.
        df = _frame(["https://a.com/x", "https://a.com/x", "https://b.com/y", "https://b.com/y"],
                    [0, np.nan, 1, 1], [15, 99, 15, 99])
        out = data.clean(df)
        self.assertEqual(out["URL"].tolist(), ["https://a.com/x", "https://b.com/y"])
        self.assertEqual(out["URLLength"].tolist(), [15, 15])
        self.assertEqual(out[config.TARGET].tolist(), [0, 1])

    def test_repeated_url_with_all_labels_missing_removed(self):
        df = _frame(["https://a.com/x", "https://b.com", "https://a.com/x"], [np.nan, 1, np.nan], [15, 13, 99])
        out = data.clean(df)
        self.assertEqual(out["URL"].tolist(), ["https://b.com"])
        self.assertFalse(out[config.TARGET].isna().any())


class GetTargetTest(unittest.TestCase):
    def test_phishing_becomes_one(self):
        self.assertEqual(config.PHISHING_LABEL, 0)
        y = data.get_target(pd.DataFrame({config.TARGET: [0, 1, 0, 1]}))
        self.assertEqual(y.tolist(), [1, 0, 1, 0])
        self.assertEqual(y.dtype, int)

    def test_index_kept_and_input_unchanged(self):
        df = pd.DataFrame({config.TARGET: [1, 0]}, index=[7, 3])
        y = data.get_target(df)
        self.assertEqual(list(y.index), [7, 3])
        self.assertEqual(df[config.TARGET].tolist(), [1, 0])

    def test_unvalidated_labels_map_to_legitimate(self):
        # Why clean() must run check_target(): get_target() alone maps any
        # non-phishing value, including 2 and -1, to 0 = legitimate.
        y = data.get_target(pd.DataFrame({config.TARGET: [2, -1]}))
        self.assertEqual(y.tolist(), [0, 0])


class InspectionHelperTest(unittest.TestCase):
    def test_duplicate_url_report(self):
        df = pd.DataFrame({
            "URL": ["https://a.com", "https://b.com", "https://a.com", "https://c.com"],
            config.TARGET: [0, 1, 0, 1],
            "URLLength": [13, 13, 14, 13],
            "NoOfImage": [1, 2, 1, 3],
            "Title": ["x", "y", "z", "w"],      # text columns are ignored
        })
        before = df.copy(deep=True)
        report = data.duplicate_url_report(df)
        self.assertEqual(report["URL"].tolist(), ["https://a.com"])
        row = report.iloc[0]
        self.assertEqual((row["n_rows"], row["n_labels"], row["n_features_differing"]), (2, 1, 1))
        self.assertEqual(row["features_differing"], ["URLLength"])
        pd.testing.assert_frame_equal(df, before)

    def test_duplicate_url_report_empty(self):
        report = data.duplicate_url_report(_frame(["https://a.com", "https://b.com"], [0, 1]))
        self.assertTrue(report.empty)
        self.assertIn("features_differing", report.columns)

    def test_near_duplicate_pairs_flags(self):
        df = _frame(["https://a.com", "https://a.com/", "https://b.com/P", "https://B.com/p",
                     "https://c.com/x"], [0, 1, 0, 0, 1])
        pairs = data.near_duplicate_url_pairs(df)
        self.assertEqual(len(pairs), 2)
        root = pairs[pairs["url_a"] == "https://a.com"].iloc[0]
        self.assertTrue(root["labels_conflict"] and root["differs_by_trailing_slash"] and root["root_path_only"])
        self.assertFalse(root["differs_by_case"])
        case = pairs[pairs["url_a"] == "https://b.com/P"].iloc[0]
        self.assertTrue(case["differs_by_case"])
        self.assertFalse(case["differs_by_trailing_slash"] or case["labels_conflict"])

    def test_reporting_key_is_broader_than_group_key(self):
        """Why 6 of the 1,165 historical pairs have different group keys.

        The reporting key strips every trailing "/", even inside a query or
        fragment; url_group_key() strips them only from the path.
        """
        a, b = "https://x.web.app/#///", "https://x.web.app/#////"
        pairs = data.near_duplicate_url_pairs(_frame([a, b], [0, 0]))
        self.assertEqual(len(pairs), 1)
        self.assertNotEqual(data.url_group_key(a), data.url_group_key(b))


class UrlGroupKeyExtraTest(unittest.TestCase):
    """Cases not already covered in test_data_split.UrlGroupKeyTest."""

    def test_fragment_and_query_differences_kept(self):
        self.assertNotEqual(data.url_group_key("https://a.com/p#one"), data.url_group_key("https://a.com/p#two"))
        self.assertNotEqual(data.url_group_key("https://a.com/p?Q=1"), data.url_group_key("https://a.com/p?q=1"))

    def test_surrounding_whitespace_ignored(self):
        self.assertEqual(data.url_group_key("  https://www.a.com/x/ "), "a.com/x")

    def test_same_label_group_is_not_a_conflict(self):
        df = _frame(["https://a.com/x", "http://www.a.com/x/", "https://b.com"], [0, 0, 1])
        self.assertTrue(data.conflicting_label_groups(df).empty)
        ids = data.group_ids(df)
        self.assertEqual(ids.iloc[0], ids.iloc[1])
        self.assertNotEqual(ids.iloc[0], ids.iloc[2])


if __name__ == "__main__":
    unittest.main()
