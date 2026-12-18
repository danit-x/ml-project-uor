"""URL feature extractor: reproduces the PhiUSIIL URL features from a raw URL string."""
import unittest

import pandas as pd

from src import url_extractor as ux

# Expected values copied from rows of the raw PhiUSIIL dataset (rows whose
# URLLength is len(URL) - 1, the rule the extractor always applies).
UNI_MAINZ = {
    "URLLength": 23, "DomainLength": 16, "IsDomainIP": 0, "NoOfSubDomain": 1, "TLDLength": 2,
    "CharContinuationRate": 0.666667, "HasObfuscation": 0, "NoOfObfuscatedChar": 0, "ObfuscationRatio": 0.0,
    "NoOfLettersInURL": 9, "LetterRatioInURL": 0.391, "NoOfDegitsInURL": 0, "DegitRatioInURL": 0.0,
    "NoOfEqualsInURL": 0, "NoOfQMarkInURL": 0, "NoOfAmpersandInURL": 0, "NoOfOtherSpecialCharsInURL": 2,
    "SpacialCharRatioInURL": 0.087,
}
ETHEREUM = {
    "URLLength": 22, "DomainLength": 16, "IsDomainIP": 0, "NoOfSubDomain": 0, "TLDLength": 3,
    "CharContinuationRate": 0.75, "NoOfLettersInURL": 13, "LetterRatioInURL": 0.591,
    "NoOfOtherSpecialCharsInURL": 2, "SpacialCharRatioInURL": 0.091,
}
IP_HOST = {
    "URLLength": 20, "DomainLength": 13, "IsDomainIP": 1, "NoOfSubDomain": 2, "TLDLength": 3,
    "CharContinuationRate": 0.444444, "NoOfLettersInURL": 0, "NoOfDegitsInURL": 10, "DegitRatioInURL": 0.5,
    "NoOfOtherSpecialCharsInURL": 3, "SpacialCharRatioInURL": 0.15,
}

TABLES = ux.Tables(tld={"de": 0.4, "com": 0.5, "123": 0.01}, char={c: 0.05 for c in "abcdefghijklmnopqrstuvwxyz0123456789"})


class ExtractTest(unittest.TestCase):
    def assertFeatures(self, url, expected):
        got = ux.extract(url, TABLES)
        for name, value in expected.items():
            self.assertAlmostEqual(got[name], value, places=5, msg=name)

    def test_dataset_rows(self):
        self.assertFeatures("https://www.uni-mainz.de", UNI_MAINZ)
        self.assertFeatures("http://ethereum-uma.com", ETHEREUM)

    def test_ip_host(self):
        self.assertFeatures("http://198.98.58.123/", IP_HOST)
        self.assertEqual(ux.extract("http://198.98.58.123/", TABLES)["TLDLegitimateProb"], 0.01)

    def test_obfuscation_counts_percent_bytes(self):
        got = ux.extract("https://a.com/x%20y%2Fz?q=1&r=2", TABLES)
        self.assertEqual(got["NoOfObfuscatedChar"], 2)
        self.assertEqual(got["HasObfuscation"], 1)
        self.assertEqual(got["NoOfEqualsInURL"], 2)
        self.assertEqual(got["NoOfQMarkInURL"], 1)
        self.assertEqual(got["NoOfAmpersandInURL"], 1)
        self.assertAlmostEqual(got["ObfuscationRatio"], round(2 / got["URLLength"], 3))

    def test_tld_lookup_and_char_prob(self):
        got = ux.extract("https://www.uni-mainz.de", TABLES)
        self.assertEqual(got["TLDLegitimateProb"], 0.4)
        self.assertAlmostEqual(got["URLCharProb"], 0.05)

    def test_unseen_tld_uses_fallback(self):
        got = ux.extract("https://example.zzz", TABLES)
        self.assertEqual(got["TLDLegitimateProb"], ux.unseen_tld_prob(TABLES))
        self.assertEqual(ux.unseen_tld_prob(TABLES), 0.01)

    def test_no_scheme_gets_https(self):
        self.assertEqual(ux.normalize("github.com/user/repo"), "https://github.com/user/repo")
        self.assertEqual(ux.extract("github.com/user/repo", TABLES), ux.extract("https://github.com/user/repo", TABLES))

    def test_uppercase_is_lowercased(self):
        self.assertEqual(ux.extract("HTTPS://WWW.UNI-MAINZ.DE", TABLES), ux.extract("https://www.uni-mainz.de", TABLES))
        self.assertEqual(ux.extract("https://Example.DE", TABLES)["TLDLegitimateProb"], 0.4)

    def test_empty_or_hostless_url_rejected(self):
        for bad in ("", "   ", "http://", "https:///path"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                ux.extract(bad, TABLES)

    def test_whitespace_stripped(self):
        self.assertEqual(ux.extract("  https://www.uni-mainz.de \n", TABLES),
                         ux.extract("https://www.uni-mainz.de", TABLES))

    def test_engineered_features_reused(self):
        got = ux.extract("https://a.com/abc/de//f/?x=1&y=2", TABLES)
        self.assertEqual((got["url_path_depth"], got["url_longest_path_segment"], got["url_query_field_count"]),
                         (3, 3, 2))

    def test_extract_frame_column_order(self):
        cols = ["URLCharProb", "URLLength", "url_path_depth"]
        frame = ux.extract_frame(["https://a.com", "b.org/x"], TABLES, cols)
        self.assertEqual(list(frame.columns), cols)
        self.assertEqual(len(frame), 2)

    def test_trim_false_keeps_last_character(self):
        got = ux.extract("http://ethereum-uma.com", TABLES, trim=False)
        self.assertEqual(got["URLLength"], len("http://ethereum-uma.com"))
        self.assertEqual(got["NoOfLettersInURL"], 14)

    def test_extract_covers_primary_features(self):
        self.assertEqual(set(ux.extract("https://a.com", TABLES)), set(ux.FEATURES))


class BuildTablesTest(unittest.TestCase):
    def test_tld_table_and_char_fit(self):
        raw = pd.DataFrame({
            "URL": ["https://www.aa.com", "https://www.bb.org", "https://www.ab.com"],
            "TLD": ["com", "org", "com"],
            "TLDLegitimateProb": [0.5, 0.1, 0.5],
            "URLCharProb": [0.02, 0.04, 0.03],
        })
        tables = ux.build_tables(raw)
        self.assertEqual(tables.tld, {"com": 0.5, "org": 0.1})
        self.assertAlmostEqual(ux.extract("https://www.aa.com", tables)["URLCharProb"], 0.02, places=6)


class MatchReportTest(unittest.TestCase):
    def test_match_report_perfect_on_fixtures(self):
        import verify_url_extractor as v
        urls = ["https://www.uni-mainz.de", "http://ethereum-uma.com", "http://198.98.58.123/",
                "https://a.com/x%20y?q=1&r=2", "github.com/user/repo"]
        cols = ["URLLength", "LetterRatioInURL", "TLDLegitimateProb", "url_path_depth"]
        frame = ux.extract_frame(urls, TABLES, cols).assign(URL=urls)
        report = v.match_report(frame, cols, TABLES)
        self.assertEqual(list(report["feature"]), cols)
        self.assertTrue((report["match_rate"] == 1.0).all())
        self.assertTrue((report["match_rate_row_rule"] == 1.0).all())
        self.assertTrue((report["n_rows"] == 5).all())

    def test_match_report_counts_mismatch(self):
        import verify_url_extractor as v
        frame = pd.DataFrame({"URL": ["https://a.com", "https://b.com"], "URLLength": [12, 99]})
        report = v.match_report(frame, ["URLLength"], TABLES)
        self.assertEqual(report.loc[0, "match_rate"], 0.5)

    def test_row_rule_uses_untrimmed_rows(self):
        import verify_url_extractor as v
        frame = pd.DataFrame({"URL": ["https://a.com", "https://bb.com"], "URLLength": [12, 14]})
        report = v.match_report(frame, ["URLLength"], TABLES)
        self.assertEqual(report.loc[0, "match_rate"], 0.5)
        self.assertEqual(report.loc[0, "match_rate_row_rule"], 1.0)


if __name__ == "__main__":
    unittest.main()


class ScoreAnyUrlTest(unittest.TestCase):
    """demo.score_any_url: dataset rows keep their values, new URLs go through the extractor."""

    @classmethod
    def setUpClass(cls):
        from sklearn.ensemble import RandomForestClassifier
        cls.cols = ["URLLength", "NoOfDegitsInURL", "url_path_depth"]
        cls.df = pd.DataFrame({
            "URL": ["https://www.a.com", "http://b1.com/x/y", "https://www.c.org", "http://d22.net/p"],
            "URLLength": [16, 16, 16, 15], "NoOfDegitsInURL": [0, 1, 0, 2], "url_path_depth": [0, 2, 0, 1],
        })
        cls.model = RandomForestClassifier(n_estimators=5, random_state=0).fit(cls.df[cls.cols], [0, 1, 0, 1])
        cls.test_idx = pd.Index([2, 3])

    def score(self, url):
        import demo
        return demo.score_any_url(url, self.df, self.test_idx, self.cols, self.model, TABLES)

    def test_held_out_url_uses_dataset_row(self):
        row, _, source = self.score("http://d22.net/p")
        self.assertEqual(source, "held-out")
        self.assertEqual(row.index[0], 3)

    def test_training_url_is_labelled(self):
        row, _, source = self.score("https://www.a.com")
        self.assertEqual(source, "training")
        self.assertEqual(row.index[0], 0)

    def test_new_url_is_extracted(self):
        row, score, source = self.score("  https://github.com/user/repo ")
        self.assertEqual(source, "outside")
        self.assertEqual(list(row.columns), self.cols)
        self.assertEqual(row.iloc[0]["url_path_depth"], 2)
        self.assertTrue(0.0 <= score <= 1.0)
