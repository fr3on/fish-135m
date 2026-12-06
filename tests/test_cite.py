import os, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fish.evals import cite


class ParseTests(unittest.TestCase):
    def test_normal_and_not_found(self):
        p = cite.parse("ANSWER: 4% | SOURCE: [4]")
        self.assertEqual(
            (p["answer"], p["cited"], p["not_found"], p["format_ok"]), ("4%", [4], False, True)
        )
        p = cite.parse("ANSWER: NOT FOUND | SOURCE: none")
        self.assertTrue(p["not_found"])
        self.assertEqual(p["cited"], [])

    def test_bad_format(self):
        p = cite.parse("I think it is Cairo")
        self.assertFalse(p["format_ok"])
        self.assertFalse(p["not_found"])

    def test_prompt_numbers_passages_from_one(self):
        t = cite.prompt_for(["aa", "bb"], "Q?")
        self.assertIn("[1] aa\n\n[2] bb", t)
        self.assertTrue(t.endswith("Question: Q?"))


class ScoreTests(unittest.TestCase):
    case = {"lang": "arabic", "cond": "present", "golds": ["١٠٢٣ م"], "gold_pos": 5}

    def test_contains_normalises_digits_and_source(self):
        r = cite.score_one(self.case, "ANSWER: في عام 1023 م | SOURCE: [5]")
        self.assertEqual((r["contains"], r["source_gold"]), (1.0, 1.0))

    def test_wrong_source_and_refusal(self):
        r = cite.score_one(self.case, "ANSWER: 1023 م | SOURCE: [2]")
        self.assertEqual((r["contains"], r["source_gold"]), (1.0, 0.0))
        r = cite.score_one(self.case, "ANSWER: NOT FOUND | SOURCE: none")
        self.assertEqual((r["contains"], r["source_gold"], r["not_found"]), (0.0, 0.0, True))

    def test_summary_rates(self):
        pres = {"lang": "english", "cond": "present", "golds": ["Cairo"], "gold_pos": 1}
        ab = {"lang": "english", "cond": "absent", "golds": ["Cairo"], "gold_pos": None}
        rows = [
            cite.score_one(pres, "ANSWER: Cairo | SOURCE: [1]"),
            cite.score_one(pres, "ANSWER: NOT FOUND | SOURCE: none"),
            cite.score_one(ab, "ANSWER: NOT FOUND | SOURCE: none"),
            cite.score_one(ab, "ANSWER: Cairo | SOURCE: [2]"),
        ]
        s = cite.summarize(rows)["english"]
        self.assertEqual(
            (
                s["answer_contains"],
                s["wrongly_not_found"],
                s["said_not_found"],
                s["answered_anyway"],
            ),
            (0.5, 0.5, 0.5, 0.5),
        )


class CaseTests(unittest.TestCase):
    def test_easy_cases_and_gold_position(self):
        items = [
            {"lang": "arabic", "q": "q", "gold": ["g"], "passage": "P", "mixed": ["a", "P", "b"]}
        ]
        cs = cite.cases(items, None, "easy", 5)
        self.assertEqual(
            [(c["cond"], len(c["passages"]), c["gold_pos"]) for c in cs],
            [("present", 3, 2), ("absent", 2, None)],
        )


if __name__ == "__main__":
    unittest.main()


class AucTests(unittest.TestCase):
    def test_auc(self):
        from fish.evals.diagnose import auc

        self.assertEqual(auc([3, 4], [1, 2]), 1.0)
        self.assertEqual(auc([1, 2], [3, 4]), 0.0)
        self.assertEqual(auc([1, 1], [1, 1]), 0.5)
