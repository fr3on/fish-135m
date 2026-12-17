import os, sys, unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fish.evals.ifeval import by_instruction
from fish.evals.ifsuite import (
    boot_ci,
    build_cases,
    build_ctx_cases,
    check,
    content_ok,
    items_in,
    no_loop,
    norm,
    paired_ci,
)


def case(**c):
    return {"check": c}


class SuiteTests(unittest.TestCase):
    def test_sizes_and_unique_prompts(self):
        main, ctx = build_cases(), build_ctx_cases()
        self.assertEqual((len(main), len(ctx)), (530, 376))
        for cs in (main, ctx):
            self.assertEqual(len({c["prompt"] for c in cs}), len(cs))
            self.assertEqual([c["id"] for c in cs], list(range(len(cs))))
            self.assertEqual({c["lang"] for c in cs}, {"ar", "en"})

    def test_same_seed_same_cases(self):
        self.assertEqual(build_cases(0), build_cases(0))
        self.assertNotEqual(build_cases(0), build_cases(1))

    def test_the_gold_answer_passes_its_own_rule(self):
        for c in build_cases():
            k = c["check"]
            if "any" in k and len(k) == 1:
                self.assertTrue(check(c, k["any"][0]), c["prompt"])
            if "num" in k and len(k) == 1:
                self.assertTrue(check(c, str(k["num"])), c["prompt"])

    def test_nonsense_fails_fact_rules(self):
        self.assertFalse(check(build_cases()[0], "..."))
        self.assertFalse(check(build_cases()[0], ""))


class CheckTests(unittest.TestCase):
    def test_norm_folds_arabic_variants_and_digits(self):
        self.assertEqual(norm("أُمّ"), norm("ام"))
        self.assertEqual(norm("٣"), "3")
        self.assertEqual(norm("القاهرة!"), norm("القاهره"))

    def test_any_and_not_any(self):
        c = case(any=["paris"], not_any=["london"])
        self.assertTrue(check(c, "It is Paris."))
        self.assertFalse(check(c, "Paris, not London."))

    def test_yes_no_reads_the_first_words_only(self):
        self.assertTrue(check(case(yes=True), "Yes, it is."))
        self.assertTrue(check(case(yes=False), "No."))
        self.assertTrue(check(case(yes=True), "نعم"))
        self.assertFalse(check(case(yes=True), "Yes or no"))
        self.assertFalse(check(case(yes=False), "yes"))

    def test_word_limits_start_and_language(self):
        self.assertTrue(check(case(max_words=2), "Paris"))
        self.assertFalse(check(case(max_words=2), "The city of Paris"))
        self.assertTrue(check(case(starts="Sure"), "Sure, it is Paris"))
        self.assertFalse(check(case(starts="Sure"), "It is Paris. Sure"))
        self.assertTrue(check(case(lang_ar=True), "القاهرة عاصمة مصر"))
        self.assertFalse(check(case(lang_ar=False), "القاهرة عاصمة مصر"))

    def test_number_rule_and_no_echo(self):
        self.assertTrue(check(case(num=13), "The answer is 13."))
        self.assertFalse(check(case(num=13), "14"))
        ctx = "Cairo is the capital of Egypt."
        self.assertFalse(check(case(any=["cairo"], no_echo=ctx), ctx))
        self.assertTrue(check(case(any=["cairo"], no_echo=ctx), "Cairo"))

    def test_item_count(self):
        self.assertEqual(items_in("red, green, blue"), 3)
        self.assertEqual(items_in("1. red\n2. green"), 2)
        self.assertTrue(check(case(n_items=3), "red, green and blue"))

    def test_content_ok_ignores_format_rules(self):
        c = {"check": {"any": ["paris"], "max_words": 2}}
        self.assertTrue(content_ok(c, "The capital is Paris of France"))
        self.assertFalse(check(c, "The capital is Paris of France"))
        self.assertIsNone(content_ok({"check": {"starts": "Sure"}}, "Sure"))

    def test_loop_detector(self):
        self.assertTrue(no_loop("a short reply"))
        self.assertFalse(no_loop("la " * 30))


class StatsTests(unittest.TestCase):
    def test_interval_of_constant_values(self):
        self.assertEqual(boot_ci([1] * 20), (100.0, 100.0, 100.0))
        self.assertEqual(boot_ci([0] * 20), (0.0, 0.0, 0.0))

    def test_interval_contains_the_mean_and_is_reproducible(self):
        x = [1] * 30 + [0] * 70
        mean, lo, hi = boot_ci(x)
        self.assertEqual(mean, 30.0)
        self.assertLess(lo, mean)
        self.assertGreater(hi, mean)
        self.assertEqual(boot_ci(x), (mean, lo, hi))

    def test_paired_difference(self):
        a, b = [1] * 40 + [0] * 60, [1] * 20 + [0] * 80
        d, lo, hi = paired_ci(a, b)
        self.assertEqual(d, 20.0)
        self.assertGreater(lo, 0)
        self.assertEqual(paired_ci(a, a), (0.0, 0.0, 0.0))

    def test_by_instruction_counts(self):
        inputs = [
            SimpleNamespace(instruction_id_list=["a:x", "b:y"]),
            SimpleNamespace(instruction_id_list=["a:x"]),
        ]
        outs = [
            SimpleNamespace(follow_instruction_list=[True, False]),
            SimpleNamespace(follow_instruction_list=[False]),
        ]
        self.assertEqual(by_instruction(inputs, outs), {"a:x": [1, 2], "b:y": [0, 1]})


if __name__ == "__main__":
    unittest.main()
