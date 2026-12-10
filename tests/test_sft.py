import json, os, sys, tempfile, unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fish.evals.qa import f1, norm_tokens, score_one, shots_prefix
from fish.stages.sft import (
    build_examples,
    lr_at,
    make_batches,
    read_pairs,
    split_holdout,
    total_steps,
)


def fake_encode(text):  # one token per character, enough to test the bookkeeping
    return [ord(c) for c in text]


class DataTests(unittest.TestCase):
    def test_read_pairs_accepts_the_three_key_pairs(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"prompt": "a", "response": "b"}) + "\n\n")
                f.write(json.dumps({"instruction": "c", "output": "d"}, ensure_ascii=False) + "\n")
                f.write(json.dumps({"question": "ما؟", "answer": "هذا"}, ensure_ascii=False) + "\n")
            self.assertEqual(read_pairs(path), [("a", "b"), ("c", "d"), ("ما؟", "هذا")])

    def test_read_pairs_rejects_other_keys(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.jsonl")
            open(path, "w").write(json.dumps({"text": "a"}) + "\n")
            with self.assertRaises(ValueError):
                read_pairs(path)

    def test_holdout_is_disjoint_and_reproducible(self):
        rows = [(str(i), str(i)) for i in range(50)]
        tr, ho = split_holdout(rows, 10, seed=0)
        self.assertEqual((len(tr), len(ho)), (40, 10))
        self.assertFalse(set(tr) & set(ho))
        self.assertEqual(split_holdout(rows, 10, seed=0), (tr, ho))
        self.assertEqual(split_holdout(rows, 0, seed=0)[1], [])

    def test_examples_have_start_and_end_token_and_long_ones_are_dropped(self):
        ex, dropped = build_examples(
            fake_encode, 0, "{prompt}\n", [("ab", "c"), ("x" * 20, "y")], max_len=10
        )
        self.assertEqual(dropped, 1)
        p, r = ex[0]
        self.assertEqual(p, [0, ord("a"), ord("b"), ord("\n")])
        self.assertEqual(r, [ord("c"), 0])

    def test_batches_cover_every_example_once_per_epoch(self):
        ex = [([0] * (i % 7 + 1), [1] * 3) for i in range(100)]
        batches = make_batches(ex, micro=8, seed=0, epoch=0)
        flat = [e for b in batches for e in b]
        self.assertEqual(len(flat), 100)
        self.assertEqual(sorted(map(id, flat)), sorted(map(id, ex)))
        self.assertTrue(all(len(b) <= 8 for b in batches))
        self.assertNotEqual(make_batches(ex, 8, 0, 0), make_batches(ex, 8, 0, 1))

    def test_schedule_warms_up_and_ends_at_ten_percent(self):
        total, warm = 1000, 50
        self.assertAlmostEqual(lr_at(0, total, warm, 1.0), 1 / 50)
        self.assertAlmostEqual(lr_at(49, total, warm, 1.0), 1.0)
        self.assertAlmostEqual(lr_at(total, total, warm, 1.0), 0.1)
        self.assertGreater(lr_at(300, total, warm, 1.0), lr_at(700, total, warm, 1.0))

    def test_total_steps(self):
        self.assertEqual(total_steps(28453, 8, 4, 2), 1780)  # the run in the README
        self.assertEqual(total_steps(1, 8, 4, 0.1), 1)


class QaScoreTests(unittest.TestCase):
    ident = staticmethod(lambda t: t)

    def test_tokens_drop_punctuation_and_case(self):
        self.assertEqual(norm_tokens("Marie Curie.", self.ident), ["marie", "curie"])
        self.assertEqual(norm_tokens("«بيير كوري»،", self.ident), ["بيير", "كوري"])

    def test_f1(self):
        self.assertEqual(f1(["a", "b"], ["a", "b"]), 1.0)
        self.assertEqual(f1(["a"], ["b"]), 0.0)
        self.assertAlmostEqual(f1(["a", "b"], ["a"]), 2 / 3)

    def test_score_takes_the_best_gold_answer_and_handles_empty_reply(self):
        self.assertEqual(score_one("Paris", ["Lyon", "paris"], self.ident), (1.0, 1.0))
        self.assertEqual(score_one("", ["Paris"], self.ident), (0.0, 0.0))
        em, f = score_one("the city of Paris", ["Paris"], self.ident)
        self.assertEqual(em, 0.0)
        self.assertAlmostEqual(f, 0.4)

    def test_shots_use_only_short_prompts(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.jsonl")
            with open(path, "w") as f:
                f.write(json.dumps({"prompt": "x" * 1000, "response": "long"}) + "\n")
                f.write(json.dumps({"prompt": "q1", "response": "a1"}) + "\n")
                f.write(json.dumps({"prompt": "q2", "response": "a2"}) + "\n")
            self.assertEqual(shots_prefix(path, 2), "q1\na1\n\nq2\na2\n\n")


if __name__ == "__main__":
    unittest.main()


class CiteExampleTests(unittest.TestCase):
    pool = [{"passage": f"passage {i} about thing {i}", "title": f"t{i}"} for i in range(40)]
    row = {
        "passage": "the capital of France is Paris",
        "question": "capital of France?",
        "answer": "Paris",
        "title": "France",
    }

    @staticmethod
    def prompt_for(ps, q):
        return "|".join(ps) + "?" + q

    def test_present_example_cites_the_position_of_the_gold_passage(self):
        import random
        from fish.data.cite_sft import make_example

        ex = make_example(
            random.Random(0), self.row, 0, self.pool, [], absent=0.0, prompt_for=self.prompt_for
        )
        ps = ex["prompt"].split("?")[0].split("|")
        self.assertEqual(len(ps), 6)
        pos = int(ex["response"].split("[")[1].rstrip("]"))
        self.assertEqual(ps[pos - 1], self.row["passage"])
        self.assertEqual(ex["response"].split(" | ")[0], "ANSWER: Paris")

    def test_absent_example_drops_the_gold_passage(self):
        import random
        from fish.data.cite_sft import NOT_FOUND, make_example

        ex = make_example(
            random.Random(0), self.row, 0, self.pool, [], absent=1.0, prompt_for=self.prompt_for
        )
        self.assertEqual(ex["response"], NOT_FOUND)
        self.assertEqual(len(ex["prompt"].split("?")[0].split("|")), 5)
        self.assertNotIn(self.row["passage"], ex["prompt"])

    def test_distractors_never_contain_the_answer(self):
        import random
        from fish.data.cite_sft import make_example

        pool = self.pool + [{"passage": "Paris is nice", "title": "other"}] * 10
        for seed in range(20):
            ex = make_example(
                random.Random(seed),
                self.row,
                0,
                pool,
                list(range(40, 50)),
                absent=1.0,
                prompt_for=self.prompt_for,
            )
            self.assertNotIn("Paris", ex["prompt"].split("?")[0])

    def test_too_few_distractors_gives_none(self):
        import random
        from fish.data.cite_sft import make_example

        self.assertIsNone(
            make_example(
                random.Random(0), self.row, 0, self.pool[:3], [], prompt_for=self.prompt_for
            )
        )
