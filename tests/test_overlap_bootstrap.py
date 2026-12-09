import json, os, sys, tempfile, unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fish.evals import bootstrap, overlap


class WindowTests(unittest.TestCase):
    def test_short_document_has_no_windows(self):
        self.assertEqual(len(overlap.window_hashes(list(range(5)), 13)), 0)

    def test_same_run_same_hash_and_count(self):
        h = overlap.window_hashes([1, 2, 3, 4, 5, 6], 3)
        self.assertEqual(len(h), 4)
        self.assertEqual(
            overlap.window_hashes([9, 2, 3, 4], 3)[1], h[1]
        )  # the run 2,3,4 hashes the same

    def test_found_in_training_and_fractions(self):
        rng = np.random.default_rng(0)
        train = rng.integers(0, 30000, 5000).astype(np.uint16)
        doc_in = train[1000:1040].tolist()  # 28 windows of 13, all present
        doc_out = (rng.integers(30000, 32000, 40)).tolist()  # ids that never occur in training
        hashes = {"s": [overlap.window_hashes(doc_in), overlap.window_hashes(doc_out)]}
        query = np.unique(np.concatenate(hashes["s"]))
        with tempfile.TemporaryDirectory() as d:
            train.tofile(f"{d}/a.bin")
            found = overlap.found_in_training(d, query, workers=1)
        fr = overlap.overlap_fractions(hashes, found)["s"]
        self.assertEqual(fr[0], 1.0)
        self.assertEqual(fr[1], 0.0)
        self.assertEqual(overlap.summarise(fr)["share_docs_under_2pct"], 0.5)

    def test_clean_sets_keep_only_low_overlap_documents(self):
        with tempfile.TemporaryDirectory() as d:
            with open(f"{d}/s.jsonl", "w") as f:
                for i in range(100):
                    f.write(json.dumps({"t": f"doc {i}"}) + "\n")
            fr = {"s": [0.0] * 60 + [0.9] * 40}
            kept = overlap.write_clean_sets(d, fr, f"{d}/clean")
            self.assertEqual(kept, {"s": 60})


class BootstrapTests(unittest.TestCase):
    def test_interval_contains_the_rate_and_paired_difference_is_tighter(self):
        rng = np.random.default_rng(1)
        nbytes = rng.integers(500, 1500, 200).astype(float)
        a = np.stack([nbytes * (0.8 + 0.2 * rng.random(200)), nbytes], axis=1)
        b = a.copy()
        b[:, 0] *= 1.05  # model b is 5% worse on every document
        lo, hi = bootstrap.interval(a, draws=2000)
        self.assertLess(lo, bootstrap.bpb(a))
        self.assertGreater(hi, bootstrap.bpb(a))
        diff, dlo, dhi = bootstrap.paired_difference(b, a, draws=2000)
        self.assertAlmostEqual(diff, 0.05 * bootstrap.bpb(a), places=6)
        self.assertGreater(dlo, 0)  # the paired interval excludes zero
        self.assertLess(dhi - dlo, hi - lo)

    def test_unpaired_lengths_are_rejected(self):
        with self.assertRaises(ValueError):
            bootstrap.paired_difference(np.ones((3, 2)), np.ones((4, 2)))


if __name__ == "__main__":
    unittest.main()
