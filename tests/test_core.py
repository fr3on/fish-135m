import os, sys, tempfile, unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fish import config as C, manifest as M
from fish.tokenization import arabic_fraction
from fish.registry import NORMALIZERS, Registry


class ConfigTests(unittest.TestCase):
    def test_defaults_and_smoke_file(self):
        cfg = C.load(os.path.join(os.path.dirname(__file__), "..", "configs", "smoke.toml"))
        self.assertEqual(cfg.model.hidden_size, 64)
        self.assertEqual(cfg.train.tokens, 2e6)
        self.assertEqual(cfg.data.seq, 128)

    def test_override_types(self):
        cfg = C.load(
            None, ["train.tokens=1e9", "train.compile=true", "optim.name=muon", 'data.mix={"a":1}']
        )
        self.assertEqual(cfg.train.tokens, 1e9)
        self.assertTrue(cfg.train.compile)
        self.assertEqual(cfg.optim.name, "muon")
        self.assertEqual(cfg.data.mix, {"a": 1})

    def test_int_from_float_notation(self):
        self.assertEqual(C.load(None, ["train.bs_tokens=1e5"]).train.bs_tokens, 100000)
        with self.assertRaises(ValueError):
            C.load(None, ["train.bs_tokens=1.5"])

    def test_typo_is_an_error(self):
        with self.assertRaises(KeyError):
            C.load(None, ["train.tokenz=5"])
        with self.assertRaises(KeyError):
            C.load(None, ["nope.x=1"])

    def test_hash_changes_with_config(self):
        a = C.config_hash(C.load(None, []))
        b = C.config_hash(C.load(None, ["train.seed=1"]))
        self.assertNotEqual(a, b)
        self.assertEqual(a, C.config_hash(C.load(None, [])))


class RegistryTests(unittest.TestCase):
    def test_register_get_duplicate(self):
        r = Registry("thing")
        r.register("a")(lambda: 1)
        self.assertEqual(r.get("a")(), 1)
        with self.assertRaises(KeyError):
            r.register("a")(lambda: 2)
        with self.assertRaises(KeyError):
            r.get("zzz")


class ManifestTests(unittest.TestCase):
    def test_skip_when_same_rerun_when_changed(self):
        with tempfile.TemporaryDirectory() as t:
            calls = []
            fn = lambda folder: (
                calls.append(1),
                open(os.path.join(folder, "out.txt"), "w").write("x"),
            )
            a = os.path.join(t, "a")
            M.run_stage("s", a, {"k": 1}, [], fn, code="v1")
            M.run_stage("s", a, {"k": 1}, [], fn, code="v1")
            self.assertEqual(len(calls), 1)
            M.run_stage("s", a, {"k": 2}, [], fn, code="v1")
            self.assertEqual(len(calls), 2)  # config changed
            M.run_stage("s", a, {"k": 2}, [], fn, code="v2")
            self.assertEqual(len(calls), 3)  # code changed

    def test_downstream_reruns_when_input_changes(self):
        with tempfile.TemporaryDirectory() as t:
            calls = []
            fn = lambda folder: calls.append(1)
            a, b = os.path.join(t, "a"), os.path.join(t, "b")
            M.run_stage("up", a, {"x": 1}, [], fn, code="c")
            M.run_stage("down", b, {}, [a], fn, code="c")
            n = len(calls)
            M.run_stage("up", a, {"x": 2}, [], fn, code="c")
            M.run_stage("down", b, {}, [a], fn, code="c")
            self.assertEqual(len(calls), n + 2)

    def test_missing_input_manifest(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(RuntimeError):
                M.run_stage(
                    "down",
                    os.path.join(t, "b"),
                    {},
                    [os.path.join(t, "nothing")],
                    lambda f: None,
                    code="c",
                )


class NormalizerTests(unittest.TestCase):
    def test_arabic_normalizer(self):
        n = NORMALIZERS.get("arabic")
        self.assertEqual(
            n("أحمد إبراهيم آمن على مصطفى"), "احمد ابراهيم امن علي مصطفي"
        )  # alef variants merged, final alef maqsura -> yaa
        self.assertEqual(n("كِتَابٌ"), "كتاب")
        self.assertEqual(n("مــصر"), "مصر")  # diacritics and tatweel removed

    def test_english_untouched(self):
        self.assertEqual(
            NORMALIZERS.get("arabic")("Ahmed went to أ market"), "Ahmed went to أ market"
        )
        self.assertEqual(NORMALIZERS.get("none")("x"), "x")

    def test_arabic_fraction(self):
        self.assertGreater(arabic_fraction("مرحبا بالعالم"), 0.9)
        self.assertLess(arabic_fraction("hello world"), 0.1)


if __name__ == "__main__":
    unittest.main()
