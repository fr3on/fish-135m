import os, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fish import config as C, manifest as M
from fish.config import ScheduleCfg
from fish.data.mixture import capped_mix, epochs_per_group
from fish.plugins import load_builtin
from fish.registry import MODELS, OPTIMIZERS, SCHEDULES, TASKS

CONF = os.path.join(os.path.dirname(__file__), "..", "configs")


class ScheduleTests(unittest.TestCase):
    cfg = ScheduleCfg(name="wsd", warmup=10, decay_frac=0.1, min_lr_frac=0.1)

    def setUp(self):
        load_builtin()

    def test_wsd_shape(self):
        f = SCHEDULES.get("wsd")
        total = 1000
        self.assertAlmostEqual(f(0, total, self.cfg), 0.1)
        self.assertAlmostEqual(f(9, total, self.cfg), 1.0)  # warm-up
        self.assertEqual(f(500, total, self.cfg), 1.0)
        self.assertEqual(f(899, total, self.cfg), 1.0)  # flat until the last 10%
        self.assertAlmostEqual(f(900, total, self.cfg), 1.0)
        self.assertAlmostEqual(f(1000, total, self.cfg), 0.1)  # linear decay to min
        self.assertLess(f(950, total, self.cfg), 1.0)

    def test_cosine_ends_at_min(self):
        f = SCHEDULES.get("cosine")
        self.assertAlmostEqual(f(1000, 1000, self.cfg), 0.1)
        self.assertAlmostEqual(f(10, 1000, self.cfg), 1.0)


class MixtureTests(unittest.TestCase):
    def test_no_cap_is_plain_normalisation(self):
        m = capped_mix({"a": 3, "b": 1}, {"a": 10**9, "b": 10**9}, 1000, 4)
        self.assertAlmostEqual(m["a"], 0.75)
        self.assertAlmostEqual(sum(m.values()), 1.0)

    def test_cap_moves_weight_to_other_groups(self):
        m = capped_mix(
            {"a": 0.5, "b": 0.5}, {"a": 100, "b": 10000}, 1000, 4
        )  # a can supply 400 of 1000 tokens
        self.assertAlmostEqual(m["a"], 0.4)
        self.assertAlmostEqual(m["b"], 0.6)
        self.assertLessEqual(epochs_per_group(m, {"a": 100, "b": 10000}, 1000)["a"], 4.0 + 1e-9)

    def test_groups_without_data_are_dropped_and_empty_mix_fails(self):
        self.assertEqual(set(capped_mix({"a": 1, "zzz": 1}, {"a": 10**6}, 1000, 4)), {"a"})
        with self.assertRaises(ValueError):
            capped_mix({"zzz": 1}, {"a": 10}, 100, 4)

    def test_everything_capped_renormalises(self):
        m = capped_mix({"a": 1, "b": 1}, {"a": 10, "b": 10}, 1000, 1)
        self.assertAlmostEqual(sum(m.values()), 1.0)


class PluginTests(unittest.TestCase):
    def test_builtin_parts_registered_without_torch(self):
        load_builtin()
        self.assertIn("llama", MODELS.names())
        self.assertEqual(OPTIMIZERS.names(), ["adamw", "muon"])
        self.assertEqual(SCHEDULES.names(), ["cosine", "wsd"])
        self.assertEqual(TASKS.names(), ["alghafa_exams", "arabicmmlu", "arc_easy", "hellaswag"])

    def test_load_builtin_twice_is_safe(self):
        load_builtin()
        load_builtin()

    def test_unknown_part_lists_choices(self):
        with self.assertRaisesRegex(KeyError, "available"):
            OPTIMIZERS.get("sgd")


class ConfigFileTests(unittest.TestCase):
    def test_size_configs_load_and_parameter_counts(self):
        # parameters = tied embedding + per layer (4 h^2 attention + 3 h*inter MLP); the overnight model was 109.5M
        for name, expected_m in {"s50": 42, "s110": 109, "s135": 137}.items():
            c = C.load(os.path.join(CONF, f"{name}.toml")).model
            n = c.vocab_size * c.hidden_size + c.layers * (
                4 * c.hidden_size**2 + 3 * c.hidden_size * c.intermediate_size
            )
            self.assertAlmostEqual(n / 1e6, expected_m, delta=1.5)


class CodeVersionTests(unittest.TestCase):
    def test_stable(self):
        self.assertEqual(M.code_version(), M.code_version())
        self.assertEqual(len(M.code_version()), 12)


if __name__ == "__main__":
    unittest.main()
