"""Per-step logging (--step-log) and the per-question / within-response analyses. No GPU."""
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from fakes import FakeEaModel, FakeTokenizer  # noqa: E402
from specdec.eagle_runner import EagleRunner, instrument_steps, step_record  # noqa: E402

# A tree as EAGLE passes it to evaluate_posterior: root-to-leaf paths, root first, -1 padding.
#   root 1 -> 2 -> 4 -> 6
#               -> 5
#          -> 3
PATHS = [[1, 2, 4, 6], [1, 2, 5, -1], [1, 3, -1, -1]]


class TestStepRecord(unittest.TestCase):
    def test_stop_at_leaf(self):
        self.assertEqual(step_record(PATHS, 0, 3), [3, 3, 0])
        self.assertEqual(step_record(PATHS, 2, 1), [1, 1, 0])

    def test_stop_inside_tree_counts_children(self):
        self.assertEqual(step_record(PATHS, 0, 1), [1, 3, 2])     # node 2 offered 4 and 5
        self.assertEqual(step_record(PATHS, 0, 2), [2, 3, 1])     # node 4 offered 6

    def test_nothing_accepted(self):
        self.assertEqual(step_record(PATHS, 0, 0), [0, 3, 2])     # the root offered 2 and 3


class SteppingModel(FakeEaModel):
    """FakeEaModel whose eagenerate calls its module's evaluate_posterior once per step."""
    module = None

    def eagenerate(self, input_ids, **kw):
        out, new_token, idx = super().eagenerate(input_ids, **kw)
        for _ in range(idx + 1):
            type(self).module.evaluate_posterior("logits", PATHS, None)
        return out, new_token, idx


class TestInstrumentSteps(unittest.TestCase):
    def setUp(self):
        self.mod = types.ModuleType("fake_ea_model")
        self.mod.evaluate_posterior = lambda logits, candidates, lp: (0, 1, "p")
        SteppingModel.module = self.mod
        self.model = SteppingModel(FakeTokenizer(), n_tokens=9, accept_per_step=1, extra_after_stop=0)

    def runner(self):
        return EagleRunner(self.model, max_new_tokens=64, sync=lambda: None,
                           to_device=lambda ids: [ids], seed_fn=lambda i: None)

    def test_rows_carry_one_entry_per_step_and_reset_each_turn(self):
        instrument_steps(self.model, module=self.mod)
        r = self.runner()
        for _ in range(2):
            rec = r.generate([1, 2, 3], "spec")
            self.assertEqual(len(rec["step_log"]), rec["verify_steps"])
            self.assertEqual(rec["step_log"][0], [1, 3, 2])
            self.assertEqual(len(rec["output_pieces"]), rec["output_tokens"])
            self.assertNotIn("step_log_error", rec)
        self.assertNotIn("step_log", r.generate([1, 2, 3], "ar"))

    def test_off_by_default(self):
        self.assertNotIn("step_log", self.runner().generate([1, 2, 3], "spec"))

    def test_wrapping_twice_records_once(self):
        instrument_steps(self.model, module=self.mod)
        instrument_steps(self.model, module=self.mod)
        rec = self.runner().generate([1, 2, 3], "spec")
        self.assertEqual(len(rec["step_log"]), rec["verify_steps"])

    def test_recording_failure_does_not_stop_generation(self):
        self.mod.evaluate_posterior = lambda logits, candidates, lp: (99, 1, "p")   # bad path index
        instrument_steps(self.model, module=self.mod)
        rec = self.runner().generate([1, 2, 3], "spec")
        self.assertEqual(rec["step_log"], [])
        self.assertIn("IndexError", rec["step_log_error"])

    def test_missing_function_is_an_error(self):
        with self.assertRaises(RuntimeError):
            instrument_steps(self.model, module=types.ModuleType("empty"))


class TestAnalyses(unittest.TestCase):
    def test_per_question_oracle(self):
        import analyze_per_question as apq
        # two shapes, two questions; each shape is the better one on one question
        def row(q, v, d):
            return {"qid_turn": q, "wall_time": 0.02 * v + 0.001 * d + 0.05, "new_tokens": 100,
                    "verify_steps": v, "draft_forwards": d}
        runs = {"eagle3_s9_k10_b60": {"b:1:0": row("b:1:0", 10, 90), "b:2:0": row("b:2:0", 25, 225)},
                "eagle3_s6_k16_b60": {"b:1:0": row("b:1:0", 14, 84), "b:2:0": row("b:2:0", 20, 120)}}
        res, per_q = apq.analyse("b", runs)
        self.assertAlmostEqual(res["verify_ms"], 20.0, places=3)
        self.assertAlmostEqual(res["draft_pass_ms"], 1.0, places=3)
        self.assertEqual(res["best_single"], "eagle3_s6_k16_b60")
        self.assertEqual([r["best_shape"] for r in per_q], ["eagle3_s9_k10_b60", "eagle3_s6_k16_b60"])
        # 8x10: 0.29 + 0.725 s; 5x16: 0.364 + 0.52 s; oracle 0.29 + 0.52 s
        self.assertAlmostEqual(res["oracle_vs_single"], 0.884 / 0.81, places=4)
        self.assertEqual(apq.mt_bench_category("mt_bench:131:1"), "extraction")

    def test_within_response_split_and_html(self):
        import analyze_within_response as awr
        flat = awr.describe([[2] * 10, [6] * 10])
        self.assertAlmostEqual(flat["within_share"], 0.0)
        mixed = awr.describe([[2, 6] * 5, [2, 6] * 5])
        self.assertAlmostEqual(mixed["within_share"], 1.0)
        self.assertAlmostEqual(mixed["lag1"], -1.0)
        rows = [{"question_id": 1, "turn": 0, "new_tokens": 5, "bench": "qa",
                 "step_log": [[1, 1, 0], [2, 4, 3]], "output_pieces": ["a", " b", " <c>", " d", " e"]}]
        sr = awr.stop_reasons(rows)
        self.assertAlmostEqual(sr["leaf_share"], 0.5)
        self.assertAlmostEqual(sr["miss_children"], 3.0)
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "s.html")
            awr.write_html(out, [(("cfg", "qa"), rows)], 5)
            text = open(out, encoding="utf-8").read()
            self.assertIn("a b</span>", text)
            self.assertIn("&lt;c&gt; d e</span>", text)
            self.assertEqual(text.count("class='leaf' style"), 1)


if __name__ == "__main__":
    unittest.main()
