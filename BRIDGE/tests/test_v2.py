import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from self_refine.feedback import DIMENSIONS, TimeSeriesFeedback, target_facts
from self_refine.multi_agent import MultiAgentRefiner, complete_description
from self_refine.seasonal import seasonal_forecast
from self_refine_main import main


class SeasonalTests(unittest.TestCase):
    history = [3, 1, 3, 5] * 10
    text = "A mean value of 8 and a standard deviation of 2."

    def test_correct_phase_and_window_scale(self):
        raw = [100] * 6
        result = seasonal_forecast(self.history, self.text, raw)
        self.assertEqual(result["lag"], 4)
        self.assertAlmostEqual(result["weight"], 1.0)
        values = result["prediction"]
        self.assertAlmostEqual(np.mean(values), 8)
        self.assertAlmostEqual(np.std(values, ddof=1), 2)
        self.assertEqual(values.index(max(values)), 3)
        self.assertEqual(values[1], values[5])
        self.assertEqual(raw, [100] * 6)

    def test_flat_linear_short_and_unstable_series_abstain(self):
        for history in ([5] * 32, list(range(40)), [1, 2], self.history[:-4] + [3, 5, 3, 1]):
            with self.subTest(history=history):
                result = seasonal_forecast(history, self.text, [10, 20])
                self.assertEqual(result["weight"], 0)
                self.assertEqual(result["prediction"], [10, 20])
        result = seasonal_forecast(self.history, self.text, [10])
        self.assertEqual(result["reason"], "flat_profile")

    def test_avoid_spurious_cycle_after_level_shift(self):
        history = self.history * 5 + [6, 4, 6, 8]
        self.assertEqual(seasonal_forecast(history, self.text, [10] * 5)["reason"], "no_historical_gain")

    def test_missing_conflicting_or_invalid_units_leave_original_unchanged(self):
        for text in [
            "mean 10",
            "mean 8% and standard deviation 1",
            "mean 1,000 and standard deviation 1",
            "mean 8, mean 9 and standard deviation 1",
            "mean 8 and standard deviation -1",
            "mean 8 and standard deviation 0",
            "mean 1e999 and standard deviation 2",
        ]:
            with self.subTest(text=text):
                result = seasonal_forecast(self.history, text, [1, 2, 3])
                self.assertEqual(result["reason"], "missing_or_ambiguous_stats")
                self.assertEqual(result["prediction"], [1, 2, 3])

    def test_signed_and_scientific_notation(self):
        result = seasonal_forecast(self.history, "Mean is -1e1, standard deviation: .5.", [0] * 4)
        self.assertAlmostEqual(np.mean(result["prediction"]), -10.0)

    def test_nonfinite_and_wrong_shapes_fail(self):
        for values in ([], [np.nan], [[1, 2]]):
            with self.assertRaises(ValueError):
                seasonal_forecast(self.history, self.text, values)


class FinalAuditTests(unittest.TestCase):
    def run_loop(self, errors, *, baseline=False, start="seed", downgrade=False):
        llm, predictor = Mock(), Mock()
        target = [0, 3, 0, -2, 0]
        predictor.predict.side_effect = [
            [x + error for x in target] if error is not None else [1] for error in errors
        ]

        def generate(prompt, **kwargs):
            if prompt.startswith("You are the scientist"):
                score = 3 if downgrade and "prominent local" in prompt.lower() else 4
                return json.dumps({"scores": dict.fromkeys(DIMENSIONS, score)})
            return start

        llm.generate.side_effect = generate
        refiner = MultiAgentRefiner(
            llm, TimeSeriesFeedback(llm=llm), predictor, [9, 10], target, baseline=baseline
        )
        text, log = refiner.refine(start)
        self.assertEqual(predictor.predict.call_count, len(errors))
        self.assertTrue(all(call.args[0] == [9, 10] for call in predictor.predict.call_args_list))
        return text, log

    def test_only_fill_missing_facts(self):
        facts = target_facts([0, 3, 0, -2, 0])
        text = "Over 5 steps, a peak occurs at step 2."
        amended = complete_description(text, facts)
        self.assertEqual(amended, text + " A prominent local low occurs at step 4.")
        self.assertEqual(complete_description(amended, facts), amended)

    def test_preserve_v1_log_and_call_count(self):
        _, log = self.run_loop([4], baseline=True)
        self.assertNotIn("audit", log)
        self.assertNotIn("seasonal", log)
        self.assertNotIn("raw_prediction", log)
        self.assertEqual(log["unique_evaluations"], 1)

    def test_first_review_failure_or_tie_avoids_resampling(self):
        for errors, downgrade in [([4, 5], False), ([4, 4], False), ([4, 1], True), ([4, None], False)]:
            text, log = self.run_loop(errors, downgrade=downgrade)
            self.assertEqual(text, "seed")
            self.assertEqual(log["audit"]["reason"], "first_review_failed")

    def test_recheck_rejects_chance_wins_and_invalid_lengths(self):
        for errors, reason in [
            ([4, 2, 2, 3], "repeat_failed"),
            ([4, 2, 2, 2], "repeat_failed"),
            ([4, 2, 2, None], "invalid_repeat"),
        ]:
            text, log = self.run_loop(errors)
            self.assertEqual(text, "seed")
            self.assertEqual(log["final_feedback"]["mae"], 4)
            self.assertEqual(log["audit"]["reason"], reason)

    def test_two_wins_accept_and_preserve_raw_vs_repeat_metrics(self):
        text, log = self.run_loop([4, 2, 3, 1])
        self.assertTrue(log["audit"]["accepted"])
        self.assertIn("5 steps", text)
        self.assertEqual(log["audit"]["v1_feedback"]["mae"], 4)
        self.assertEqual(log["audit"]["proposal_repeat_mae"], 1)
        self.assertEqual(log["final_feedback"]["mae"], 2)
        self.assertEqual(log["seasonal"]["metrics"]["mae"], 2)
        self.assertEqual(log["seasonal"]["prediction"], log["raw_prediction"])

    def test_no_extra_requests_when_complete(self):
        text, log = self.run_loop([4], start="5 steps with peaks and dips.")
        self.assertEqual(log["audit"]["reason"], "no_edit_needed")
        self.assertEqual(text, log["audit"]["v1_text"])


class CliComparisonTests(unittest.TestCase):
    @patch("self_refine_main.ChatLLM")
    def test_same_v1_prefix_then_audit_and_forecast(self, client):
        llm = client.return_value
        llm.generate.side_effect = lambda prompt, **kwargs: (
            json.dumps({"scores": dict.fromkeys(DIMENSIONS, 4)})
            if prompt.startswith("You are the scientist")
            else "Over 4 steps, mean 3 and standard deviation 1.63."
        )
        llm.generate_many.side_effect = lambda prompt, **kwargs: [
            "3, 2, 3, 4" if "prominent local" in prompt.lower() else "0, 0, 0, 0"
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            csv = path / "wave.csv"
            csv.write_text("value\n" + "3\n1\n3\n5\n" * 11)
            args = [
                "--refine",
                "--dataset_name",
                "wave",
                "--ts_file",
                str(csv),
                "--prediction_length",
                "4",
                "--num_samples",
                "1",
                "--team_iterations",
                "1",
            ]
            output = path / "out.json"
            main(args + ["--baseline", "--output_file", str(output)])
            baseline = json.loads(output.read_text())
            main(args + ["--output_file", str(output)])
            enhanced = json.loads(output.read_text())
        self.assertEqual(baseline["rounds"], enhanced["rounds"])
        self.assertEqual(baseline["final_feedback"], enhanced["audit"]["v1_feedback"])
        self.assertEqual(baseline["final_text"], enhanced["audit"]["v1_text"])
        self.assertEqual(enhanced["audit"]["reason"], "confirmed")
        self.assertEqual(enhanced["final_feedback"]["mae"], 0.5)
        self.assertLess(enhanced["seasonal"]["metrics"]["mae"], 0.01)
