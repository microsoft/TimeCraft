import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from self_refine.feedback import DIMENSIONS, TimeSeriesFeedback, parse_review, target_facts
from self_refine.multi_agent import MultiAgentRefiner, improves
from self_refine.predictor import LSTPromptPredictor
from self_refine_main import initial_description, load_window, main


def review(score=4):
    return json.dumps({"scores": dict.fromkeys(DIMENSIONS, score), "suggestions": {"edit": "add trend"}})


class FeedbackTests(unittest.TestCase):
    def test_facts_and_one_based_extrema(self):
        facts = target_facts([-1, 3, -2, 4, 0])
        self.assertEqual(facts["peak_steps"], [2, 4])
        self.assertEqual(facts["dip_steps"], [3])
        self.assertEqual(facts["linear_trend"], "rising")
        self.assertEqual(target_facts([0])["std"], 0)
        self.assertEqual(target_facts([3, 3, 3])["peak_steps"], [])

    def test_target_not_prediction_is_reference(self):
        llm = Mock()
        llm.generate.return_value = review()
        scores = TimeSeriesFeedback(llm=llm).evaluate([0, 0], [1, 3], "example")
        self.assertEqual(scores["mae"], 2)
        self.assertEqual(scores["mse"], 5)
        self.assertEqual(scores["ks_stat"], 1)
        self.assertEqual(scores["wasserstein_distance"], 2)
        self.assertEqual(scores["mean_bias"], -2)
        self.assertIn('"max": 3.0', llm.generate.call_args.args[0])

    def test_critic_cannot_accept_invalid_reviews(self):
        fence = "```"
        scores, _, _ = parse_review(fence + "json\n" + review("5/5") + "\n" + fence)
        self.assertEqual(len(scores), 5)
        for raw in ("", "[]", '{"scores": {}}', review("5/10"), review(6), review(True)):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_review(raw)

    def test_both_objectives_and_strict_ties(self):
        original = dict(total_score=18, mae=10)
        for score, mae, expected in [
            (18, 9, True),
            (19, 10, True),
            (18, 10, False),
            (25, 11, False),
            (17, 0, False),
        ]:
            self.assertEqual(improves(dict(total_score=score, mae=mae), original), expected)


class PredictorTests(unittest.TestCase):
    def test_conditioning_and_sample_filter(self):
        llm = Mock()
        llm.generate_many.return_value = ["[1,2]", "1, 2", "1,2", "1,2", "100,100", "1", "nan,2"]
        prediction = LSTPromptPredictor(llm, 2, num_samples=7).predict([7, 8], "test description")
        self.assertEqual(prediction, [1, 2])
        prompt = llm.generate_many.call_args.args[0]
        self.assertIn("test description", prompt)
        self.assertIn("7.0, 8.0", prompt)
        self.assertEqual(llm.generate_many.call_args.kwargs["n"], 7)

    def test_reject_invalid_and_keep_single_sample(self):
        llm = Mock()
        predictor = LSTPromptPredictor(llm, 2, "promptcast", 1)
        for bad in ["inf, 0", "0", "0,1,2", "1, two"]:
            llm.generate_many.return_value = [bad]
            with self.assertRaises(ValueError):
                predictor.predict([1], "text")
        llm.generate_many.return_value = ["1.5,-2"]
        self.assertEqual(predictor.predict([1], "text"), [1.5, -2])

    def test_llmtime_encoding_uses_history_scale(self):
        llm = Mock()
        llm.generate_many.return_value = ["1 2, - 3 4"]
        values = LSTPromptPredictor(llm, 2, "llmtime").predict([1000], "example")
        self.assertEqual(values, [12.5, -34.5])
        self.assertIn("1 0 0 0", llm.generate_many.call_args.args[0])


class LoopTests(unittest.TestCase):
    def run_loop(self, drafts, errors, team=1, rounds=1):
        self.llm = Mock()
        self.prompts = []

        def generate(prompt, **opts):
            self.prompts.append(prompt)
            if prompt.startswith("You are the scientist"):
                return review(5 if '"bad"' in prompt else 4)
            role = (
                "manager"
                if "As manager," in prompt
                else ("micro" if "As the micro engineer" in prompt else "macro")
            )
            return drafts[role].pop(0)

        self.llm.generate.side_effect = generate
        self.predictor = Mock()

        def predict(history, text):
            self.assertEqual(history, [11])
            if text == "invalid":
                raise ValueError("Short forecast")
            return [errors[text]]

        self.predictor.predict.side_effect = predict
        refiner = MultiAgentRefiner(
            self.llm, TimeSeriesFeedback(llm=self.llm), self.predictor, [11], [0], team, rounds
        )
        return refiner.refine("start")

    def test_manager_regression_and_global_feedback(self):
        result, log = self.run_loop(
            {"micro": ["micro1", "best"], "macro": ["macro1", "best"], "manager": ["bad"]},
            {"start": 8, "micro1": 5, "macro1": 4, "best": 1, "bad": 10},
            rounds=2,
        )
        self.assertEqual(result, "best")
        self.assertEqual(len(log["rounds"]), 2)
        merge = log["rounds"][0]["steps"][-1]
        self.assertFalse(merge["accepted"])
        self.assertEqual(merge["feedback"]["total_score"], 25)
        self.assertEqual(log["rounds"][0]["selected_text"], "macro1")
        self.assertEqual(self.predictor.predict.call_count, 5)
        self.assertEqual(sum("As manager," in p for p in self.prompts), 1)
        self.assertEqual(sum('"text": "macro1"' in p and " engineer," in p for p in self.prompts), 2)

    def test_critique_of_rejected_draft_guides_next_revision(self):
        final, log = self.run_loop(
            {"micro": ["bad", "fixed"], "macro": ["invalid"], "manager": ["fixed"]},
            {"start": 5, "bad": 9, "fixed": 3},
            team=2,
        )
        self.assertEqual(final, "fixed")
        self.assertTrue(any('"text": "bad"' in p and "micro engineer" in p for p in self.prompts))
        self.assertIn("error", log["rounds"][0]["steps"][1]["feedback"])
        self.assertEqual(self.predictor.predict.call_count, 4)

    def test_manager_can_improve_both_teams(self):
        final, log = self.run_loop(
            {"micro": ["local"], "macro": ["trend"], "manager": ["combined"]},
            {"start": 8, "local": 5, "trend": 4, "combined": 2},
        )
        self.assertEqual(final, "combined")
        self.assertTrue(log["rounds"][0]["steps"][-1]["accepted"])
        self.assertEqual(log["final_feedback"]["mae"], 2)
        self.assertEqual(log["unique_evaluations"], 4)

    def test_malformed_synthesis_cannot_replace_winner(self):
        final, log = self.run_loop(
            {"micro": ["local"], "macro": ["trend"], "manager": ["invalid"]},
            {"start": 8, "local": 2, "trend": 5},
        )
        self.assertEqual(final, "local")
        self.assertIn("error", log["rounds"][0]["steps"][-1]["feedback"])

    def test_consensus_and_no_progress_stop_early(self):
        result, log = self.run_loop({"micro": ["start"], "macro": ["start"]}, {"start": 8}, team=3, rounds=2)
        self.assertEqual((result, len(log["rounds"]), self.predictor.predict.call_count), ("start", 1, 1))


class CliTests(unittest.TestCase):
    def test_split_missing_values_and_bank(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "data.csv"
            csv.write_text("value\n1\n2\n3\n4\n5\n")
            self.assertEqual(load_window(csv, None), ([1, 2, 3, 4], [5]))
            for n in [0, -1, 5]:
                with self.assertRaises(ValueError):
                    load_window(csv, n)
            csv.write_text("t,value\n1,0\n2,\n3,2\n")
            with self.assertRaises(ValueError):
                load_window(csv, 1)
            bank = Path(tmp) / "bank.json"
            bank.write_text('[{"dataset_name": "demo", "future_description": "seed"}]')
            self.assertEqual(initial_description("demo", bank, [1]), "seed")

    @patch("openai.ChatCompletion.create")
    def test_cli_end_to_end(self, create):
        def completion(messages, **options):
            prompt = messages[0]["content"]
            if prompt.startswith("Forecast"):
                self.assertNotIn("913.0", prompt)
                value = "911" if "seed" in prompt else "912"
            elif prompt.startswith("You are"):
                value = review()
            else:
                value = "revised"
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=value))])

        create.side_effect = completion
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "data.csv").write_text("time,value\na,1\nb,913\n")
            (path / "bank.json").write_text('{"demo": {"description": "seed"}}')
            output = path / "out" / "result.json"
            main(
                [
                    "--refine",
                    "--ts_file",
                    str(path / "data.csv"),
                    "--dataset_name",
                    "demo",
                    "--json_file",
                    str(path / "bank.json"),
                    "--output_file",
                    str(output),
                    "--openai_key",
                    "private-test-key",
                    "--team_iterations",
                    "1",
                    "--num_samples",
                    "1",
                ]
            )
            result = json.loads(output.read_text())
            self.assertEqual(result["final_text"], "revised")
            self.assertEqual(result["final_feedback"]["mae"], 1)
            self.assertNotIn("private-test-key", output.read_text())
            self.assertEqual(create.call_count, 6)


class TemplateTests(unittest.TestCase):
    def test_extract_deduplicate_and_reuse_on_new_series(self):
        from template_extractor import TemplateExtractor
        from ts_to_text import generate_text_description_for_time_series

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            source = path / "result.json"
            source.write_text('{"final_text": "Original", "settings": {"dataset": "Original"}}')
            library = path / "templates.json"
            llm = Mock()
            extractor = TemplateExtractor(llm, output_template_file=library)
            for invalid in [
                "Original {prediction_length} {mean_value}",
                "Ori ginal {prediction_length} {mean_value}",
                "Mean 42 over {prediction_length} {dataset_name}",
                "{prediction_length} {wrong_slot}",
                "{prediction_length} {dataset_name.__class__}",
            ]:
                llm.generate.return_value = invalid
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    extractor.extract_templates_from_refinement_result(source)
            self.assertFalse(library.exists())
            template = "{dataset_name} in {prediction_length} steps, mean {mean_value}, peaks {peak_steps}"
            for text in [template, template.replace(" ", "  ")]:
                llm.generate.return_value = text
                extractor.extract_templates_from_refinement_result(source)
            self.assertEqual(json.loads(library.read_text()), [template])
            data = path / "new.csv"
            data.write_text("time,value\na,-1\nb,2\nc,-1\n")
            out = generate_text_description_for_time_series(
                data, 3, "Unseen", description_template_file=library
            )
            self.assertIn("Unseen in 3 steps, mean 0.0, peaks 2", out.read_text())
            self.assertNotIn("Original", out.read_text())

    def test_source_direction_is_not_reused_on_declining_window(self):
        from template_extractor import TemplateExtractor
        from ts_to_text import window_fields

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "result.json"
            source.write_text('{"final_text": "Source series"}')
            library = Path(tmp) / "templates.json"
            llm = Mock()
            llm.generate.return_value = "The trend is rising. Mean {mean_value}."
            TemplateExtractor(llm, output_template_file=library).extract_templates_from_refinement_result(
                source
            )
            template = json.loads(library.read_text())[0]
            text = template.format(**window_fields([4, 3, 2]))
            self.assertIn("3 steps", text)
            self.assertIn("falling", text)
            self.assertNotIn("rising", text)

    def test_default_generation_without_credentials(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "x.csv").write_text("value\n0\n0\n")
            main(
                [
                    "--ts_to_text",
                    "--ts_file",
                    str(path / "x.csv"),
                    "--prediction_length",
                    "1",
                    "--dataset_name",
                    "zeros",
                ]
            )
            generated = (path / "x_with_descriptions.csv").read_text()
            self.assertIn("standard deviation 0.0", generated)
            self.assertNotIn("nan", generated.lower())
