# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from llm_agents import ChatLLM
from self_refine.feedback import TimeSeriesFeedback, target_facts
from self_refine.multi_agent import MultiAgentRefiner
from self_refine.predictor import LSTPromptPredictor
from ts_to_text import load_dataset


def load_window(path, horizon):
    data = pd.read_csv(path)
    # Same convention as upstream: timestamp, value. Also accept value-only CSV.
    values = data.iloc[:, 1 if data.shape[1] > 1 else 0].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Time series must contain only finite numbers")
    if horizon is None:
        horizon = len(values) - int(0.8 * len(values))
    if not 0 < horizon < len(values):
        raise ValueError("prediction_length must leave non-empty history and target windows")
    return values[:-horizon].tolist(), values[-horizon:].tolist()


def initial_description(dataset, path, target):
    bank = Path(path or "dataset_description_bank.json")
    if not path and not bank.exists():
        facts = target_facts(target)
        return (
            f"{dataset}. Over the next {len(target)} steps, values range from "
            f"{facts['min']} to {facts['max']}, with mean {facts['mean']} "
            f"and standard deviation {facts['std']}."
        )
    entry = load_dataset(dataset, bank)
    text = entry.get("description") or entry.get("future_description")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"No description for {dataset!r} in {bank}")
    return text


def run_refinement(args):
    output = Path(args.output_file or f"{args.dataset_name}_multi_agent_refinement_result.json")
    if any(
        path and Path(path).resolve() == output.resolve()
        for path in (args.ts_file, args.json_file, args.feedback_example_file)
    ):
        raise ValueError("Refinement output must differ from the input files")
    history, target = load_window(args.ts_file, args.prediction_length)
    text = initial_description(args.dataset_name, args.json_file, target)
    llm = ChatLLM(model=args.openai_model, api_key=args.openai_key)
    refiner = MultiAgentRefiner(
        llm=llm,
        feedback_tool=TimeSeriesFeedback(llm=llm, input_instance=args.feedback_example_file),
        predictor=LSTPromptPredictor(llm, len(target), args.predictor_method, args.num_samples),
        history=history,
        actual_series=target,
        team_max_iterations=args.team_iterations,
        global_max_iterations=args.global_iterations,
        baseline=args.baseline,
    )
    final, log = refiner.refine(text)
    log["settings"] = dict(
        dataset=args.dataset_name,
        model=args.openai_model,
        predictor=args.predictor_method,
        num_samples=args.num_samples,
        history_length=len(history),
        prediction_length=len(target),
        team_iterations=args.team_iterations,
        global_iterations=args.global_iterations,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(log, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"Window MAE: {log['initial_feedback']['mae']:.4f} -> {log['final_feedback']['mae']:.4f}")
    if "seasonal" in log:
        expert = log["seasonal"]
        print(f"Seasonal blend MAE: {expert['metrics']['mae']:.4f} ({expert['reason']})")
    print(f"{final}\nSaved to {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Time series data processing pipeline")

    parser.add_argument("--openai_key", help="OpenAI API key")

    # LLM settings
    parser.add_argument("--openai_model", default="gpt-4o-2024-05-13", help="OpenAI model name")
    parser.add_argument("--llm_optimize", action="store_true", help="Use LLM to optimize text descriptions")

    # Time series files and descriptions
    parser.add_argument("--ts_file", help="CSV file containing time series data")
    parser.add_argument("--dataset_name", help="Name/ID of the dataset for description templates")
    parser.add_argument(
        "--prediction_length", type=int, help="Target length (refine uses last 20%%, ts_to_text uses 168)"
    )
    parser.add_argument("--ts_to_text", action="store_true", help="Generate window descriptions")
    parser.add_argument("--dataset_template_file", help="Path to dataset template JSON file")
    parser.add_argument("--description_template_file", help="Path to description template JSON file")
    parser.add_argument("--json_file", help="Description bank or dataset metadata JSON")

    # Output files
    parser.add_argument("--output_file", help="Refinement output JSON")
    parser.add_argument(
        "--output_template_file",
        default="templates/description_template.json",
        help="Path to save extracted templates",
    )

    # Candidate collection / extraction
    parser.add_argument(
        "--collect_candidate", action="store_true", help="Collect text candidates from the web"
    )
    parser.add_argument(
        "--extract_template", action="store_true", help="Extract a template from a refinement result"
    )
    parser.add_argument("--template_input_file", help="Input file path for template extraction")

    # Feedback & Evaluation
    parser.add_argument("--feedback_example_file", help="Optional JSONL review examples")

    # Multi-agent refinement
    parser.add_argument("--refine", action="store_true", help="Run the multi-agent self-refinement process")

    parser.add_argument(
        "--baseline", action="store_true", help="Run V1 without the final audit or seasonal expert"
    )
    parser.add_argument("--team_iterations", type=int, default=3, help="Maximum edits per team per round")
    parser.add_argument("--global_iterations", type=int, default=2, help="Maximum collaborative rounds")

    parser.add_argument(
        "--predictor_method", choices=["lstprompt", "llmtime", "promptcast"], default="lstprompt"
    )
    parser.add_argument("--num_samples", type=int, default=5, help="Forecast samples per candidate")
    args = parser.parse_args(argv)

    if not any((args.refine, args.extract_template, args.ts_to_text, args.collect_candidate)):
        parser.print_help()
        return
    if (args.refine or args.ts_to_text) and not (args.ts_file and args.dataset_name):
        parser.error("--ts_file and --dataset_name are required for refinement and description generation")

    if args.collect_candidate:
        from llm_agents.agent import Agent
        from llm_agents.tools.bing import AzureBingSearchTool

        agent = Agent(
            llm=ChatLLM(model=args.openai_model, api_key=args.openai_key), tools=[AzureBingSearchTool()]
        )
        result = agent.run("Collect reports describing time series across domains. Include text and links.")
        Path("output.csv").write_text(result or "", encoding="utf-8")

    if args.refine:
        run_refinement(args)

    if args.extract_template:
        from template_extractor import TemplateExtractor

        if not args.template_input_file:
            parser.error("--template_input_file is required for extracting templates")
        llm = ChatLLM(model=args.openai_model, api_key=args.openai_key)
        extractor = TemplateExtractor(llm, output_template_file=args.output_template_file)
        extractor.extract_templates_from_refinement_result(args.template_input_file)

    if args.ts_to_text:
        from ts_to_text import generate_text_description_for_time_series

        generate_text_description_for_time_series(
            file_path=args.ts_file,
            prediction_length=168 if args.prediction_length is None else args.prediction_length,
            json_file=args.json_file,
            model=args.openai_model,
            dataset_name=args.dataset_name,
            llm_optimize=args.llm_optimize,
            llm_api_key=args.openai_key,
            dataset_template_file=args.dataset_template_file,
            description_template_file=args.description_template_file,
        )


if __name__ == "__main__":
    main()
