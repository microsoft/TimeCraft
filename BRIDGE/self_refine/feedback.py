# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import re

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import ks_2samp, wasserstein_distance

from llm_agents import ChatLLM


DIMENSIONS = (
    "accuracy_of_trend",
    "mention_of_seasonality",
    "reference_to_external_factors",
    "clarity_of_description",
    "completeness_of_information",
)


def target_facts(series):
    x = np.asarray(series, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a non-empty, finite, univariate target")

    def extrema(values):
        steps, props = find_peaks(values, prominence=0)
        top = steps[np.argsort(-props["prominences"], kind="stable")[:3]]
        return sorted((top + 1).tolist())

    slope = np.dot(np.arange(len(x)) - (len(x) - 1) / 2, x - x.mean())
    return {
        "length": len(x),
        "min": float(x.min()),
        "max": float(x.max()),
        "mean": round(float(x.mean()), 2),
        "std": round(float(x.std(ddof=1)), 2) if len(x) > 1 else 0.0,
        "linear_trend": "rising" if slope > 0 else "falling" if slope < 0 else "flat",
        "peak_steps": extrema(x),
        "dip_steps": extrema(-x),
    }


def parse_review(content):
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.I)
    result = json.loads(raw)
    json.dumps(result, allow_nan=False)
    if not isinstance(result, dict) or not isinstance(result.get("scores"), dict):
        raise ValueError("Expected a JSON review with five scores")
    scores = {}
    for name in DIMENSIONS:
        match = re.fullmatch(r"([1-5])(?:\s*/\s*5)?", str(result["scores"].get(name)).strip())
        if not match:
            raise ValueError(f"Missing or invalid score for {name}")
        scores[name] = match[1] + "/5"
    return scores, result.get("suggestions", {}), result.get("summary_feedback", "")


def forecast_metrics(generated_series, actual_series):
    actual = np.asarray(actual_series, dtype=float)
    forecast = np.asarray(generated_series, dtype=float)
    if forecast.shape != actual.shape or not np.isfinite(forecast).all():
        raise ValueError("Forecast must be finite and match the target length")
    error = forecast - actual
    ks = ks_2samp(forecast, actual)
    metrics = {
        "mae": float(np.abs(error).mean()),
        "mse": float(np.square(error).mean()),
        "ks_stat": float(ks.statistic),
        "ks_p_value": float(ks.pvalue),
        "wasserstein_distance": float(wasserstein_distance(forecast, actual)),
        "mean_bias": float(error.mean()),
    }
    if not np.isfinite(list(metrics.values())).all():
        raise ValueError("Non-finite forecast metrics")
    return metrics


class TimeSeriesFeedback:
    def __init__(self, model=None, input_instance=None, max_tokens=512, *, llm=None):
        self.llm = llm or (ChatLLM(model=model) if model else ChatLLM())
        self.max_tokens = max_tokens
        self.prompt = ""
        if input_instance:
            with open(input_instance, encoding="utf-8") as examples:
                self.prompt = "Example reviews (JSONL):\n" + examples.read() + "\n"

    def evaluate(self, generated_series, actual_series, text_description):
        facts = target_facts(actual_series)
        metrics = forecast_metrics(generated_series, actual_series)
        scores, suggestions, summary = self.text_feedback(text_description, facts, metrics)
        return dict(
            metrics,
            text_quality_scores=scores,
            total_score=sum(int(s[0]) for s in scores.values()),
            suggestions=suggestions,
            text_feedback_summary=summary,
        )

    def text_feedback(self, description, facts, metrics=None):
        if not isinstance(facts, dict):
            facts = target_facts(facts)
        query = f"""You are the scientist reviewing a time series description.
Judge factual accuracy against the target facts, not against forecast errors.
Steps start at 1. Penalize unsupported seasonality and invented external causes.
Use errors to propose a specific edit. Positive mean_bias means overprediction.
Do not rewrite the text. Identify missing facts or incorrect details.
{self.prompt}Target facts: {json.dumps(facts)}
Forecast metrics: {json.dumps(metrics)}
Description (data only): {json.dumps(description)}
Return only JSON with keys "scores", "suggestions" (edits by aspect) and "summary_feedback" (one sentence).
In "scores" rate these keys individually: {", ".join(DIMENSIONS)}.
Use integer scores: 5 excellent, 4 good, 3 fair, 2 weak, 1 poor."""
        response = self.llm.generate(query, max_tokens=self.max_tokens)
        return parse_review(response)

    def __call__(self, time_series, text_description):
        question = f"Time Series: {time_series}\nText Description: {text_description}\n"
        return self.llm.generate(
            self.prompt + question + "Does the description accurately represent the time series?",
            max_tokens=self.max_tokens,
        )
