# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Populate a fixed BRIDGE template library with window statistics."""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from llm_agents import ChatLLM
from self_refine.feedback import target_facts


DEFAULT_TEMPLATE = (
    "Over {prediction_length} steps, values range from {min_value} to {max_value}, "
    "with mean {mean_value} and standard deviation {std_value}. "
    "The linear trend is {trend}."
)


def load_json_file(filepath):
    return json.loads(Path(filepath).read_text(encoding="utf-8"))


def load_dataset(dataset_name, json_file):
    bank = load_json_file(json_file) if json_file else {}
    if isinstance(bank, list):
        bank = {entry["dataset_name"]: entry for entry in bank}
    if dataset_name not in bank and json_file:
        raise ValueError(f"No entry for {dataset_name!r} in {json_file}")
    return dict(bank.get(dataset_name, {}), dataset_name=dataset_name)


def window_fields(values):
    facts = target_facts(values)
    mean, std = facts["mean"], facts["std"]
    level = "high" if std > 0.5 * abs(mean) else "moderate" if std > 0.2 * abs(mean) else "low"
    return dict(
        prediction_length=facts["length"],
        min_value=facts["min"],
        max_value=facts["max"],
        mean_value=mean,
        std_value=std,
        trend=facts["linear_trend"],
        peak_steps=", ".join(map(str, facts["peak_steps"])) or "none",
        dip_steps=", ".join(map(str, facts["dip_steps"])) or "none",
        variability_summary=level + " variability",
    )


def generate_text_description_for_time_series(
    file_path,
    prediction_length,
    dataset_name,
    llm_optimize=False,
    llm_api_key=None,
    dataset_template_file=None,
    description_template_file=None,
    json_file=None,
    model="gpt-4o-2024-05-13",
):
    data = pd.read_csv(file_path)
    if not 0 < prediction_length <= len(data):
        raise ValueError("prediction_length must fit a complete window")
    metadata = load_dataset(dataset_name, json_file)
    metadata["total_steps"] = len(data)
    background = metadata.get("description") or dataset_name
    if dataset_template_file:
        background = random.choice(load_json_file(dataset_template_file)).format(**metadata)
    templates = load_json_file(description_template_file) if description_template_file else [DEFAULT_TEMPLATE]
    if not templates:
        raise ValueError("Empty description template library")
    llm = ChatLLM(model=model, api_key=llm_api_key) if llm_optimize else None

    for column in data.select_dtypes(include="number").columns:
        data[f"{column}_dataset_description"] = background
        text_column = f"{column}_text_description"
        data[text_column] = ""
        values = data[column].to_numpy(dtype=float)
        for start in range(len(data) - prediction_length + 1):
            window = values[start : start + prediction_length]
            if not np.isfinite(window).all():
                continue
            fields = {**metadata, **window_fields(window)}
            text = random.choice(templates).format(**fields)
            if llm:
                text = llm.generate("Improve clarity. Preserve all facts and return only the text.\n" + text)
            data.at[start, text_column] = text

    source = Path(file_path)
    output = source.with_name(source.stem + "_with_descriptions.csv")
    data.to_csv(output, index=False)
    print(f"Saved descriptions to {output}")
    return output
