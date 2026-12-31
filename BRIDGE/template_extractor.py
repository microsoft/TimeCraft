# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Generalize approved descriptions into a reusable BRIDGE template library."""

import json
import re
from pathlib import Path
from string import Formatter


WINDOW_FIELDS = (
    "min_value",
    "max_value",
    "mean_value",
    "std_value",
    "peak_steps",
    "dip_steps",
    "trend",
    "variability_summary",
)
FIELDS = (
    "dataset_name",
    "frequency",
    "data_description",
    "domain",
    "start_date",
    "end_date",
    "total_steps",
    "prediction_length",
    *WINDOW_FIELDS,
)


class TemplateExtractor:
    def __init__(self, llm, feedback_tool=None, output_template_file="templates/description_template.json"):
        self.llm = llm
        self.path = Path(output_template_file)

    def generate_template_from_final_text(self, final_text):
        slots = ", ".join("{" + name + "}" for name in FIELDS)
        return self.llm.generate(
            "Generalize this time series description. Replace all dataset names, dates, "
            "measurements, step indices and trends with these placeholders as appropriate: "
            f"{slots}. Include {{prediction_length}}. Omit instance-specific details. "
            "Return just the reusable paragraph.\n" + json.dumps(final_text)
        ).strip()

    def extract_templates_from_refinement_result(self, refinement_json_path):
        result = json.loads(Path(refinement_json_path).read_text(encoding="utf-8"))
        if not result.get("final_text"):
            raise ValueError("Expected a refinement JSON with final_text")
        template = self.generate_template_from_final_text(result["final_text"])
        # Short model answers sometimes omit the horizon or retain the source direction.
        template = re.sub(
            r"\b(rising|falling|flat|upward|downward|increasing|decreasing)\b",
            "{trend}",
            template,
            flags=re.I,
        )
        if "{prediction_length}" not in template:
            template = "The prediction length is {prediction_length} steps. " + template
        dataset = result.get("settings", {}).get("dataset", "")
        # Match dataset names even when an agent changes spaces or punctuation.
        name_pattern = r"\W*".join(map(re.escape, re.findall(r"\w", dataset)))
        # Validate the actual format string, without a second model or dummy data.
        fields = set()
        for literal, name, spec, conversion in Formatter().parse(template):
            if re.search(r"\d", literal) or (
                name_pattern and re.search(rf"\b{name_pattern}\b", literal, re.I)
            ):
                raise ValueError("Template still contains a dataset name or numeric value")
            if name is not None:
                if name not in FIELDS or spec or conversion:
                    raise ValueError(f"Unsupported template field: {name}")
                fields.add(name)
        if "prediction_length" not in fields or not fields.intersection(WINDOW_FIELDS):
            raise ValueError("Template requires prediction_length and a descriptive field")

        library = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else []
        if not isinstance(library, list) or not all(isinstance(item, str) for item in library):
            raise ValueError("Expected a JSON list of templates")
        key = " ".join(template.casefold().split())
        if not any(" ".join(item.casefold().split()) == key for item in library):
            library.append(template)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(library, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{len(library)} template(s) in {self.path}")
