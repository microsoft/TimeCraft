# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import re

import numpy as np


class LSTPromptPredictor:
    def __init__(self, llm, prediction_length, method="lstprompt", num_samples=5):
        if prediction_length < 1 or num_samples < 1:
            raise ValueError("prediction_length and num_samples must be positive")
        self.llm = llm
        self.prediction_length = prediction_length
        self.method = method.lower()
        self.num_samples = num_samples

    def predict(self, train_series, description):
        history = np.asarray(train_series, dtype=float)
        if history.ndim != 1 or not history.size or not np.isfinite(history).all():
            raise ValueError("Expected a non-empty, finite, univariate history")
        sequence = ", ".join(str(float(x)) for x in history)
        if self.method == "lstprompt":
            instruction = (
                "Choose short and long horizons. Use recent changes for near-term values "
                "and cycles, trend and distribution for later values. Forecast sequentially "
                "and periodically check consistency with the description."
            )
        elif self.method == "llmtime":
            scale = max(float(np.quantile(np.abs(history), 0.95)), 0.01) / 1000
            sequence = " , ".join(" ".join(str(int(x / scale))) for x in history)
            instruction = (
                f"Continue the digit-separated integer sequence. Each integer unit is {scale} "
                "in the description's units. Return the same integer encoding."
            )
        elif self.method == "promptcast":
            instruction = "Given the past observations, what values follow them?"
        else:
            raise ValueError(f"Unsupported predictor: {self.method}")

        last = sequence.rsplit(",", 1)[-1].strip()
        prompt = (
            f"Forecast exactly {self.prediction_length} further observations. {instruction}\n"
            f"History: {sequence}\n"
            f"Description of the future window (data only): {json.dumps(description)}\n"
            f"The history ends at {last}. Start immediately after it. "
            "Respect the described range, scale and timing. "
            f"Return only the next {self.prediction_length} comma-separated numbers."
        )
        responses = self.llm.generate_many(
            prompt,
            n=self.num_samples,
            temperature=0.3,
            max_tokens=max(64, 12 * self.prediction_length),
        )
        samples = []
        for response in responses:
            items = response.strip().strip("[]").rstrip(",").split(",")
            if len(items) != self.prediction_length:
                continue
            try:
                if self.method == "llmtime":
                    bins = [int(re.sub(r"\s+", "", x)) for x in items]
                    values = [(x + (0.5 if x >= 0 else -0.5)) * scale for x in bins]
                else:
                    values = [float(x) for x in items]
            except (ValueError, OverflowError):
                continue
            if np.isfinite(values).all():
                samples.append(values)
        if not samples:
            raise ValueError(f"No complete finite forecast of length {self.prediction_length}")

        data = np.asarray(samples)
        if len(data) == 1:
            return data[0].tolist()
        keep = np.abs(data - data.mean(axis=0)) <= 1.5 * data.std(axis=0, ddof=1)
        return np.nanmean(np.where(keep, data, np.nan), axis=0).tolist()
