import re

import numpy as np
from scipy.signal import correlate, detrend, find_peaks


def _stat(text, label):
    pattern = (
        rf"\b{label}\b(?:\s+(?:of|is))?\s*[:=]?\s*"
        r"([-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)"
        r"(?![\w]|[.,]\d|\s*%)"
    )
    values = {float(s) for s in re.findall(pattern, text, flags=re.I)}
    if len(values) == 1:
        value = values.pop()
        if np.isfinite(value):
            return value


def _cycle(history):
    if len(history) < 12:
        return None
    residual = detrend(history)
    if np.linalg.norm(residual) <= 1e-10 * np.linalg.norm(history):
        return None
    ac = correlate(residual, residual, mode="full")[len(history) - 1 :]
    ac /= ac[0]
    peaks, _ = find_peaks(ac[: len(history) // 3 + 2], height=0.4, prominence=0.1)
    if len(peaks):
        lag = int(peaks[np.argmax(ac[peaks])])
        if lag >= 3:
            return lag


def seasonal_forecast(history, description, forecast):
    past = np.asarray(history, dtype=float)
    raw = np.asarray(forecast, dtype=float)
    if any(x.ndim != 1 or not x.size or not np.isfinite(x).all() for x in (past, raw)):
        raise ValueError("Expected finite, non-empty, univariate history and forecast")
    result = dict(prediction=raw.tolist(), lag=None, weight=0.0)
    lag = _cycle(past)
    if lag is None:
        return dict(result, reason="no_clear_cycle")
    result["lag"] = lag
    previous, recent = past[-2 * lag : -lag], past[-lag:]
    if np.ptp(previous) == 0 or np.ptp(recent) == 0:
        return dict(result, reason="flat_cycle")
    weight = float(np.corrcoef(previous, recent)[0, 1])
    if not np.isfinite(weight) or weight < 0.6:
        return dict(result, reason="unstable_cycle")
    if np.abs(recent - previous).mean() >= np.abs(recent - previous[-1]).mean():
        return dict(result, reason="no_historical_gain")
    mean = _stat(description, r"mean(?:\s+value)?")
    std = _stat(description, r"standard\s+deviation")
    if mean is None or std is None or std <= 0:
        return dict(result, reason="missing_or_ambiguous_stats")
    profile = np.resize(recent, raw.size)
    if np.ptp(profile) == 0:
        return dict(result, reason="flat_profile")
    with np.errstate(over="ignore", invalid="ignore"):
        adjusted = mean + std * ((profile - profile.mean()) / profile.std(ddof=1))
        blended = weight * adjusted + (1 - weight) * raw
    if not np.isfinite(blended).all():
        return dict(result, reason="invalid_scale")
    return dict(prediction=blended.tolist(), lag=lag, weight=weight, reason="blended")
