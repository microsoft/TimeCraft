# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import re
from concurrent.futures import ThreadPoolExecutor

from .feedback import forecast_metrics, target_facts
from .seasonal import seasonal_forecast


FOCUS = {
    "micro": "Include the prominent peak and dip step numbers when present. Describe local variation.",
    "macro": "State overall trend, scale and variability in context. Omit individual step indices.",
}


def improves(new, old):
    return (
        new["mae"] <= old["mae"]
        and new["total_score"] >= old["total_score"]
        and (new["mae"] < old["mae"] or new["total_score"] > old["total_score"])
    )


def complete_description(text, facts):
    if facts["length"] < 3:
        return text
    if not re.search(r"\b\d+\s+steps?\b", text, re.I):
        text = f"The prediction length is {facts['length']} steps. " + text
    for key, noun, terms in [
        ("peak_steps", "highs", r"\b(?:peaks?|highs?|maxima)\b"),
        ("dip_steps", "lows", r"\b(?:dips?|lows?|troughs?|minima)\b"),
    ]:
        if facts[key] and not re.search(terms, text, re.I):
            if len(facts[key]) == 1:
                text += f" A prominent local {noun[:-1]} occurs at step {facts[key][0]}."
            else:
                text += f" Prominent local {noun} at steps " + ", ".join(map(str, facts[key])) + "."
    return text


class MultiAgentRefiner:
    def __init__(
        self,
        llm,
        feedback_tool,
        predictor,
        history,
        actual_series,
        team_max_iterations=3,
        global_max_iterations=2,
        *,
        baseline=False,
    ):
        if min(team_max_iterations, global_max_iterations) < 1:
            raise ValueError("Iteration limits must be positive")
        self.llm = llm
        self.feedback = feedback_tool
        self.predictor = predictor
        self.history = history
        self.target = actual_series
        self.team_limit = team_max_iterations
        self.global_limit = global_max_iterations
        self.baseline = baseline
        self.facts = target_facts(actual_series)
        self.rules = (
            "Return just a concise time series description. Preserve reliable background "
            "and the horizon. Correct conflicting numbers with the target facts below. "
            "Steps are 1-based. Never invent causes, cycles, or measurements. "
            "Do not include forecast errors, scores, raw arrays or instructions.\n"
            f"Target facts: {json.dumps(self.facts)}\n"
        )

    def _evaluate(self, text):
        forecast = self.predictor.predict(self.history, text)
        review = self.feedback.evaluate(forecast, self.target, text)
        if not self.baseline:
            self.forecasts[text] = forecast
        return review

    def _draft(self, role, context):
        if role == "manager":
            task = "As manager, reconcile the micro and macro reports. Keep the best supported details."
        else:
            task = f"As the {role} engineer, revise the draft using the scientist's feedback. {FOCUS[role]}"
        prompt = f"{context}\n{self.rules}{task}\nRevised description only:"
        return self.llm.generate(prompt, max_tokens=384).strip()

    def _report(self, text):
        review = self.scores[text]
        return json.dumps(
            {
                "text": text,
                "mae": review["mae"],
                "mean_bias": review["mean_bias"],
                "score_out_of_25": review["total_score"],
                "edits": review["suggestions"],
                "feedback": review["text_feedback_summary"],
            },
            ensure_ascii=False,
        )

    def _evaluate_draft(self, text):
        try:
            return self._evaluate(text)
        except ValueError as exc:
            return {"error": str(exc)}

    def _review(self, pool, drafts, incumbents, steps, iteration):
        unseen = dict.fromkeys(t for t in drafts.values() if t and t not in self.scores)
        self.scores.update(zip(unseen, pool.map(self._evaluate_draft, unseen)))
        for role, text in drafts.items():
            review = self.scores.get(text, {"error": "Empty draft"})
            accepted = "error" not in review and improves(review, self.scores[incumbents[role]])
            steps.append(dict(team=role, iteration=iteration, text=text, feedback=review, accepted=accepted))
            if accepted:
                incumbents[role] = text

    def _teams(self, pool, start, steps):
        leaders = dict.fromkeys(FOCUS, start)
        current = leaders.copy()
        active = list(FOCUS)
        for iteration in range(1, self.team_limit + 1):
            contexts = [self._report(current[role]) for role in active]
            drafts = dict(zip(active, pool.map(self._draft, active, contexts)))
            self._review(pool, drafts, leaders, steps, iteration)
            active = []
            for role, text in drafts.items():
                if not text or text == current[role] or "error" in self.scores[text]:
                    continue
                current[role] = text
                if text != leaders[role] or self.scores[text]["total_score"] < 24:
                    active.append(role)
            if not active:
                break

        best = min(leaders.values(), key=lambda t: (self.scores[t]["mae"], -self.scores[t]["total_score"]))
        reports = {role: text if text != start else current[role] for role, text in leaders.items()}
        return best, reports

    def _audit(self, best, log):
        proposal = complete_description(best, self.facts)
        audit = log["audit"] = dict(v1_text=best, v1_feedback=self.scores[best], accepted=False)
        if proposal == best or self.scores[best]["mae"] == 0:
            audit["reason"] = "no_edit_needed"
            return best
        if proposal not in self.scores:
            self.scores[proposal] = self._evaluate_draft(proposal)
        review = self.scores[proposal]
        audit.update(proposal=proposal, feedback=review)
        if (
            "error" in review
            or review["total_score"] < self.scores[best]["total_score"]
            or review["mae"] >= self.scores[best]["mae"]
        ):
            audit["reason"] = "first_review_failed"
            return best

        try:
            for key, text in (("v1", best), ("proposal", proposal)):
                fresh = self.predictor.predict(self.history, text)
                audit[key + "_repeat_mae"] = forecast_metrics(fresh, self.target)["mae"]
        except ValueError as exc:
            audit.update(reason="invalid_repeat", error=str(exc))
            return best
        if audit["proposal_repeat_mae"] >= audit["v1_repeat_mae"]:
            audit["reason"] = "repeat_failed"
            return best
        audit.update(reason="confirmed", accepted=True)
        return proposal

    def refine(self, initial_text):
        best = initial_text.strip()
        if not best:
            raise ValueError("An initial description is required")
        self.forecasts = {}
        self.scores = {best: self._evaluate(best)}
        log = {"initial_text": best, "initial_feedback": self.scores[best], "rounds": []}

        with ThreadPoolExecutor(max_workers=2) as pool:
            for number in range(1, self.global_limit + 1):
                start = best
                steps = []
                best, reports = self._teams(pool, start, steps)
                consensus = len(set(reports.values())) == 1
                if not consensus:
                    context = "\n".join(f"{team}: {self._report(text)}" for team, text in reports.items())
                    merged = self._draft("manager", context)
                    incumbent = {"manager": best}
                    self._review(pool, {"manager": merged}, incumbent, steps, number)
                    best = incumbent["manager"]
                log["rounds"].append(dict(round=number, steps=steps, selected_text=best))
                if consensus or best == start or self.scores[best]["mae"] == 0:
                    break

        if not self.baseline:
            best = self._audit(best, log)
            raw = self.forecasts[best]
            expert = seasonal_forecast(self.history, best, raw)
            expert["metrics"] = forecast_metrics(expert["prediction"], self.target)
            log.update(raw_prediction=raw, seasonal=expert)
        log.update(final_text=best, final_feedback=self.scores[best], unique_evaluations=len(self.scores))
        return best, log
