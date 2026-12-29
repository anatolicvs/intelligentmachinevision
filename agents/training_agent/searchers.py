# SPDX-License-Identifier: Apache-2.0
"""Three ways to choose the next trainings. Each one sees the results so far and returns recipes with a reason.

Random draws. Tpe is the usual tool, the sampler of Optuna. Agent is a language model that reads the results and plans.
"""
import json
import os
import random
import urllib.request

from recipe import SETTINGS, check, draw


def best(history: list[dict]) -> int:
    """The training with the most won games. The covered area of the target decides between equals."""
    return max(range(len(history)), key=lambda i: (history[i]["won"], history[i]["covered"]))


class Random:
    def __init__(self, seed: int):
        self.rng = random.Random(seed)

    def propose(self, history: list[dict], count: int, rounds_left: int) -> list[dict]:
        return [{"recipe": draw(self.rng), "why": "random"} for _ in range(count)]

    def choose(self, history: list[dict]) -> dict:
        return {"number": best(history), "why": "most won games"}


class Tpe(Random):
    def __init__(self, seed: int):
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self.study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed, constant_liar=True))
        self.open = []

    def propose(self, history: list[dict], count: int, rounds_left: int) -> list[dict]:
        for trial, row in zip(self.open, history[len(history) - len(self.open):]):
            self.study.tell(trial, row["won"])
        self.open, plans = [], []
        while len(plans) < count:
            trial, r = self.study.ask(), {}
            for name, (kind, low, high, _) in SETTINGS.items():
                if kind == "choice":
                    r[name] = trial.suggest_categorical(name, low)
                elif kind == "int":
                    r[name] = trial.suggest_int(name, low, min(high, r["horizon"]) if name == "execute" else high)
                else:
                    r[name] = trial.suggest_float(name, low, high, log=kind == "log")
            self.open.append(trial)
            plans.append({"recipe": r, "why": "tpe"})
        return plans


TASK = """You search a training recipe for a robot policy. A simulated robot pushes a T-shaped block onto a target.
The policy is a small network that learns from 206 demonstrations of a person (25,650 moments) with flow matching.
Every training has 10,000 steps. After each training, the policy plays the same 100 games. "won" counts the games with at least 95 % of
the target covered, "covered" is the mean of the best covered share, "loss" is the training loss at the end.
The result of one training is noisy: the same recipe with another seed can differ by about 10 won games.
Your final recipe will be trained again with new seeds and will play 500 new games for each seed. This number is your score.

Settings and allowed values:
{settings}
"""


def settings_text() -> str:
    lines = []
    for name, (kind, low, high, meaning) in SETTINGS.items():
        allowed = f"one of {low}" if kind == "choice" else f"{low} to {high}" + (", whole number" if kind == "int" else "")
        lines.append(f"- {name}: {allowed}. {meaning}")
    return "\n".join(lines)


class Agent:
    """Reads every result, writes down what it learned, and plans the next trainings."""

    def __init__(self, seed: int):
        self.seed, self.notes, self.refused, self.tokens = seed, "none yet", [], 0
        self.url = os.environ.get("LLM_URL", "http://127.0.0.1:8000/v1")

    def ask(self, question: str, schema: dict) -> dict:
        body = {"model": "agent", "seed": self.seed, "max_tokens": 24000, "thinking_token_budget": 16000,
                "messages": [{"role": "system", "content": TASK.format(settings=settings_text())}, {"role": "user", "content": question}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}}
        request = urllib.request.Request(f"{self.url}/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=3600) as r:
            answer = json.load(r)
        self.tokens += answer["usage"]["completion_tokens"]
        if answer["choices"][0]["finish_reason"] == "length":       # no whole answer within the limit
            self.seed += 1000
            return self.ask(question, schema)
        return json.loads(answer["choices"][0]["message"]["content"])

    def table(self, history: list[dict]) -> str:
        if not history:
            return "No training has run yet."
        names = list(SETTINGS)
        rows = [" | ".join(["number", *names, "loss", "covered", "won"])]
        for i, h in enumerate(history):
            rows.append(" | ".join(str(x) for x in [i, *(h["recipe"][n] for n in names), h["loss"], h["covered"], h["won"]]))
        return "\n".join(rows)

    def propose(self, history: list[dict], count: int, rounds_left: int) -> list[dict]:
        types = {"choice": "number", "int": "integer", "log": "number", "float": "number"}
        recipe = {"type": "object", "required": list(SETTINGS), "additionalProperties": False, "properties": {
            n: {"enum": low} if kind == "choice" else {"type": types[kind]} for n, (kind, low, _, _) in SETTINGS.items()}}
        # Numbers come before texts. When a text hits its limit, the model ends its sentence in the field that follows.
        plan = {"type": "object", "required": ["recipe", "why"], "additionalProperties": False,
                "properties": {"recipe": recipe, "why": {"type": "string", "maxLength": 300}}}
        schema = {"type": "object", "required": ["plans", "notes"], "additionalProperties": False, "properties": {
            "plans": {"type": "array", "items": plan, "minItems": count, "maxItems": count}, "notes": {"type": "string", "maxLength": 3000}}}
        question = (f"Results so far:\n{self.table(history)}\n\nYour notes from the last round: {self.notes}\n\n"
                    f"Plan the next {count} trainings. They run at the same time. After them, {rounds_left} more rounds follow. "
                    "Give each training a short reason in `why`. "
                    "Write in `notes` what the results show and what you still want to know, in at most 150 words.")
        good = []
        for _ in range(3):              # a recipe outside the allowed values goes back to the model with the reason
            answer = self.ask(question, schema)
            self.notes, problems = answer["notes"], []
            for p in answer["plans"]:
                wrong = check(p["recipe"])
                problems += [wrong] if wrong else []
                good += [] if wrong or len(good) == count else [p]
            if len(good) == count:
                return good
            self.refused += problems
            question += f"\n\nThese recipes were refused: {'; '.join(problems)}."
        raise RuntimeError(f"no {count} allowed recipes after 3 tries: {self.refused[-3:]}")

    def choose(self, history: list[dict]) -> dict:
        schema = {"type": "object", "required": ["number", "why"], "additionalProperties": False, "properties": {
            "number": {"type": "integer", "minimum": 0, "maximum": len(history) - 1}, "why": {"type": "string", "maxLength": 600}}}
        return self.ask(f"All trainings are done:\n{self.table(history)}\n\nYour notes: {self.notes}\n\n"
                        "Which training has the recipe that will win the most new games? Remember the noise. "
                        "Give its number, then the reason in at most 60 words.", schema)


SEARCHERS = {"random": Random, "tpe": Tpe, "agent": Agent}
